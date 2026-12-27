#!/usr/bin/env python3
# ============================================================================
# File: hf_qwen4_layer_stream.py
# Layer-streamed HuggingFace reference for Qwen 4 35B-A3B (Qwen4-MoE.md phase A)
# ============================================================================

"""
Produce the HuggingFace reference activations for Qwen 4, one decoder layer at a time.

WHY THIS EXISTS. Qwen/Qwen4-35B-A3B is 113.6 GB at BF16 and 60.2 GB in Qwen's FP8
build, against 32 GB of host memory, so `from_pretrained` cannot run. This driver
holds ONE decoder layer resident: it builds layer i from the shards, runs it on the
four-stream state, frees it and moves on. A layer is ~0.8B parameters, nearly all
routed experts. The n-gram table (20.5B values, in layer index 1's PLE) is never
loaded: the rows the prompt's n-gram ids name are read from the shards. Method of
record: Specifications/Dnn/Models/Qwen/Qwen3.8.md s8, as hf_gemma_layer_stream.py applies it.

FP8. Qwen's FP8 build is expanded as it is read, each routed expert's weight times
its block scales and the table's rows times its one scale, by transformers' own
finegrained_fp8 expansion, then cast to the compute dtype. That is a weights-only
reference: the same values the converter writes, computed without the FP8
activations transformers' FP8 kernels would use.

MILA'S WEIGHTS. `--weights` reads the file `convert_weights.py` wrote instead, its
tensors turned back into the modules' parameters and its n-gram table read from the
file beside it. The two engines then hold the same values, so what differs is the
arithmetic, and the checkpoint need not be on disk.

WHAT IT EMITS. A MILA `.bin` container holding the last token's four-stream state
after every layer, the final mixer's output and the last-position logits. With
`--positions` it holds them at each position named, one row a position, and the keys
each full-attention layer's indexer selected there, ascending, then -1. `--input-layers`
adds the whole prompt's state going into a layer, so an engine can be held to one layer at
a time with nothing carried in from the layers before.

`--nudge <seed>` moves one embedding value in 64 by one step of the compute dtype: how far
that run ends from the plain one is what rounding alone decides on this prompt.

THE DRIVER MIRRORS `Qwen4ExpTextModel.forward` RATHER THAN REIMPLEMENTING IT: the
compression and recurrent masks come from the model's own calls, the rotary
embedding is the model's, the PLE ids are masked as the model masks them, and the
decoder layer, the final mixer and the experts (eager) are transformers' modules.

`--self-test` proves the driver on a small random qwen4_moe model, from checkpoint
files as the real run reads them: streamed and whole must agree bitwise, from the
BF16 layout and from Qwen's FP8 layout, and two negative controls (no sparse
selection, no PLE) must diverge. The same model converted by `convert_weights.py`
and read back must agree bitwise too.

Usage:
    python Qwen4/hf_qwen4_layer_stream.py --self-test --work-dir <scratch-dir>

    python Qwen4/hf_qwen4_layer_stream.py --model <snapshot of Qwen/Qwen4-35B-A3B-FP8> \\
        --prompt-ids <ids> --output <weights-dir>/qwen4/qwen4_35b_a3b_ref.bin [--dtype float32]

    python Qwen4/hf_qwen4_layer_stream.py --weights <weights-dir>/qwen4/qwen4_35b_a3b_bf16.bin \\
        --prompt-file <ids.txt> --positions <positions> --output <weights-dir>/qwen4/<name>.bin [--dtype float32]
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )
sys.path.insert( 0, str( Path( __file__ ).resolve().parent ) )

import argparse
import bisect
import gc
import importlib
import json
import re
import struct

import numpy as np
import torch

from common import MilaWeightWriter, ShardedCheckpoint
from convert_weights import NGRAM_CONSTANTS, convert_qwen4, fp8_block_size, ngram_shard_names, ngram_table_file_name


TORCH_DTYPE_MAP = {
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
}

# The transformers module and class prefix of each text model_type; qwen4_moe's classes are generated copies of
# qwen4_exp's, so a run uses the family its checkpoint names.
FAMILIES = {
    'qwen4_exp_text': ( 'qwen4_exp', 'Qwen4Exp' ),
    'qwen4_moe_text': ( 'qwen4_moe', 'Qwen4Moe' ),
}

EXPERT_PATTERN = re.compile( r'^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$' )


def family_classes( model_type: str ):
    """The text config class and the modeling module of a Qwen 4 text model_type."""
    if model_type not in FAMILIES:
        raise ValueError( f"model_type '{model_type}' is not a Qwen 4 text model" )

    name, prefix = FAMILIES[ model_type ]
    configuration = importlib.import_module( f'transformers.models.{name}.configuration_{name}' )
    modeling = importlib.import_module( f'transformers.models.{name}.modeling_{name}' )

    return getattr( configuration, f'{prefix}TextConfig' ), modeling, prefix


def text_config_from( config_json: dict ):
    text = dict( config_json.get( 'text_config', config_json ) )
    config_class, _, _ = family_classes( text[ 'model_type' ] )
    config = config_class.from_dict( text )
    config._attn_implementation = 'eager'
    config._experts_implementation = 'eager'

    return config


def text_prefix( names ) -> str:
    """'model.language_model.' for the multimodal packaging, 'model.' for a text-only one."""
    suffix = 'embed_tokens.weight'
    key = next( ( n for n in sorted( names ) if n.endswith( suffix ) and 'visual' not in n ), None )

    if key is None:
        raise KeyError( 'embed_tokens.weight not found in the checkpoint' )

    return key[ : -len( suffix ) ]


# ============================================================================
# Reading the checkpoint
# ============================================================================

class CheckpointReader:
    """The tensors a layer needs, as full-precision values: FP8 expanded, per-expert weights stacked."""

    def __init__( self, checkpoint: ShardedCheckpoint, block_size ):
        self.checkpoint = checkpoint
        self.names = checkpoint.names()
        self.block_size = block_size

    def tensor( self, name: str ) -> torch.Tensor:
        from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

        tensor = self.checkpoint.tensor( name )
        scale_name = name.removesuffix( 'weight' ) + 'weight_scale_inv'

        if tensor.dtype != torch.float8_e4m3fn:
            if scale_name in self.names:
                raise ValueError( f'{name} is {tensor.dtype}, yet {scale_name} is beside it' )

            return tensor

        if scale_name not in self.names or self.block_size is None:
            raise ValueError( f'{name} is FP8 without a per-block scale and a weight_block_size' )

        return _dequantize_fp8_weight( tensor, self.checkpoint.tensor( scale_name ), list( self.block_size ),
                                       torch.float32 )

    def rows( self, name: str, row_ids ) -> torch.Tensor:
        return self.checkpoint.rows( name, row_ids )

    def layer_state( self, prefix: str ) -> dict:
        """Every tensor under `prefix`, keyed relative to it, except the n-gram table, which is read by row; a
        per-expert bank is stacked into the [E, 2I, H] and [E, H, I] parameters the module holds."""
        state = {}
        experts = {}

        for name in sorted( self.names ):
            if not name.startswith( prefix ) or name.endswith( ( '.weight_scale_inv', '.weight_scale' ) ):
                continue

            key = name[ len( prefix ) : ]

            if '.ngram_embedding.' in key:
                continue

            match = EXPERT_PATTERN.match( key )

            if match is None:
                state[ key ] = self.tensor( name )
            else:
                experts.setdefault( int( match.group( 1 ) ), {} )[ match.group( 2 ) ] = self.tensor( name )

        if experts:
            order = range( len( experts ) )
            state[ 'mlp.experts.gate_up_proj' ] = torch.stack(
                [ torch.cat( [ experts[ e ][ 'gate_proj' ], experts[ e ][ 'up_proj' ] ] ) for e in order ] )
            state[ 'mlp.experts.down_proj' ] = torch.stack( [ experts[ e ][ 'down_proj' ] for e in order ] )

        return state


class MilaReader:
    """CheckpointReader over the weights convert_weights.py wrote: each HuggingFace parameter rebuilt from the Mila
    tensors that hold it, the inverse of expand_qwen4_tensor_map."""

    PREFIX = 'model.'
    DTYPES = { 0: np.float32, 2: np.uint16 }

    RESIDUAL = {
        'norm.weight': 'hc_norm.weight',
        'fc_down.weight': 'input_mix_weight_down.weight',
        'fc_up.weight': 'input_mix_weight_up.weight',
        'fc_inject.weight': 'block_inject_weight.weight',
    }

    # Mila's tensors that are one HuggingFace parameter each; the rest are put back together in layer_state.
    LAYER = {
        'q_norm.weight': 'self_attn.q_norm.weight',
        'k_norm.weight': 'self_attn.k_norm.weight',
        'fc_o_proj.weight': 'self_attn.o_proj.weight',
        'indexer.fc_qk_proj.weight': 'self_attn.indexer.index_qk_proj.weight',
        'indexer.q_norm.weight': 'self_attn.indexer.q_layernorm.weight',
        'indexer.k_norm.weight': 'self_attn.indexer.k_layernorm.weight',
        'fc_in_proj_z.weight': 'linear_attn.in_proj_z.weight',
        'fc_in_proj_a.weight': 'linear_attn.in_proj_a.weight',
        'fc_in_proj_b.weight': 'linear_attn.in_proj_b.weight',
        'delta_rule.A_log': 'linear_attn.A_log',
        'delta_rule.dt_bias': 'linear_attn.dt_bias',
        'norm_gate.weight': 'linear_attn.norm.weight',
        'fc_out_proj.weight': 'linear_attn.out_proj.weight',
        'ple.fc_key_proj.weight': 'ple.key_proj.weight',
        'ple.fc_value_proj.weight': 'ple.value_proj.weight',
        'ple.norm_key.weight': 'ple.norm_key.weight',
        'ple.norm_query.weight': 'ple.norm_query.weight',
        'ple.norm_conv.weight': 'ple.norm_conv.weight',
        'ffn.router.proj.weight': 'mlp.gate.weight',
        'ffn.experts.gate_up_proj': 'mlp.experts.gate_up_proj',
        'ffn.experts.down_proj': 'mlp.experts.down_proj',
        'ffn.shared.fc_down.weight': 'mlp.shared_expert.down_proj.weight',
        'ffn.shared_gate.weight': 'mlp.shared_expert_gate.weight',
    }

    def __init__( self, path: Path ):
        self.path = Path( path )
        self.block_size = None
        self.entries = {}

        with open( self.path, 'rb' ) as file:
            magic, _, count, metadata_bytes = struct.unpack( '<4sIII', file.read( 16 ) )

            if magic != b'ALIM':
                raise ValueError( f'{path} is not a Mila weights file' )

            self.metadata = json.loads( file.read( metadata_bytes ) )

            for _ in range( count ):
                name = file.read( struct.unpack( '<I', file.read( 4 ) )[ 0 ] ).decode( 'utf-8' )
                dtype, rank = struct.unpack( '<II', file.read( 8 ) )
                shape = struct.unpack( f'<{rank}I', file.read( 4 * rank ) )
                offset, _ = struct.unpack( '<QQ', file.read( 16 ) )
                self.entries[ name ] = ( self.DTYPES[ dtype ], shape, offset )

        self.direct = { f'{self.PREFIX}embed_tokens.weight': 'temb.wte', 'lm_head.weight': 'lm_head.weight' }

        for mila, hf in self.RESIDUAL.items():
            if f'final_mixer.{mila}' in self.entries:
                self.direct[ f'{self.PREFIX}hyper_connection_mixer.{hf}' ] = f'final_mixer.{mila}'

        # A table is one shard to NgramRows: the file's tensor, or the FP8 file beside it with its scale.
        self.tables = {}

        for layer in self._layers( 'ple_layers' ):
            table = f'{self.PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding'

            if f'tf_layer_{layer}.ple.ngram.weight' in self.entries:
                self.direct[ f'{table}.shard_0.weight' ] = f'tf_layer_{layer}.ple.ngram.weight'
            else:
                from safetensors import safe_open

                file = safe_open( self.path.parent / ngram_table_file_name( f'tf_layer_{layer}' ), framework='pt' )
                self.tables[ f'{table}.shard_0.weight' ] = ( file, 'weight' )
                self.tables[ f'{table}.weight_scale' ] = ( file, 'weight_scale' )

        self.names = set( self.direct ) | set( self.tables )
        self.checkpoint = self

    def _layers( self, key: str ):
        return [ int( value ) for value in self.metadata[ key ].split( ',' ) if value ]

    def _mila( self, name: str, first=0, count=None ) -> torch.Tensor:
        """A Mila tensor as stored, or @p count of its rows from @p first."""
        dtype, shape, offset = self.entries[ name ]
        stride = int( np.prod( shape[ 1: ], dtype=np.int64 ) )
        rows = shape[ 0 ] - first if count is None else count
        values = np.fromfile( self.path, dtype=dtype, count=rows * stride, offset=offset + first * stride * np.dtype( dtype ).itemsize )
        tensor = torch.from_numpy( values ).reshape( rows, *shape[ 1: ] )

        return tensor.view( torch.bfloat16 ) if dtype == np.uint16 else tensor

    def shape( self, name: str ):
        if name in self.tables:
            file, key = self.tables[ name ]

            return tuple( file.get_slice( key ).get_shape() )

        return self.entries[ self.direct[ name ] ][ 1 ]

    def tensor( self, name: str ) -> torch.Tensor:
        if name in self.tables:
            file, key = self.tables[ name ]

            return file.get_tensor( key )

        return self._mila( self.direct[ name ] )

    def rows( self, name: str, row_ids ) -> torch.Tensor:
        if name in self.tables:
            file, key = self.tables[ name ]
            table = file.get_slice( key )

            return torch.stack( [ table[ int( i ) : int( i ) + 1 ][ 0 ] for i in row_ids ] )

        return torch.cat( [ self._mila( self.direct[ name ], int( i ), 1 ) for i in row_ids ] )

    def layer_state( self, prefix: str ) -> dict:
        layer = int( prefix.rstrip( '.' ).rsplit( '.', 1 )[ 1 ] )
        own = f'tf_layer_{layer}.'
        stored = { name[ len( own ) : ]: self._mila( name ) for name in self.entries
                   if name.startswith( own ) and name != f'{own}ple.ngram.weight' }
        state = {}

        for mila, hf in ( ( 'attn_residual', 'attn_hyper_connection' ), ( 'mlp_residual', 'mlp_hyper_connection' ) ):
            for key, value in self.RESIDUAL.items():
                state[ f'{hf}.{value}' ] = stored.pop( f'{mila}.{key}' )

        for mila, hf in self.LAYER.items():
            if mila in stored:
                state[ hf ] = stored.pop( mila )

        if 'fc_qkv_proj.weight' in stored:
            packed = stored.pop( 'fc_qkv_proj.weight' )
            head_dim = self.metadata[ 'head_dim' ]
            queries = self.metadata[ 'num_heads' ] * head_dim
            keys = self.metadata[ 'num_kv_heads' ] * head_dim
            query, gate, key, value = packed.split( [ queries, queries, keys, keys ] )
            state[ 'self_attn.q_proj.weight' ] = torch.stack(
                [ query.reshape( -1, head_dim, query.shape[ 1 ] ), gate.reshape( -1, head_dim, gate.shape[ 1 ] ) ],
                dim=1 ).reshape( 2 * queries, -1 )
            state[ 'self_attn.k_proj.weight' ] = key
            state[ 'self_attn.v_proj.weight' ] = value

        if 'fc_in_proj_qk.weight' in stored:
            state[ 'linear_attn.in_proj_qkv.weight' ] = torch.cat(
                [ stored.pop( 'fc_in_proj_qk.weight' ), stored.pop( 'fc_in_proj_v.weight' ) ] )
            state[ 'linear_attn.conv1d.weight' ] = torch.cat(
                [ stored.pop( 'conv_qk.weight' ), stored.pop( 'conv_v.weight' ) ] ).unsqueeze( 1 )

        if 'ple.conv.weight' in stored:
            state[ 'ple.conv1d.weight' ] = stored.pop( 'ple.conv.weight' ).unsqueeze( 1 )

            for key, buffer in NGRAM_CONSTANTS.items():
                values = self.metadata[ f'ple_layer_{layer}_{key}' ].split( ',' )
                state[ f'ple.ple_embedding.{buffer}' ] = torch.tensor( [ int( value ) for value in values ], dtype=torch.int64 )

        gate_up = stored.pop( 'ffn.shared.fc_gate_up.weight' )
        gate, up = gate_up.chunk( 2 )
        state[ 'mlp.shared_expert.gate_proj.weight' ] = gate
        state[ 'mlp.shared_expert.up_proj.weight' ] = up

        if stored:
            raise ValueError( f'layer {layer}: Mila tensors with no HuggingFace parameter: {sorted( stored )}' )

        return state

    def text_config( self ):
        """The qwen4_moe config this file's metadata describes. The vision axes of the rotary embedding are any split of
        its channels: a text token has one position on all three."""
        m = self.metadata
        channels = int( m[ 'head_dim' ] * m[ 'partial_rotary_factor' ] ) // 2
        full = set( self._layers( 'full_attention_layers' ) )

        return text_config_from( {
            'model_type': 'qwen4_moe_text',
            'vocab_size': m[ 'vocab_size' ],
            'hidden_size': m[ 'embedding_dim' ],
            'num_hidden_layers': m[ 'num_layers' ],
            'num_attention_heads': m[ 'num_heads' ],
            'num_key_value_heads': m[ 'num_kv_heads' ],
            'head_dim': m[ 'head_dim' ],
            'max_position_embeddings': m[ 'max_seq_length' ],
            'rms_norm_eps': m[ 'norm_epsilon' ],
            'tie_word_embeddings': m[ 'tie_word_embeddings' ],
            'rope_parameters': {
                'rope_type': 'default',
                'rope_theta': m[ 'rope_theta' ],
                'partial_rotary_factor': m[ 'partial_rotary_factor' ],
                'mrope_section': [ channels - 2 * ( channels // 3 ), channels // 3, channels // 3 ],
                'mrope_interleaved': True,
            },
            'layer_types': [ 'indexed_attention' if i in full else 'linear_attention' for i in range( m[ 'num_layers' ] ) ],
            'linear_num_key_heads': m[ 'linear_num_key_heads' ],
            'linear_num_value_heads': m[ 'linear_num_value_heads' ],
            'linear_key_head_dim': m[ 'linear_head_dim' ],
            'linear_value_head_dim': m[ 'linear_head_dim' ],
            'linear_conv_kernel_dim': m[ 'linear_conv_kernel_dim' ],
            'output_gate_type': m[ 'linear_output_gate' ],
            'hc_count': m[ 'hc_count' ],
            'hc_lowrank': m[ 'hc_lowrank' ],
            'ple_layer_ids': [ layer + 1 for layer in self._layers( 'ple_layers' ) ],
            'ple_embed_dim': m[ 'ple_embed_dim' ],
            'ple_conv_kernel_size': m[ 'ple_conv_kernel_size' ],
            'ngram_size': m[ 'ngram_size' ],
            'heads_per_ngram': m[ 'ngram_heads_per_order' ],
            'indexer_n_heads': m[ 'indexer_num_heads' ],
            'indexer_kv_heads': 1,
            'indexer_head_dim': m[ 'indexer_head_dim' ],
            'indexer_budget': m[ 'indexer_budget' ],
            'indexer_compress_ratio': m[ 'indexer_compress_ratio' ],
            'num_experts': m[ 'num_experts' ],
            'num_experts_per_tok': m[ 'top_k_experts' ],
            'moe_intermediate_size': m[ 'expert_hidden_dim' ],
            'shared_expert_intermediate_size': m[ 'shared_expert_hidden_dim' ],
            'norm_topk_prob': m[ 'normalize_top_k' ],
            'eos_token_id': m[ 'eos_token_id' ],
        } )


class NgramRows( torch.nn.Module ):
    """The n-gram table as an embedding whose rows are read from its shards when looked up, in numeric shard
    order, FP8 rows times the table's per-tensor scale."""

    def __init__( self, reader: CheckpointReader, table: str, device, dtype ):
        super().__init__()
        self.reader = reader
        self.shards = ngram_shard_names( reader.names, table )
        self.starts = [ 0 ]

        for shard in self.shards:
            self.starts.append( self.starts[ -1 ] + reader.checkpoint.shape( shard )[ 0 ] )

        scale_name = f'{table}.weight_scale'
        self.scale = reader.checkpoint.tensor( scale_name ).to( torch.float32 ) if scale_name in reader.names else None
        self.compute_dtype = dtype
        # NGramEmbedding places the ids on the table's device; this stands in for the table.
        self.register_buffer( 'weight', torch.empty( 0, device=device ), persistent=False )

    def forward( self, ids: torch.Tensor ) -> torch.Tensor:
        unique, inverse = torch.unique( ids.cpu(), return_inverse=True )
        rows = []

        for row in unique.tolist():
            shard = bisect.bisect_right( self.starts, row ) - 1

            if not 0 <= shard < len( self.shards ):
                raise IndexError( f'n-gram row {row} is outside the table of {self.starts[ -1 ]} rows' )

            value = self.reader.rows( self.shards[ shard ], [ row - self.starts[ shard ] ] )[ 0 ]

            if value.dtype == torch.float8_e4m3fn:
                if self.scale is None:
                    raise ValueError( 'the n-gram table is FP8 without a weight_scale' )

                value = value.to( torch.float32 ) * self.scale.reshape( () )

            rows.append( value )

        table = torch.stack( rows ).to( device=self.weight.device, dtype=self.compute_dtype )

        return table[ inverse.to( self.weight.device ) ]


# ============================================================================
# The streamed driver
# ============================================================================

class StreamedReference:
    """Runs a Qwen 4 text stack layer by layer, holding one layer at a time."""

    def __init__( self, text_config, reader: CheckpointReader, prefix: str, device, dtype ):
        _, self.modeling, self.class_prefix = family_classes( text_config.model_type )
        self.config = text_config
        self.reader = reader
        self.prefix = prefix
        self.device = device
        self.dtype = dtype
        rotary_class = getattr( self.modeling, f'{self.class_prefix}TextRotaryEmbedding' )
        self.rotary = rotary_class( config=text_config ).to( device )
        self.after_build = None

    def _install( self, module, state: dict, label: str ):
        """Checkpoint tensors become the parameters of a module built on the meta device; floating tensors take
        the compute dtype, the int64 n-gram constants stay int64."""
        state = { key: value.to( device=self.device, dtype=self.dtype if value.is_floating_point() else value.dtype )
                  for key, value in state.items() }
        missing, unexpected = module.load_state_dict( state, strict=False, assign=True )

        if missing or unexpected:
            raise RuntimeError( f'{label}: missing={sorted( missing )} unexpected={sorted( unexpected )}' )

        # A non-persistent buffer left on the meta device produces garbage rather than an error.
        left = [ name for name, tensor in list( module.named_parameters() ) + list( module.named_buffers() )
                 if tensor.device.type == 'meta' ]

        if left:
            raise RuntimeError( f'{label}: still on the meta device: {left}' )

        return module.eval()

    def _build_layer( self, layer_index: int ):
        layer_class = getattr( self.modeling, f'{self.class_prefix}TextDecoderLayer' )

        with torch.device( 'meta' ):
            layer = layer_class( self.config, layer_index )

        if layer.ple is not None:
            table = f'{self.prefix}layers.{layer_index}.ple.ple_embedding.ngram_embedding'
            layer.ple.ple_embedding.ngram_embedding = NgramRows( self.reader, table, self.device, self.dtype )

        state = self.reader.layer_state( f'{self.prefix}layers.{layer_index}.' )
        layer = self._install( layer, state, f'layer {layer_index}' )

        if self.after_build is not None:
            self.after_build( layer )

        return layer

    def _masks( self, inputs_embeds ):
        """The two masks Qwen4ExpTextModel builds for an uncached pass, by the same calls it makes."""
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

        mask_kwargs = { 'config': self.config, 'inputs_embeds': inputs_embeds, 'attention_mask': None, 'cache': None }

        return {
            'indexed_attention': create_compression_mask( **mask_kwargs ),
            'linear_attention': create_recurrent_attention_mask( **mask_kwargs ),
        }

    @torch.no_grad()
    def run( self, token_ids, num_layers, keep_all=False, progress=True, positions=None, input_layers=(), nudge=None ):
        """The stack over a prompt, keeping its last token, every token (@p keep_all) or those at @p positions; with
        positions, also the keys each full-attention layer selected there."""
        kept = slice( None ) if keep_all else -1 if positions is None else list( positions )
        selections = {}
        inputs = {}
        ids = torch.tensor( [ list( token_ids ) ], dtype=torch.long, device=self.device )
        seq_len = ids.shape[ 1 ]

        embedded = self.reader.rows( f'{self.prefix}embed_tokens.weight', ids[ 0 ].tolist() )
        inputs_embeds = embedded.to( device=self.device, dtype=self.dtype ).view( 1, seq_len, -1 )

        if nudge is not None:
            generator = torch.Generator().manual_seed( nudge )
            chosen = torch.randint( 0, 64, inputs_embeds.shape, generator=generator ) == 0
            sign = torch.randint( 0, 2, inputs_embeds.shape, generator=generator ) * 2 - 1
            step = ( chosen * sign * torch.finfo( self.dtype ).eps ).to( device=self.device, dtype=self.dtype )
            inputs_embeds = inputs_embeds + inputs_embeds * step

        masks = self._masks( inputs_embeds )
        conv_mask = masks[ 'linear_attention' ]
        ple_input_ids = ids

        if self.config.ple_layer_ids and conv_mask is not None:
            eos = self.config.eos_token_id
            eos = eos[ 0 ] if isinstance( eos, list ) else eos
            ple_input_ids = torch.where( conv_mask.bool(), ple_input_ids, eos )

        position_ids = torch.arange( seq_len, device=self.device ).view( 1, 1, -1 ).expand( 4, 1, -1 )[ 1: ]
        position_embeddings = self.rotary( inputs_embeds, position_ids )
        hidden = inputs_embeds.repeat( 1, 1, self.config.hc_count )

        layer_hidden = []

        for i in range( num_layers ):
            layer = self._build_layer( i )

            if i in input_layers:
                inputs[ i ] = hidden[ 0 ].float().cpu().clone()

            if positions is not None and self.config.layer_types[ i ] != 'linear_attention':
                def keep_selection( module, inputs, output, index=i ):
                    selections[ index ] = _ascending( output[ 0, kept ] )

                layer.self_attn.indexer.register_forward_hook( keep_selection )

            hidden = layer( hidden, position_embeddings=position_embeddings, attention_mask=masks[ 'indexed_attention' ],
                            conv_mask=conv_mask, cache=None, ple_input_ids=ple_input_ids )
            layer_hidden.append( hidden[ 0, kept ].float().cpu().clone() )

            del layer
            _release( self.device )

            if progress:
                print( f'[HF] layer_{i:02d} {self.config.layer_types[ i ]:<17} '
                       f'{_summarize( layer_hidden[ -1 ].reshape( -1, layer_hidden[ -1 ].shape[ -1 ] )[ -1 ] )}',
                       flush=True )

        final_hidden, logits = self._head( hidden, kept )

        return { 'layer_hidden': layer_hidden, 'final_hidden': final_hidden, 'logits': logits, 'selections': selections,
                 'inputs': inputs }

    @torch.no_grad()
    def _head( self, hidden, kept ):
        """The read-only gated residual that collapses the streams, then lm_head, which Qwen 4 does not tie."""
        mixer_class = getattr( self.modeling, f'{self.class_prefix}TextGatedResidual' )

        with torch.device( 'meta' ):
            mixer = mixer_class( self.config, use_combine=False )

        mixer_prefix = f'{self.prefix}hyper_connection_mixer.'
        state = { name[ len( mixer_prefix ) : ]: self.reader.tensor( name )
                  for name in self.reader.names if name.startswith( mixer_prefix ) }
        mixer = self._install( mixer, state, 'hyper_connection_mixer' )

        mixed = mixer( hidden )
        final_hidden = mixed[ 0, kept ].float().cpu().clone()

        head = self.reader.tensor( 'lm_head.weight' ).to( device=self.device, dtype=self.dtype )
        # F.linear, as nn.Linear computes lm_head; a plain matmul against head.T may round differently.
        rows = mixed[ :, -1: ] if kept == -1 else mixed[ :, kept ]
        logits = torch.nn.functional.linear( rows, head )[ 0 ].float().cpu().clone()

        del head, mixer
        _release( self.device )

        return final_hidden, logits[ -1 ] if kept == -1 else logits


def _ascending( indices: torch.Tensor ) -> torch.Tensor:
    """Each row's selected positions in order, then -1, as Mila's indexer writes them."""
    last = torch.iinfo( torch.int32 ).max
    ordered = torch.where( indices < 0, last, indices ).to( torch.int32 ).sort( dim=-1 ).values

    return torch.where( ordered == last, -1, ordered ).cpu()


def _release( device ):
    gc.collect()

    if str( device ).startswith( 'cuda' ):
        torch.cuda.empty_cache()


def _summarize( row: torch.Tensor ) -> str:
    head = ', '.join( f'{v:+.5f}' for v in row[ :3 ].tolist() )

    return ( f'l2={row.norm().item():>11.4f} mean={row.mean().item():>+10.5f} '
             f'min={row.min().item():>+10.4f} max={row.max().item():>+10.4f} head=[{head}]' )


def open_checkpoint( model_dir: Path ):
    config_json = json.loads( ( model_dir / 'config.json' ).read_text( encoding='utf-8' ) )
    checkpoint = ShardedCheckpoint( model_dir )
    reader = CheckpointReader( checkpoint, fp8_block_size( config_json ) )

    return text_config_from( config_json ), reader, text_prefix( reader.names )


# ============================================================================
# Self-test: the streamed driver against the whole model, from checkpoint files
# ============================================================================

def _whole_model_outputs( model, token_ids, device ):
    """Each decoder layer's output, the final mixer's and the logits, at every position, by hooks on the model."""
    captured = []
    handles = [ layer.register_forward_hook( lambda module, inputs, output: captured.append( output[ 0 ].float().cpu() ) )
                for layer in model.model.layers ]
    ids = torch.tensor( [ list( token_ids ) ], dtype=torch.long, device=device )

    with torch.no_grad():
        output = model.model( input_ids=ids, use_cache=False )
        logits = model.lm_head( output.last_hidden_state )[ 0 ].float().cpu()

    for handle in handles:
        handle.remove()

    return { 'layer_hidden': captured, 'final_hidden': output.last_hidden_state[ 0 ].float().cpu(), 'logits': logits }


def _compare( label: str, streamed: dict, whole: dict ) -> int:
    failures = 0
    pairs = [ ( f'layer_{i:02d}', got, want ) for i, ( got, want )
              in enumerate( zip( streamed[ 'layer_hidden' ], whole[ 'layer_hidden' ] ) ) ]
    pairs += [ ( 'final_mixer', streamed[ 'final_hidden' ], whole[ 'final_hidden' ] ),
               ( 'logits', streamed[ 'logits' ], whole[ 'logits' ] ) ]

    if len( streamed[ 'layer_hidden' ] ) != len( whole[ 'layer_hidden' ] ):
        print( f'  FAIL {label}: {len( streamed[ "layer_hidden" ] )} streamed layers, {len( whole[ "layer_hidden" ] )} whole' )
        failures += 1

    worst = max( ( got - want ).abs().max().item() for _, got, want in pairs )

    for name, got, want in pairs:
        if not torch.equal( got, want ):
            print( f'  FAIL {label} {name}: max|delta|={( got - want ).abs().max().item():.3e}' )
            failures += 1

    if failures == 0:
        print( f'  OK   {label}: {len( pairs )} tensors at every position bit-equal (max|delta|={worst:.1e})' )

    return failures


def _control( label: str, driver: StreamedReference, after_build, token_ids, num_layers, whole: dict ) -> int:
    driver.after_build = after_build
    broken = driver.run( token_ids, num_layers, keep_all=True, progress=False )
    driver.after_build = None
    delta = ( broken[ 'logits' ] - whole[ 'logits' ] ).abs().max().item()

    if delta == 0.0:
        print( f'  FAIL negative control ({label}) changed nothing' )

        return 1

    print( f'  OK   negative control ({label}) diverges: max|delta|={delta:.3e}' )

    return 0


def self_test( work_dir: Path, device: str ) -> int:
    """The tiny a3b model, eight layers so a full-attention layer is followed by others, run whole and streamed."""
    from hf_qwen4_tiny_reference import model_class, randomize, sequence_ids, tiny_config
    from qwen4_phase0_gate import write_fp8_checkpoint
    from transformers.integrations.finegrained_fp8 import _dequantize_fp8_weight

    # Rebuilt from its fields so the layer types follow full_attention_interval at the new depth.
    fields = tiny_config( 'a3b' ).to_dict()
    fields[ 'num_hidden_layers' ] = 8
    fields.pop( 'layer_types', None )
    config = type( tiny_config( 'a3b' ) ).from_dict( fields )
    config._attn_implementation = 'eager'
    config._experts_implementation = 'eager'
    print( f'  layer types: {config.layer_types}' )

    torch.manual_seed( 20261219 )
    model = model_class( 'a3b' )( config ).eval()
    randomize( model, 20261220 )
    model = model.to( device )

    # 32 tokens with EOS inside against an indexer budget of 8: selection binds in both attention layers.
    token_ids = sequence_ids( 32, config.vocab_size )

    source = work_dir / 'hf_checkpoint'
    model.save_pretrained( source, safe_serialization=True )
    failures = 0

    whole = _whole_model_outputs( model, token_ids, device )
    text_config, reader, prefix = open_checkpoint( source )
    driver = StreamedReference( text_config, reader, prefix, device, torch.float32 )
    streamed = driver.run( token_ids, config.num_hidden_layers, keep_all=True, progress=False )
    failures += _compare( 'full precision', streamed, whole )

    def no_selection( layer ):
        if layer.layer_type != 'linear_attention':
            layer.self_attn.indexer.token_budget = len( token_ids )

    def no_ple( layer ):
        if layer.ple is not None:
            layer.ple.forward = lambda hidden_states, *args, **kwargs: torch.zeros_like( hidden_states )

    failures += _control( 'every key selected', driver, no_selection, token_ids, config.num_hidden_layers, whole )
    failures += _control( 'PLE skipped', driver, no_ple, token_ids, config.num_hidden_layers, whole )

    # Qwen's FP8 layout: the whole model given transformers' expansion of the same bytes the driver reads.
    _, rewritten, tables = write_fp8_checkpoint( source, work_dir / 'hf_checkpoint_fp8' )

    def expanded( name ):
        return _dequantize_fp8_weight( rewritten[ name ], rewritten[ name.removesuffix( 'weight' ) + 'weight_scale_inv' ],
                                       [ 128, 128 ], torch.float32 )

    with torch.no_grad():
        for index, layer in enumerate( model.model.layers ):
            bank = f'model.layers.{index}.mlp.experts'
            experts = range( config.num_experts )
            layer.mlp.experts.gate_up_proj.copy_( torch.stack(
                [ torch.cat( [ expanded( f'{bank}.{e}.gate_proj.weight' ), expanded( f'{bank}.{e}.up_proj.weight' ) ] )
                  for e in experts ] ) )
            layer.mlp.experts.down_proj.copy_( torch.stack( [ expanded( f'{bank}.{e}.down_proj.weight' ) for e in experts ] ) )

        for table, shards in tables.items():
            index = int( re.search( r'layers\.(\d+)\.', table ).group( 1 ) )
            scale = rewritten[ f'{table}.weight_scale' ]
            rows = torch.cat( [ rewritten[ shard ].to( torch.float32 ) * scale for shard in ngram_shard_names( shards, table ) ] )
            target = model.model.layers[ index ].ple.ple_embedding.ngram_embedding.weight

            if rows.shape != target.shape:
                raise AssertionError( f'{table}: shards hold {tuple( rows.shape )}, the module {tuple( target.shape )}' )

            target.copy_( rows )

    whole_fp8 = _whole_model_outputs( model, token_ids, device )
    text_config, reader, prefix = open_checkpoint( work_dir / 'hf_checkpoint_fp8' )
    streamed_fp8 = StreamedReference( text_config, reader, prefix, device, torch.float32 ).run(
        token_ids, config.num_hidden_layers, keep_all=True, progress=False )
    failures += _compare( 'FP8 source', streamed_fp8, whole_fp8 )

    # The same two models through convert_weights.py, the table in the weights file and then in its own.
    for label, checkpoint_dir, table_files, expected in ( ( "Mila's weights", source, False, whole ),
                                                          ( "Mila's weights from FP8", work_dir / 'hf_checkpoint_fp8', True, whole_fp8 ) ):
        path = work_dir / ( 'mila_fp8' if table_files else 'mila' ) / 'weights.bin'
        path.parent.mkdir( parents=True, exist_ok=True )
        convert_qwen4( str( checkpoint_dir ), str( path ), 'float32', ngram_table_files=table_files )

        reader = MilaReader( path )
        streamed_mila = StreamedReference( reader.text_config(), reader, reader.PREFIX, device, torch.float32 ).run(
            token_ids, config.num_hidden_layers, keep_all=True, progress=False )
        failures += _compare( label, streamed_mila, expected )

    print( f'\nSelf-test: {"PASSED" if failures == 0 else f"FAILED ({failures})"}' )

    return 0 if failures == 0 else 1


# ============================================================================

def run_reference( text_config, reader, prefix: str, output_path: Path, prompt_ids, max_layers: int, device: str,
                   dtype_name: str, positions=None, input_layers=(), nudge=None ):
    num_layers = text_config.num_hidden_layers if max_layers <= 0 else min( max_layers, text_config.num_hidden_layers )

    print( f'Prefix: {prefix}  FP8 blocks={reader.block_size}' )
    print( f'Layers: {num_layers} of {text_config.num_hidden_layers}, device={device}, dtype={dtype_name}' )
    print( f'Prompt: {len( prompt_ids )} tokens, ids {list( prompt_ids[ :8 ] )} ...\n' )

    driver = StreamedReference( text_config, reader, prefix, device, TORCH_DTYPE_MAP[ dtype_name ] )
    result = driver.run( prompt_ids, num_layers, positions=positions, input_layers=input_layers, nudge=nudge )

    last_hidden = result[ 'final_hidden' ].reshape( -1, text_config.hidden_size )[ -1 ]
    last_logits = result[ 'logits' ].reshape( -1, text_config.vocab_size )[ -1 ]
    print( f'\n[HF] final_mixer{"":<15} {_summarize( last_hidden )}' )
    top = torch.topk( last_logits, 5 )
    print( '[HF] top-5 logits: ' + ', '.join( f'{int( i )}={float( v ):.4f}' for v, i in zip( top.values, top.indices ) ) )

    writer = MilaWeightWriter( output_path )
    writer.set_metadata( {
        'kind': 'qwen4_layer_stream_reference',
        'num_layers': num_layers,
        'hidden_size': text_config.hidden_size,
        'hc_count': text_config.hc_count,
        'vocab_size': text_config.vocab_size,
        'compute_dtype': dtype_name,
        'fp8_source': reader.block_size is not None,
        'mila_weights': isinstance( reader, MilaReader ),
        'layer_types': list( text_config.layer_types[ :num_layers ] ),
    } )

    writer.add_tensor( 'prompt_ids', np.asarray( prompt_ids, dtype=np.int32 ) )

    if positions is not None:
        writer.add_tensor( 'positions', np.asarray( positions, dtype=np.int32 ) )

    for i, row in enumerate( result[ 'layer_hidden' ] ):
        writer.add_tensor( f'streams_layer_{i}', row.numpy().astype( np.float32 ) )

    for i, state in result[ 'inputs' ].items():
        writer.add_tensor( f'input_layer_{i}', state.numpy() )

    for i, selected in result[ 'selections' ].items():
        writer.add_tensor( f'selected_layer_{i}', selected.numpy().astype( np.int32 ) )

    writer.add_tensor( 'hidden_final', result[ 'final_hidden' ].numpy().astype( np.float32 ) )
    writer.add_tensor( 'logits_last' if positions is None else 'logits', result[ 'logits' ].numpy().astype( np.float32 ) )
    writer.write()


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description='Layer-streamed HuggingFace reference activations for Qwen 4' )
    parser.add_argument( '--self-test', action='store_true',
        help='Prove the streamed driver against the whole model on a small random one, then exit' )
    parser.add_argument( '--work-dir', type=Path, help='Where the self-test writes its small checkpoints' )
    source = parser.add_mutually_exclusive_group()
    source.add_argument( '--model', type=Path, help='Local checkpoint directory, BF16 or Qwen\'s FP8 build' )
    source.add_argument( '--weights', type=Path, help='The weights file convert_weights.py wrote, read in place of a checkpoint' )
    parser.add_argument( '--output', type=Path, help='Output path for the MILA reference container' )
    parser.add_argument( '--prompt-ids', type=int, nargs='+', help='The prompt, tokenized with the model\'s tokenizer' )
    parser.add_argument( '--prompt-file', type=Path, help='The prompt\'s ids in a text file, for one too long for a command line' )
    parser.add_argument( '--positions', type=int, nargs='+', help='The positions to keep, in place of the last one' )
    parser.add_argument( '--input-layers', type=int, nargs='+', default=[], help='Layers whose input to keep, at every token' )
    parser.add_argument( '--nudge', type=int, help='Move one embedding value in 64 by one rounding step, drawn from this seed' )
    parser.add_argument( '--max-layers', type=int, default=0, help='Run only the first N layers' )
    parser.add_argument( '--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu' )
    parser.add_argument( '--dtype', type=str, default='bfloat16', choices=list( TORCH_DTYPE_MAP ) )

    args = parser.parse_args()

    if args.self_test:
        if not args.work_dir:
            parser.error( '--self-test requires --work-dir' )

        sys.exit( self_test( args.work_dir.resolve(), args.device ) )

    prompt = [ int( i ) for i in args.prompt_file.read_text( encoding='utf-8' ).split() ] if args.prompt_file else args.prompt_ids

    if not ( args.model or args.weights ) or not args.output or not prompt:
        parser.error( '--model or --weights, --output and a prompt are required unless --self-test is given' )

    if args.positions and not all( 0 <= position < len( prompt ) for position in args.positions ):
        parser.error( f'--positions must lie in the prompt\'s {len( prompt )} tokens' )

    if args.weights:
        mila = MilaReader( args.weights )
        opened = ( mila.text_config(), mila, mila.PREFIX )
    else:
        opened = open_checkpoint( args.model )

    run_reference( *opened, args.output, prompt, args.max_layers, args.device, args.dtype, args.positions,
                   args.input_layers, args.nudge )
