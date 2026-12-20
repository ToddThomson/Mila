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
record: Specifications/Qwen3.8.md s8, as hf_gemma_layer_stream.py applies it.

FP8. Qwen's FP8 build is expanded as it is read, each routed expert's weight times
its block scales and the table's rows times its one scale, by transformers' own
finegrained_fp8 expansion, then cast to the compute dtype. That is a weights-only
reference: the same values the converter writes, computed without the FP8
activations transformers' FP8 kernels would use.

WHAT IT EMITS. A MILA `.bin` container holding the last token's four-stream state
after every layer, the final mixer's output and the last-position logits.

THE DRIVER MIRRORS `Qwen4ExpTextModel.forward` RATHER THAN REIMPLEMENTING IT: the
compression and recurrent masks come from the model's own calls, the rotary
embedding is the model's, the PLE ids are masked as the model masks them, and the
decoder layer, the final mixer and the experts (eager) are transformers' modules.

`--self-test` proves the driver on a small random qwen4_moe model, from checkpoint
files as the real run reads them: streamed and whole must agree bitwise, from the
BF16 layout and from Qwen's FP8 layout, and two negative controls (no sparse
selection, no PLE) must diverge.

Usage:
    python Qwen4/hf_qwen4_layer_stream.py --self-test --work-dir <scratch-dir>

    python Qwen4/hf_qwen4_layer_stream.py --model <snapshot of Qwen/Qwen4-35B-A3B-FP8> \\
        --prompt-ids <ids> --output <weights-dir>/qwen4/qwen4_35b_a3b_ref.bin [--dtype float32]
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

import numpy as np
import torch

from common import MilaWeightWriter, ShardedCheckpoint
from convert_weights import fp8_block_size, ngram_shard_names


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
    def run( self, token_ids, num_layers, keep_all=False, progress=True ):
        ids = torch.tensor( [ list( token_ids ) ], dtype=torch.long, device=self.device )
        seq_len = ids.shape[ 1 ]

        embedded = self.reader.rows( f'{self.prefix}embed_tokens.weight', ids[ 0 ].tolist() )
        inputs_embeds = embedded.to( device=self.device, dtype=self.dtype ).view( 1, seq_len, -1 )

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
            hidden = layer( hidden, position_embeddings=position_embeddings, attention_mask=masks[ 'indexed_attention' ],
                            conv_mask=conv_mask, cache=None, ple_input_ids=ple_input_ids )
            layer_hidden.append( ( hidden[ 0 ] if keep_all else hidden[ 0, -1 ] ).float().cpu().clone() )

            del layer
            _release( self.device )

            if progress:
                print( f'[HF] layer_{i:02d} {self.config.layer_types[ i ]:<17} '
                       f'{_summarize( layer_hidden[ -1 ].reshape( -1, layer_hidden[ -1 ].shape[ -1 ] )[ -1 ] )}',
                       flush=True )

        final_hidden, logits = self._head( hidden, keep_all )

        return { 'layer_hidden': layer_hidden, 'final_hidden': final_hidden, 'logits': logits }

    @torch.no_grad()
    def _head( self, hidden, keep_all ):
        """The read-only gated residual that collapses the streams, then lm_head, which Qwen 4 does not tie."""
        mixer_class = getattr( self.modeling, f'{self.class_prefix}TextGatedResidual' )

        with torch.device( 'meta' ):
            mixer = mixer_class( self.config, use_combine=False )

        mixer_prefix = f'{self.prefix}hyper_connection_mixer.'
        state = { name[ len( mixer_prefix ) : ]: self.reader.tensor( name )
                  for name in self.reader.names if name.startswith( mixer_prefix ) }
        mixer = self._install( mixer, state, 'hyper_connection_mixer' )

        mixed = mixer( hidden )
        final_hidden = ( mixed[ 0 ] if keep_all else mixed[ 0, -1 ] ).float().cpu().clone()

        head = self.reader.tensor( 'lm_head.weight' ).to( device=self.device, dtype=self.dtype )
        # F.linear, as nn.Linear computes lm_head; a plain matmul against head.T may round differently.
        logits = torch.nn.functional.linear( mixed if keep_all else mixed[ :, -1: ], head )[ 0 ].float().cpu().clone()

        del head, mixer
        _release( self.device )

        return final_hidden, logits if keep_all else logits[ -1 ]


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

    print( f'\nSelf-test: {"PASSED" if failures == 0 else f"FAILED ({failures})"}' )

    return 0 if failures == 0 else 1


# ============================================================================

def run_reference( model_dir: Path, output_path: Path, prompt_ids, max_layers: int, device: str, dtype_name: str ):
    text_config, reader, prefix = open_checkpoint( model_dir )
    num_layers = text_config.num_hidden_layers if max_layers <= 0 else min( max_layers, text_config.num_hidden_layers )

    print( f'Checkpoint: {model_dir}  prefix={prefix}  FP8 blocks={reader.block_size}' )
    print( f'Layers: {num_layers} of {text_config.num_hidden_layers}, device={device}, dtype={dtype_name}' )
    print( f'Prompt ids: {list( prompt_ids )}\n' )

    driver = StreamedReference( text_config, reader, prefix, device, TORCH_DTYPE_MAP[ dtype_name ] )
    result = driver.run( prompt_ids, num_layers )

    print( f'\n[HF] final_mixer{"":<15} {_summarize( result[ "final_hidden" ] )}' )
    top = torch.topk( result[ 'logits' ], 5 )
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
        'prompt_ids': list( map( int, prompt_ids ) ),
        'layer_types': list( text_config.layer_types[ :num_layers ] ),
    } )

    writer.add_tensor( 'prompt_ids', np.asarray( prompt_ids, dtype=np.int32 ) )

    for i, row in enumerate( result[ 'layer_hidden' ] ):
        writer.add_tensor( f'streams_layer_{i}', row.numpy().astype( np.float32 ) )

    writer.add_tensor( 'hidden_final', result[ 'final_hidden' ].numpy().astype( np.float32 ) )
    writer.add_tensor( 'logits_last', result[ 'logits' ].numpy().astype( np.float32 ) )
    writer.write()


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description='Layer-streamed HuggingFace reference activations for Qwen 4' )
    parser.add_argument( '--self-test', action='store_true',
        help='Prove the streamed driver against the whole model on a small random one, then exit' )
    parser.add_argument( '--work-dir', type=Path, help='Where the self-test writes its small checkpoints' )
    parser.add_argument( '--model', type=Path, help='Local checkpoint directory, BF16 or Qwen\'s FP8 build' )
    parser.add_argument( '--output', type=Path, help='Output path for the MILA reference container' )
    parser.add_argument( '--prompt-ids', type=int, nargs='+', help='The prompt, tokenized with the model\'s tokenizer' )
    parser.add_argument( '--max-layers', type=int, default=0, help='Run only the first N layers' )
    parser.add_argument( '--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu' )
    parser.add_argument( '--dtype', type=str, default='bfloat16', choices=list( TORCH_DTYPE_MAP ) )

    args = parser.parse_args()

    if args.self_test:
        if not args.work_dir:
            parser.error( '--self-test requires --work-dir' )

        sys.exit( self_test( args.work_dir.resolve(), args.device ) )

    if not args.model or not args.output or not args.prompt_ids:
        parser.error( '--model, --output and --prompt-ids are required unless --self-test is given' )

    run_reference( args.model, args.output, args.prompt_ids, args.max_layers, args.device, args.dtype )
