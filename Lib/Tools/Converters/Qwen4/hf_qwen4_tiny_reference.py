# HuggingFace reference for the Qwen 4 components and network (Qwen4.md 8.1, Phase 0).
#
# Builds a tiny Qwen 4 model from transformers' qwen4_exp (or qwen4_moe) and draws every weight at random -- every
# norm away from its identity, the PLE convolution away from the zeros the reference initializes it to -- so
# a misplaced norm or a skipped convolution cannot hide. The model is saved as a HuggingFace checkpoint and
# converted with Qwen4/convert_weights.py at FP32 and BF16. No network, no GPU, no 27B checkpoint.
#
# The geometry exercises what a real checkpoint at short context would hide:
#   - indexer budget 8 at compress ratio 4, so QSA selects 2 of up to 8 blocks inside the 32-token capture;
#   - an n-gram base near 1,000, so hash collisions and the floor-mod are exercised;
#   - PLE on 1-based layer 2 (index 1), not layer 0; EOS tokens inside the sequence, one ending a chunk;
#   - full_attention_interval 4, so both mixer kinds appear;
#   - 16 n-gram shards, so a lexical shard order differs from the numeric one (shard_10 sorts before shard_2);
#   - a 64-wide indexer head under a 32-dimension rotary width, so the indexer's partial rotation shows.
#
# Three variants. --variant moe is qwen4_exp as written: a routed MoE with a gated shared expert on every
# layer. --variant dense substitutes the reference's own SwiGLU MLP for every MoE block (Qwen4.md 3.5).
# --variant a3b is Qwen/Qwen4-35B-A3B's class, qwen4_moe, with that checkpoint's n-gram padding of 512 rows
# (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md, phase A); its modeling code is qwen4_exp's, so at this scale the class,
# its config path and the padding are what it adds. Its n-gram base differs so that the padding binds.
#
# moe and dense run on transformers 5.16 or later; a3b needs the release that ships qwen4_moe (5.27.1 was read).
# The indexer's output changed between them -- a mask through 5.19, key indices by 5.27 -- and the capture
# records both as the same [query, key] selection, so a capture's format does not depend on the version.
#
# One capture holds three runs of the same weights:
#   chunked  the prompt prefilled in two chunks through the cache, then one-token decode steps. Every
#            component's input and output is recorded per step: n-gram ids, PLE, each gated residual,
#            each mixer, the indexer's selected sets, the MLP, each layer's stream, the final mixer, logits.
#   full     the whole sequence in one uncached pass: logits at every position, and the chunked run's
#            agreement with it, which is the reference checking its own cache.
#   dense    the whole sequence with the indexer's budget lifted past the sequence length: dense causal
#            attention over the same weights, the Phase 4 gate's reference (Qwen4.md 8.3).
#
# Beside the capture, each PLE layer's assembled n-gram table (`weights.layer<i>.ple.ngram_table`), a text file of
# its int64 hash constants, which no tensor dtype Mila's tests read can hold, and weights_fp32.safetensors: every
# other floating weight under its HuggingFace name, without the int64 buffers Mila's reader refuses.
#
#   python hf_qwen4_tiny_reference.py --variant moe --output-dir ../../../../Data/Models/Qwen4/qwen4_tiny_moe
#   python hf_qwen4_tiny_reference.py --variant dense --output-dir ../../../../Data/Models/Qwen4/qwen4_tiny_dense
#   python hf_qwen4_tiny_reference.py --variant a3b --output-dir ../../../../Data/Models/Qwen4/qwen4_tiny_a3b

import argparse
import sys
from pathlib import Path

sys.path.insert( 0, str( Path( __file__ ).resolve().parent ) )

import torch
import transformers
from safetensors.torch import save_file
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextMLP

from convert_weights import convert_qwen4


# The prompt prefills as two chunks; the first ends on an EOS, so the n-gram history crosses a chunk
# boundary at a segment boundary.
PREFILL_CHUNKS = ( 13, 11 )
DECODE_TOKENS = 8
EOS_TOKEN_ID = 5
EOS_POSITIONS = ( 9, 12, 27 )

DENSE_INTERMEDIATE_SIZE = 512

VARIANTS = ( 'moe', 'dense', 'a3b' )

# Qwen/Qwen4-35B-A3B pads each n-gram table to a multiple of 512 rows; Flash-Next and the other variants, 128.
# At the other variants' base of 1,000 the table has 16,826 rows, which both divisors pad to 16,896; a base of
# 1,100 gives 18,634 rows, padded to 18,944 at 512 and 18,688 at 128, so the padding is exercised.
A3B_NGRAM_DIVISOR = 512
A3B_NGRAM_BASE = 1100

# Inside the dense-exact prefix every query selects every key it sees, so attention there is exactly dense. The
# logits can still differ by rounding, 1.2e-7 for moe on transformers 5.19 and 5.27.1 with torch 2.11: on 5.27.1
# attention output there is bit-equal and the difference first appears in the next MoE, where later tokens route
# to other experts in the two runs. 1e-5 is the absolute tolerance the component gates hold FP32 to (Qwen4.md 9,
# phase 2).
DENSE_PREFIX_TOLERANCE = 1e-5


def model_class( variant: str ):
    if variant == 'a3b':
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

        return Qwen4MoeForCausalLM

    return Qwen4ExpForCausalLM


def tiny_config( variant: str = 'moe' ) -> Qwen4ExpTextConfig:
    config_class = Qwen4ExpTextConfig

    if variant == 'a3b':
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

        config_class = Qwen4MoeTextConfig

    config = config_class(
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        hidden_act='silu',
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_parameters={
            'rope_type': 'default',
            'rope_theta': 10000000.0,
            'partial_rotary_factor': 0.25,
            'mrope_section': [ 6, 5, 5 ],
            'mrope_interleaved': True,
        },
        full_attention_interval=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        output_gate_type='sigmoid',
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[ 2 ],
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=A3B_NGRAM_BASE if variant == 'a3b' else 1000,
        make_ngram_vocab_size_divisible_by=A3B_NGRAM_DIVISOR if variant == 'a3b' else 128,
        split_ngram_parts=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=8,
        indexer_compress_ratio=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        norm_topk_prob=True,
        eos_token_id=EOS_TOKEN_ID )

    config._attn_implementation = 'eager'

    return config


def substitute_dense_feedforward( model: Qwen4ExpForCausalLM, config: Qwen4ExpTextConfig ):
    for layer in model.model.layers:
        layer.mlp = Qwen4ExpTextMLP( config, intermediate_size=DENSE_INTERMEDIATE_SIZE )


def randomize( model: torch.nn.Module, seed: int ):
    """Every floating tensor drawn; the int64 n-gram constants are left as the reference derives them.

    Qwen's norms scale by (1 + weight), so their weights are drawn around zero. The DeltaNet's gated norm
    scales by its raw weight, so it is drawn around one. A_log keeps the decay in the range the reference
    initializes it to.
    """
    generator = torch.Generator().manual_seed( seed )

    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not tensor.is_floating_point():
                continue

            if name.endswith( 'linear_attn.norm.weight' ):
                tensor.copy_( 0.5 + torch.rand( tensor.shape, generator=generator ) )
            elif 'norm' in name and name.endswith( 'weight' ):
                tensor.copy_( torch.rand( tensor.shape, generator=generator ) - 0.5 )
            elif name.endswith( 'A_log' ):
                tensor.copy_( ( 1.0 + 15.0 * torch.rand( tensor.shape, generator=generator ) ).log() )
            elif name.endswith( 'conv1d.weight' ):
                tensor.copy_( torch.randn( tensor.shape, generator=generator ) * 0.3 )
            else:
                tensor.copy_( torch.randn( tensor.shape, generator=generator ) * 0.05 )


def sequence_ids( total: int, vocab_size: int ):
    ids = [ ( i * 37 + 11 ) % vocab_size for i in range( total ) ]

    for position in EOS_POSITIONS:
        ids[ position ] = EOS_TOKEN_ID

    # A stray EOS from the formula would move a segment boundary the capture does not name.
    for position, token in enumerate( ids ):
        if token == EOS_TOKEN_ID and position not in EOS_POSITIONS:
            raise ValueError( f'sequence formula produced EOS at position {position}' )

    return ids


class Capture:
    """Records named tensors per step, batch axis dropped, floats as FP32 and ids as int32."""

    def __init__( self ):
        self.tensors = {}
        self.step = None

    def put( self, name: str, tensor: torch.Tensor ):
        key = f'{self.step}.{name}'

        if key in self.tensors:
            raise KeyError( f'{key} recorded twice' )

        value = tensor.detach()[ 0 ]

        if value.is_floating_point():
            value = value.to( torch.float32 )
        else:
            value = value.to( torch.int32 )

        self.tensors[ key ] = value.contiguous().clone()


def selected_mask( output: torch.Tensor, key_length: int ) -> torch.Tensor:
    """The indexer's selection as 1 where a key is selected, [batch, query, key]. Through transformers 5.19 the
    indexer returns an additive or boolean mask [batch, 1, query, key]; by 5.27 it returns the selected keys'
    indices [batch, query, slots], -1 in an empty slot."""
    if output.is_floating_point():
        return ( output == 0 )[ :, 0 ].to( torch.int32 )

    if output.dtype == torch.bool:
        return output[ :, 0 ].to( torch.int32 )

    # Empty slots scatter into one extra column, which is dropped.
    indices = torch.where( output >= 0, output, key_length ).long()
    selected = torch.zeros( ( *output.shape[ :-1 ], key_length + 1 ), dtype=torch.int32 )
    selected.scatter_( -1, indices, 1 )

    return selected[ ..., : key_length ]


def indexer_key_length( module, inputs, kwargs ) -> int:
    """How many keys the indexer's call sees: the layer's cache, which transformers 5.27 updates before the
    indexer runs, or the call's own tokens when there is no cache."""
    cache = kwargs.get( 'cache', kwargs.get( 'past_key_values' ) )

    if cache is None and len( inputs ) > 3:
        cache = inputs[ 3 ]

    hidden_states = kwargs[ 'hidden_states' ] if 'hidden_states' in kwargs else inputs[ 0 ]

    return cache.get_seq_length( module.layer_idx ) if cache is not None else hidden_states.shape[ 1 ]


def register_selection_hooks( model, store: dict ):
    """Each full-attention layer's selection, [query, key], kept per layer for an uncached pass."""
    handles = []

    for index, layer in enumerate( model.model.layers ):
        if layer.layer_type == 'linear_attention':
            continue

        def hook( module, inputs, kwargs, output, index=index ):
            store[ index ] = selected_mask( output, indexer_key_length( module, inputs, kwargs ) )[ 0 ]

        handles.append( layer.self_attn.indexer.register_forward_hook( hook, with_kwargs=True ) )

    return handles


def register_hooks( model: Qwen4ExpForCausalLM, capture: Capture ):
    handles = []
    text_model = model.model

    def output_hook( name ):
        return lambda module, inputs, output: capture.put( name, output )

    handles.append( text_model.embed_tokens.register_forward_hook( output_hook( 'embedding' ) ) )

    for index, layer in enumerate( text_model.layers ):
        prefix = f'layer{index}'

        def layer_input( module, inputs, prefix=prefix ):
            capture.put( f'{prefix}.input', inputs[ 0 ] )

        handles.append( layer.register_forward_pre_hook( layer_input ) )
        handles.append( layer.register_forward_hook( output_hook( f'{prefix}.output' ) ) )

        for residual_name in ( 'attn_residual', 'mlp_residual' ):
            residual = layer.attn_hyper_connection if residual_name == 'attn_residual' else layer.mlp_hyper_connection

            def residual_hook( module, inputs, output, name=f'{prefix}.{residual_name}' ):
                mixed, stream, injection = output
                capture.put( f'{name}.stream', stream )
                capture.put( f'{name}.mixed', mixed )
                capture.put( f'{name}.injection', injection )

            handles.append( residual.register_forward_hook( residual_hook ) )

        if layer.layer_type == 'linear_attention':
            handles.append( layer.linear_attn.register_forward_hook( output_hook( f'{prefix}.mixer' ) ) )
        else:
            def attention_hook( module, inputs, output, prefix=prefix ):
                capture.put( f'{prefix}.mixer', output[ 0 ] )

            def indexer_hook( module, inputs, kwargs, output, prefix=prefix ):
                key_length = indexer_key_length( module, inputs, kwargs )
                capture.put( f'{prefix}.indexer.selected', selected_mask( output, key_length ) )

            handles.append( layer.self_attn.register_forward_hook( attention_hook ) )
            handles.append( layer.self_attn.indexer.register_forward_hook( indexer_hook, with_kwargs=True ) )

        handles.append( layer.mlp.register_forward_hook( output_hook( f'{prefix}.mlp' ) ) )

        if layer.ple is not None:
            def ngram_ids_hook( module, inputs, prefix=prefix ):
                capture.put( f'{prefix}.ple.ngram_ids', inputs[ 0 ] )

            ngram = layer.ple.ple_embedding
            handles.append( ngram.ngram_embedding.register_forward_pre_hook( ngram_ids_hook ) )
            handles.append( ngram.register_forward_hook( output_hook( f'{prefix}.ple.ngram_embedding' ) ) )
            handles.append( layer.ple.register_forward_hook( output_hook( f'{prefix}.ple.output' ) ) )

    def mixer_input( module, inputs ):
        capture.put( 'final_mixer.stream', inputs[ 0 ] )

    handles.append( text_model.hyper_connection_mixer.register_forward_pre_hook( mixer_input ) )
    handles.append( text_model.hyper_connection_mixer.register_forward_hook( output_hook( 'final_mixer.mixed' ) ) )

    return handles


def run_chunked( model, tokens: torch.Tensor, capture: Capture ):
    """The prompt in chunks through the cache, then one token per decode step; returns each step's logits."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache( config=model.config )
    steps = []
    start = 0

    for index, length in enumerate( PREFILL_CHUNKS ):
        steps.append( ( f'prefill{index}', start, start + length ) )
        start += length

    for index in range( DECODE_TOKENS ):
        steps.append( ( f'decode{index}', start, start + 1 ) )
        start += 1

    logits = []

    for step, begin, end in steps:
        capture.step = step
        output = model( input_ids=tokens[ :, begin : end ], past_key_values=cache, use_cache=True )
        cache = output.past_key_values
        capture.put( 'logits', output.logits )
        logits.append( output.logits[ 0 ] )

    capture.step = None

    return steps, torch.cat( logits, dim=0 )


def lift_indexer_budget( model, total: int ):
    """Every indexer keeps every complete block: QSA reduces to dense causal attention."""
    for layer in model.model.layers:
        if layer.layer_type != 'linear_attention':
            indexer = layer.self_attn.indexer
            indexer.token_budget = total
            indexer.block_topk = total


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( '--seed', type=int, default=20261008 )
    parser.add_argument( '--variant', choices=VARIANTS, default='moe' )
    parser.add_argument( '--output-dir', type=Path, required=True )
    parser.add_argument( '--skip-conversion', action='store_true',
        help='Write the checkpoint and the capture only' )
    arguments = parser.parse_args()

    output = arguments.output_dir.resolve()
    checkpoint = output / 'hf_checkpoint'

    config = tiny_config( arguments.variant )
    torch.manual_seed( arguments.seed )
    model = model_class( arguments.variant )( config )

    if arguments.variant == 'dense':
        substitute_dense_feedforward( model, config )

    model.eval()
    randomize( model, arguments.seed + 1 )

    output.mkdir( parents=True, exist_ok=True )
    model.save_pretrained( checkpoint, safe_serialization=True )

    total = sum( PREFILL_CHUNKS ) + DECODE_TOKENS
    ids = sequence_ids( total, config.vocab_size )
    tokens = torch.tensor( [ ids ], dtype=torch.long )

    capture = Capture()
    handles = register_hooks( model, capture )

    with torch.no_grad():
        steps, chunked_logits = run_chunked( model, tokens, capture )

    for handle in handles:
        handle.remove()

    selections = {}
    handles = register_selection_hooks( model, selections )

    with torch.no_grad():
        full_logits = model( input_ids=tokens, use_cache=False ).logits[ 0 ]

    for handle in handles:
        handle.remove()

    with torch.no_grad():
        lift_indexer_budget( model, total )
        dense_logits = model( input_ids=tokens, use_cache=False ).logits[ 0 ]

    cache_error = ( chunked_logits - full_logits ).abs().max().item()
    selection_effect = ( full_logits - dense_logits ).abs().max().item()

    tensors = dict( capture.tensors )
    tensors[ 'tokens' ] = torch.tensor( ids, dtype=torch.int32 )

    # Each PLE layer's assembled table, and its int64 hash constants as decimal text: Mila's tests read FP32 and
    # INT32 tensors only, and a multiplier does not fit either.
    constants = []

    for index, layer in enumerate( model.model.layers ):
        if layer.ple is None:
            continue

        ngram = layer.ple.ple_embedding
        tensors[ f'weights.layer{index}.ple.ngram_table' ] = ngram.ngram_embedding.weight.detach().to( torch.float32 ).contiguous()

        for key, buffer in ( ( 'multipliers', ngram.layer_multipliers ), ( 'head_vocab_sizes', ngram.ngram_heads_vocab_sizes ),
                             ( 'head_offsets', ngram.ngram_heads_offsets ) ):
            constants.append( f'layer{index}.{key}=' + ','.join( str( int( value ) ) for value in buffer.tolist() ) )

        constants.append( f'layer{index}.table_rows={ngram.ngram_embedding.weight.shape[ 0 ]}' )

    ( output / f'qwen4_tiny_{arguments.variant}_ngram_constants.txt' ).write_text( '\n'.join( constants ) + '\n' )

    # The checkpoint's floating tensors under their HuggingFace names, as one FP32 file: Mila's safetensors reader
    # refuses a file that holds the int64 n-gram buffers, and the component gates load weights from here.
    floating = { name: tensor.detach().to( torch.float32 ).contiguous() for name, tensor in model.state_dict().items()
                 if tensor.is_floating_point() and 'ngram_embedding' not in name }
    save_file( floating, str( output / 'weights_fp32.safetensors' ) )
    tensors[ 'full.logits' ] = full_logits.to( torch.float32 ).contiguous()
    tensors[ 'dense.logits' ] = dense_logits.to( torch.float32 ).contiguous()

    # The budget first binds where a query sees more than budget + compress_ratio - 1 tokens.
    dense_exact_positions = config.indexer_budget + config.indexer_compress_ratio - 1

    save_file( tensors, str( output / f'qwen4_tiny_{arguments.variant}_reference.safetensors' ), metadata={
        'variant': arguments.variant,
        'steps': ','.join( f'{step}:{begin}:{end}' for step, begin, end in steps ),
        'eos_token_id': str( EOS_TOKEN_ID ),
        'dense_exact_positions': str( dense_exact_positions ),
        'seed': str( arguments.seed ),
        'transformers': transformers.__version__,
        'torch': torch.__version__,
    } )

    if not arguments.skip_conversion:
        convert_qwen4( checkpoint.as_posix(), str( output / f'qwen4_tiny_{arguments.variant}_fp32.bin' ), 'float32' )
        convert_qwen4( checkpoint.as_posix(), str( output / f'qwen4_tiny_{arguments.variant}_bf16.bin' ), 'bfloat16' )

    print( f'\nwrote {output}' )
    print( f'{len( tensors )} captured tensors over steps {[ step for step, _, _ in steps ]}' )
    print( f'chunked against full logits, max |difference| {cache_error:.3e}' )
    # The prefix where the budget cannot bind must be exactly dense: every query there selects every key it sees.
    # Past it, selection must change something, or the capture does not exercise QSA at all.
    causal = torch.tril( torch.ones( total, total, dtype=torch.int32 ) )[ : dense_exact_positions ]

    for index, selected in selections.items():
        if not torch.equal( selected[ : dense_exact_positions ], causal ):
            raise RuntimeError( f'layer {index}: a query in the dense-exact prefix did not select every key it sees' )

    prefix_error = ( full_logits[ : dense_exact_positions ] - dense_logits[ : dense_exact_positions ] ).abs().max().item()
    print( f'selection against dense logits, max |difference| {selection_effect:.3e}; through position '
           f'{dense_exact_positions - 1}, every key selected in {len( selections )} layers and logits within {prefix_error:.3e}' )

    if prefix_error > DENSE_PREFIX_TOLERANCE:
        raise RuntimeError( f'logits inside the dense-exact prefix differ by {prefix_error:.3e}, '
                            f'more than rounding ({DENSE_PREFIX_TOLERANCE:.0e})' )

    if selection_effect == 0.0:
        raise RuntimeError( 'selection never changed a logit: the capture does not exercise QSA' )


if __name__ == '__main__':
    main()
