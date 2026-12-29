"""Convert the image input of a Gemma 4 checkpoint to Mila format, as a file of its own.

Gemma 4 12B has no vision tower: an embedder projects 48 x 48 pixel patches straight into the decoder's width. The
26B-A4B has one, over 16 x 16 pixel patches (Specifications/Dnn/Models/Gemma/Gemma4Modality.md 2.2 and 4). The
checkpoint's vision_config says which. The file is separate from the text model's, so a build or a deployment that does
not take images never reads it. ExportArtifact packages it under the role `image`.

The 12B's mapping (HF -> Mila), all BF16:

    model.vision_embedder.patch_ln1.{weight,bias}      -> image_embedder.patch_norm.{weight,bias}        [6912]
    model.vision_embedder.patch_dense.{weight,bias}    -> image_embedder.patch_proj.{weight,bias}        [3840, 6912]
    model.vision_embedder.patch_ln2.{weight,bias}      -> image_embedder.patch_proj_norm.{weight,bias}   [3840]
    model.vision_embedder.pos_embedding [1120,2,3840]  -> image_embedder.position_embedding.wte          [2240, 3840]
    model.vision_embedder.pos_norm.{weight,bias}       -> image_embedder.position_norm.{weight,bias}     [3840]
    (no weight: RMSNorm without a scale)               -> image_embedder.multimodal.norm.weight          ones [3840]
    model.embed_vision.embedding_projection.weight     -> image_embedder.multimodal.proj.weight          [3840, 3840]

The position table is written as its rows lie in memory: row 2p is column p's vector, row 2p + 1 is row p's.

The 26B-A4B's, all BF16, i = 0..26:

    model.vision_tower.patch_embedder.input_proj.weight -> vision_tower.patch_proj.weight                [1152, 768]
    ....patch_embedder.position_embedding_table         -> vision_tower.position_table                   [20480, 1152]
    ....encoder.layers.{i}.input_layernorm.weight       -> vision_tower.layer_{i}.input_norm.weight      [1152]
    ....self_attn.{q,k,v,o}_proj.linear.weight          -> vision_tower.layer_{i}.{q,k,v,o}_proj.weight  [1152, 1152]
    ....self_attn.{q,k}_norm.weight                     -> vision_tower.layer_{i}.{q,k}_norm.weight      [72]
    (no weight: RMSNorm without a scale)                -> vision_tower.layer_{i}.v_norm.weight          ones [72]
    ....post_attention_layernorm.weight                 -> vision_tower.layer_{i}.post_attn_norm.weight  [1152]
    ....pre_feedforward_layernorm.weight                -> vision_tower.layer_{i}.pre_ffn_norm.weight    [1152]
    ....mlp.gate_proj | mlp.up_proj                     -> vision_tower.layer_{i}.mlp.fc_gate_up.weight  [8608, 1152]
    ....mlp.down_proj.linear.weight                     -> vision_tower.layer_{i}.mlp.fc_down.weight     [1152, 4304]
    ....post_feedforward_layernorm.weight               -> vision_tower.layer_{i}.post_ffn_norm.weight   [1152]
    ....std_bias, std_scale                             -> vision_tower.pooler.bias, .scale              [1152]
    (no weight: RMSNorm without a scale)                -> vision_tower.multimodal.norm.weight           ones [1152]
    model.embed_vision.embedding_projection.weight      -> vision_tower.multimodal.proj.weight           [2816, 1152]

Its table's first half is the columns' vectors and its second the rows', as the checkpoint has them.

Usage:
    python Gemma/convert_image.py --model google/gemma-4-12B-it-qat-q4_0-unquantized \
        --output <weights-dir>/Gemma/gemma4_12b_it_qat_image_bf16.bin

    # ExportArtifact --transcode makes the .safetensors a package carries
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse
import json

from common import MilaStreamingWeightWriter, ShardedCheckpoint
from convert_weights import GemmaTensor, _materialize, _output_shape, _resolve_checkpoint, _value

SOURCE_PREFIXES = ( 'model.vision_tower.', 'model.vision_embedder.', 'model.embed_vision.' )


def embedder_layout( config: dict ):
    """The 12B's encoder-free embedder: its metadata, and each Mila tensor with the shape Mila loads it in."""
    vision = config[ 'vision_config' ]
    width = vision[ 'mm_embed_dim' ]
    model_dim = config[ 'text_config' ][ 'hidden_size' ]
    patch_side = vision[ 'patch_size' ] * vision[ 'pooling_kernel_size' ]
    patch = patch_side ** 2 * 3
    positions = vision[ 'mm_posemb_size' ]

    metadata = {
        'architecture': 'gemma_image',
        'image_patch_size': patch_side,
        'image_embedding_dim': width,
        'image_position_count': positions,
        'embedding_dim': model_dim,
        'norm_epsilon': vision[ 'rms_norm_eps' ],
    }

    mila, source = 'image_embedder', 'model.vision_embedder'

    return metadata, [
        ( GemmaTensor( f'{mila}.patch_norm.weight', ( f'{source}.patch_ln1.weight', ) ), ( patch, ) ),
        ( GemmaTensor( f'{mila}.patch_norm.bias', ( f'{source}.patch_ln1.bias', ) ), ( patch, ) ),
        ( GemmaTensor( f'{mila}.patch_proj.weight', ( f'{source}.patch_dense.weight', ) ), ( width, patch ) ),
        ( GemmaTensor( f'{mila}.patch_proj.bias', ( f'{source}.patch_dense.bias', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.patch_proj_norm.weight', ( f'{source}.patch_ln2.weight', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.patch_proj_norm.bias', ( f'{source}.patch_ln2.bias', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.position_norm.weight', ( f'{source}.pos_norm.weight', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.position_norm.bias', ( f'{source}.pos_norm.bias', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.position_embedding.wte', ( f'{source}.pos_embedding', ) ), ( 2 * positions, width ) ),
        ( GemmaTensor( f'{mila}.multimodal.norm.weight', (), 'unit', width ), ( width, ) ),
        ( GemmaTensor( f'{mila}.multimodal.proj.weight', ( 'model.embed_vision.embedding_projection.weight', ) ),
          ( model_dim, width ) ),
    ]


def tower_layout( config: dict ):
    """The 26B-A4B's vision tower, as embedder_layout()."""
    vision = config[ 'vision_config' ]
    width = vision[ 'hidden_size' ]
    hidden = vision[ 'intermediate_size' ]
    heads = vision[ 'num_attention_heads' ]
    head = vision[ 'head_dim' ]
    layers = vision[ 'num_hidden_layers' ]
    positions = vision[ 'position_embedding_size' ]
    model_dim = config[ 'text_config' ][ 'hidden_size' ]

    # What the tower is built without; a checkpoint that has one of these is a different tower.
    unsupported = { 'use_clipped_linears': vision[ 'use_clipped_linears' ], 'attention_bias': vision[ 'attention_bias' ],
                    'standardize off': not vision[ 'standardize' ],
                    'key-value heads': vision[ 'num_key_value_heads' ] != heads, 'head width': heads * head != width,
                    'activation': vision[ 'hidden_activation' ] != 'gelu_pytorch_tanh' }

    if any( unsupported.values() ):
        raise ValueError( f"not the tower Mila builds: {[ name for name, differs in unsupported.items() if differs ]}" )

    metadata = {
        'architecture': 'gemma_vision_tower',
        'image_patch_size': vision[ 'patch_size' ],
        'image_pooling_size': vision[ 'pooling_kernel_size' ],
        'image_embedding_dim': width,
        'image_hidden_dim': hidden,
        'image_num_heads': heads,
        'image_num_layers': layers,
        'image_position_count': positions,
        'image_rope_theta': vision[ 'rope_parameters' ][ 'rope_theta' ],
        'embedding_dim': model_dim,
        'norm_epsilon': vision[ 'rms_norm_eps' ],
    }

    mila, source = 'vision_tower', 'model.vision_tower'
    tensors = [
        ( GemmaTensor( f'{mila}.patch_proj.weight', ( f'{source}.patch_embedder.input_proj.weight', ) ),
          ( width, vision[ 'patch_size' ] ** 2 * 3 ) ),
        ( GemmaTensor( f'{mila}.position_table', ( f'{source}.patch_embedder.position_embedding_table', ) ),
          ( 2 * positions, width ) ),
    ]

    for i in range( layers ):
        to, layer = f'{mila}.layer_{i}', f'{source}.encoder.layers.{i}'

        def norm( name: str, hf: str, extent: int ):
            return GemmaTensor( f'{to}.{name}.weight', ( f'{layer}.{hf}.weight', ) ), ( extent, )

        def linear( name: str, hf: tuple, shape: tuple ):
            return GemmaTensor( f'{to}.{name}.weight', tuple( f'{layer}.{part}.linear.weight' for part in hf ) ), shape

        tensors += [
            norm( 'input_norm', 'input_layernorm', width ),
            linear( 'q_proj', ( 'self_attn.q_proj', ), ( width, width ) ),
            linear( 'k_proj', ( 'self_attn.k_proj', ), ( width, width ) ),
            linear( 'v_proj', ( 'self_attn.v_proj', ), ( width, width ) ),
            norm( 'q_norm', 'self_attn.q_norm', head ),
            norm( 'k_norm', 'self_attn.k_norm', head ),
            ( GemmaTensor( f'{to}.v_norm.weight', (), 'unit', head ), ( head, ) ),
            linear( 'o_proj', ( 'self_attn.o_proj', ), ( width, width ) ),
            norm( 'post_attn_norm', 'post_attention_layernorm', width ),
            norm( 'pre_ffn_norm', 'pre_feedforward_layernorm', width ),
            linear( 'mlp.fc_gate_up', ( 'mlp.gate_proj', 'mlp.up_proj' ), ( 2 * hidden, width ) ),
            linear( 'mlp.fc_down', ( 'mlp.down_proj', ), ( width, hidden ) ),
            norm( 'post_ffn_norm', 'post_feedforward_layernorm', width ),
        ]

    return metadata, tensors + [
        ( GemmaTensor( f'{mila}.pooler.bias', ( f'{source}.std_bias', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.pooler.scale', ( f'{source}.std_scale', ) ), ( width, ) ),
        ( GemmaTensor( f'{mila}.multimodal.norm.weight', (), 'unit', width ), ( width, ) ),
        ( GemmaTensor( f'{mila}.multimodal.proj.weight', ( 'model.embed_vision.embedding_projection.weight', ) ),
          ( model_dim, width ) ),
    ]


LAYOUTS = { 'gemma4_unified_vision': embedder_layout, 'gemma4_vision': tower_layout }


def image_layout( config: dict ):
    """The layout of the checkpoint's image input, refusing one of neither kind."""
    kind = _value( config, 'vision_config', {} ).get( 'model_type' )

    if kind not in LAYOUTS:
        raise ValueError( f'vision_config is {kind!r}; this converts {sorted( LAYOUTS )}' )

    return LAYOUTS[ kind ]( config )


def convert_image( model_name: str, output_path: str ):
    root = _resolve_checkpoint( model_name )
    metadata, layout = image_layout( json.loads( ( root / 'config.json' ).read_text( encoding='utf-8' ) ) )

    print( 'Resolved image input config:' )
    for k, v in metadata.items():
        print( f'  {k:22s} {v}' )

    checkpoint = ShardedCheckpoint( root )
    raw_name = model_name.rstrip( '/\\' ).replace( '\\', '/' ).rsplit( '/', 1 )[ -1 ]

    writer = MilaStreamingWeightWriter( output_path )
    writer.set_metadata( {
        'architecture': metadata.pop( 'architecture' ),
        'model_name': raw_name.replace( '.', '_' ).replace( '-', '_' ),
        'dtype': 'bfloat16',
        **metadata } )

    for tensor, want in layout:
        shape = tuple( _output_shape( tensor, checkpoint ) )

        # A position table's axes become rows, with no element moved.
        if len( shape ) == 3:
            shape = ( shape[ 0 ] * shape[ 1 ], shape[ 2 ] )

        if shape != want:
            raise ValueError( f'{tensor.mila}: checkpoint gives {shape}, the config implies {want}' )

        writer.declare( tensor.mila, 'bfloat16', shape )

    with writer:
        for tensor, shape in layout:
            writer.write( tensor.mila, _materialize( tensor, checkpoint, 'bfloat16' ).reshape( shape ) )

    consumed = { source for tensor, _ in layout for source in tensor.sources }
    unconsumed = { name for name in checkpoint.names() if name.startswith( SOURCE_PREFIXES ) } - consumed

    if unconsumed:
        raise ValueError( f'{len( unconsumed )} image tensors were not consumed: {sorted( unconsumed )[ :10 ]}' )

    print( f'\n  {len( layout )} Mila tensors, every image tensor of the checkpoint consumed' )
    print( f'  Output: {output_path}' )


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description="Convert a Gemma 4 checkpoint's image input to Mila format" )
    parser.add_argument( '--model', type=str, required=True, help='HuggingFace name or a local checkpoint directory' )
    parser.add_argument( '--output', type=str, required=True, help='Output path for the Mila weight file' )

    args = parser.parse_args()
    convert_image( args.model, args.output )
