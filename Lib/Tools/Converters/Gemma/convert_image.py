"""Convert the image input of a Gemma 4 checkpoint to Mila format, as a file of its own.

Gemma 4 12B has no vision tower: an embedder projects 48 x 48 pixel patches straight into the decoder's width
(Specifications/Dnn/Models/Gemma/Gemma4Modality.md 2.2). The file is separate from the text model's, so a build or a
deployment that does not take images never reads it. ExportArtifact packages it under the role `image`.

Mapping (HF -> Mila), all BF16:

    model.vision_embedder.patch_ln1.{weight,bias}      -> image_embedder.patch_norm.{weight,bias}        [6912]
    model.vision_embedder.patch_dense.{weight,bias}    -> image_embedder.patch_proj.{weight,bias}        [3840, 6912]
    model.vision_embedder.patch_ln2.{weight,bias}      -> image_embedder.patch_proj_norm.{weight,bias}   [3840]
    model.vision_embedder.pos_embedding [1120,2,3840]  -> image_embedder.position_embedding.wte          [2240, 3840]
    model.vision_embedder.pos_norm.{weight,bias}       -> image_embedder.position_norm.{weight,bias}     [3840]
    (no weight: RMSNorm without a scale)               -> image_embedder.multimodal.norm.weight          ones [3840]
    model.embed_vision.embedding_projection.weight     -> image_embedder.multimodal.proj.weight          [3840, 3840]

The position table is written as its rows lie in memory: row 2p is column p's vector, row 2p + 1 is row p's.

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

EMBEDDER = 'image_embedder'
SOURCE_PREFIXES = ( 'model.vision_embedder.', 'model.embed_vision.' )


def resolve_image_geometry( config: dict ) -> dict:
    """The embedder's geometry, refusing a checkpoint whose images go through a vision tower."""
    vision = _value( config, 'vision_config', {} )

    if vision.get( 'model_type' ) != 'gemma4_unified_vision':
        raise ValueError( f"vision_config is {vision.get( 'model_type' )!r}; this converts the encoder-free "
                          "embedder of gemma4_unified_vision only" )

    return {
        'image_patch_size': vision[ 'patch_size' ] * vision[ 'pooling_kernel_size' ],
        'image_embedding_dim': vision[ 'mm_embed_dim' ],
        'image_position_count': vision[ 'mm_posemb_size' ],
        'embedding_dim': config[ 'text_config' ][ 'hidden_size' ],
        'norm_epsilon': vision[ 'rms_norm_eps' ],
    }


def expand_image_tensor_map( geometry: dict ):
    embedder = 'model.vision_embedder'
    tensors = []

    for mila, source in ( ( 'patch_norm', 'patch_ln1' ), ( 'patch_proj', 'patch_dense' ),
                          ( 'patch_proj_norm', 'patch_ln2' ), ( 'position_norm', 'pos_norm' ) ):
        for parameter in ( 'weight', 'bias' ):
            tensors.append( GemmaTensor( f'{EMBEDDER}.{mila}.{parameter}', ( f'{embedder}.{source}.{parameter}', ) ) )

    tensors += [
        GemmaTensor( f'{EMBEDDER}.position_embedding.wte', ( f'{embedder}.pos_embedding', ) ),
        GemmaTensor( f'{EMBEDDER}.multimodal.norm.weight', (), 'unit', geometry[ 'image_embedding_dim' ] ),
        GemmaTensor( f'{EMBEDDER}.multimodal.proj.weight', ( 'model.embed_vision.embedding_projection.weight', ) ),
    ]

    return tensors


def _expected_shape( name: str, geometry: dict ):
    """Each tensor's shape as Mila loads it, from the config alone."""
    width = geometry[ 'image_embedding_dim' ]
    patch = geometry[ 'image_patch_size' ] ** 2 * 3

    return {
        'patch_norm.weight': ( patch, ),
        'patch_norm.bias': ( patch, ),
        'patch_proj.weight': ( width, patch ),
        'position_embedding.wte': ( 2 * geometry[ 'image_position_count' ], width ),
        'multimodal.proj.weight': ( geometry[ 'embedding_dim' ], width ),
    }.get( name.removeprefix( EMBEDDER + '.' ), ( width, ) )


def convert_image( model_name: str, output_path: str ):
    root = _resolve_checkpoint( model_name )
    geometry = resolve_image_geometry( json.loads( ( root / 'config.json' ).read_text( encoding='utf-8' ) ) )

    print( 'Resolved image embedder config:' )
    for k, v in geometry.items():
        print( f'  {k:22s} {v}' )

    checkpoint = ShardedCheckpoint( root )
    tensors = expand_image_tensor_map( geometry )

    raw_name = model_name.rstrip( '/\\' ).replace( '\\', '/' ).rsplit( '/', 1 )[ -1 ]

    writer = MilaStreamingWeightWriter( output_path )
    writer.set_metadata( {
        'architecture': 'gemma_image',
        'model_name': raw_name.replace( '.', '_' ).replace( '-', '_' ),
        'dtype': 'bfloat16',
        **geometry } )

    for tensor in tensors:
        shape = tuple( _output_shape( tensor, checkpoint ) )
        want = _expected_shape( tensor.mila, geometry )

        # The table's two axes per position become rows, with no element moved.
        if tensor.mila.endswith( '.wte' ) and len( shape ) == 3:
            shape = ( shape[ 0 ] * shape[ 1 ], shape[ 2 ] )

        if shape != want:
            raise ValueError( f'{tensor.mila}: checkpoint gives {shape}, the config implies {want}' )

        writer.declare( tensor.mila, 'bfloat16', shape )

    with writer:
        for tensor in tensors:
            data = _materialize( tensor, checkpoint, 'bfloat16' )
            writer.write( tensor.mila, data.reshape( _expected_shape( tensor.mila, geometry ) ) )

    consumed = { source for tensor in tensors for source in tensor.sources }
    unconsumed = { name for name in checkpoint.names() if name.startswith( SOURCE_PREFIXES ) } - consumed

    if unconsumed:
        raise ValueError( f'{len( unconsumed )} image tensors were not consumed: {sorted( unconsumed )[ :10 ]}' )

    print( f'\n  {len( tensors )} Mila tensors, every image tensor of the checkpoint consumed' )
    print( f'  Output: {output_path}' )


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description="Convert a Gemma 4 checkpoint's image input to Mila format" )
    parser.add_argument( '--model', type=str, required=True, help='HuggingFace name or a local checkpoint directory' )
    parser.add_argument( '--output', type=str, required=True, help='Output path for the Mila weight file' )

    args = parser.parse_args()
    convert_image( args.model, args.output )
