"""HuggingFace's Gemma 4 image embedder on patches made here, for Mila's to be held to (Gemma4Modality.md section 6).

Writes the patches, their grid positions, and what `Gemma4UnifiedVisionEmbedder` makes of them in FP32 and in BF16. Mila
computes in BF16, so the yardstick is HuggingFace's own BF16 run against its FP32 one. The patches are synthetic -- a
gradient with noise, and flat areas, whose variance the layer norms' epsilon decides -- so no image library is needed and
the resize is not part of the comparison.

Read by the GemmaImageEmbedderCudaTests in Lib/Tests.

Usage:
    python Gemma/hf_gemma_image_reference.py --model google/gemma-4-12B-it-qat-q4_0-unquantized \
        --output <weights-dir>/Gemma/gemma4_12b_it_qat_image_reference.safetensors
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse

import torch
from safetensors.torch import save_file

from common import ShardedCheckpoint
from convert_weights import _resolve_checkpoint

# Columns by rows of 48 x 48 patches: the default budget whole, the longest strip it allows, and one patch alone.
CASES = { 'full': ( 20, 14 ), 'strip': ( 280, 1 ), 'single': ( 1, 1 ) }
PATCH = 48


def synthetic_patches( columns: int, rows: int, seed: int ):
    generator = torch.Generator().manual_seed( seed )
    height, width = rows * PATCH, columns * PATCH

    y = torch.linspace( 0, 1, height ).view( height, 1, 1 )
    x = torch.linspace( 0, 1, width ).view( 1, width, 1 )
    image = ( 0.5 * x + 0.3 * y + 0.2 * torch.rand( height, width, 3, generator=generator ) )

    # Every third patch of the diagonal is one flat colour, black and white among them.
    for index in range( 0, max( rows, columns ), 3 ):
        r, c = index % rows, index % columns
        image[ r * PATCH:( r + 1 ) * PATCH, c * PATCH:( c + 1 ) * PATCH ] = ( index % 9 ) / 6.0

    # Pixels are whole 8-bit values, as an image's are.
    image = ( image.clamp( 0, 1 ) * 255 ).round() / 255

    patches = image.view( rows, PATCH, columns, PATCH, 3 ).permute( 0, 2, 1, 3, 4 ).reshape( rows * columns, -1 )
    positions = torch.tensor( [ [ c, r ] for r in range( rows ) for c in range( columns ) ], dtype=torch.int32 )

    return patches.contiguous(), positions


def main():
    parser = argparse.ArgumentParser( description=__doc__.splitlines()[ 0 ] )
    parser.add_argument( '--model', default='google/gemma-4-12B-it-qat-q4_0-unquantized' )
    parser.add_argument( '--output', type=Path, required=True )
    args = parser.parse_args()

    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedVisionEmbedder

    root = _resolve_checkpoint( args.model )
    config = Gemma4UnifiedConfig.from_pretrained( root )
    checkpoint = ShardedCheckpoint( root )

    state = checkpoint.state_dict_for( 'model.vision_embedder.' )
    state = { name.removeprefix( 'model.vision_embedder.' ): tensor for name, tensor in state.items() }
    state[ 'multimodal_embedder.embedding_projection.weight' ] = checkpoint.tensor(
        'model.embed_vision.embedding_projection.weight' )

    embedder = Gemma4UnifiedVisionEmbedder( config.vision_config, config.text_config ).eval()
    embedder.load_state_dict( state, strict=True )

    tensors = {}

    for seed, ( case, ( columns, rows ) ) in enumerate( CASES.items() ):
        patches, positions = synthetic_patches( columns, rows, seed )
        tensors[ f'{case}.pixel_values' ] = patches
        tensors[ f'{case}.positions' ] = positions

        outputs = {}

        for name, dtype in ( ( 'fp32', torch.float32 ), ( 'bf16', torch.bfloat16 ) ):
            with torch.no_grad():
                outputs[ name ] = embedder.to( dtype )( patches[ None ], positions[ None ].long() )[ 0 ].float()

            tensors[ f'{case}.{name}' ] = outputs[ name ].contiguous()

        # The weights are BF16 as shipped, so the FP32 run above and the next case's lose nothing to the conversion.
        error = ( outputs[ 'bf16' ] - outputs[ 'fp32' ] ).abs().mean()
        print( f"{case:7s} {columns:3d} x {rows:2d}: mean |output| {outputs[ 'fp32' ].abs().mean():.5f}, "
               f'HF BF16 mean |difference| from FP32 {error:.6f}' )

    save_file( tensors, args.output )
    print( f'Wrote {args.output}' )


if __name__ == '__main__':
    main()
