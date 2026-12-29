"""HuggingFace's Gemma 4 vision tower on patches made here, for Mila's to be held to (Gemma4Modality.md section 6).

Writes the patches, what the 26B-A4B's tower and its projection make of them in FP32 and in BF16, and for the smallest
image the stream after the embedding and after each layer, so that a difference can be traced to its layer. Mila computes
in BF16, so the yardstick is HuggingFace's own BF16 run against its FP32 one. The images are synthetic: a gradient with
noise and flat areas, so no image library is needed and the resize is not part of the comparison.

Read by the GemmaVisionTowerCudaTests in Lib/Tests.

Usage:
    python Gemma/hf_gemma_vision_tower_reference.py \
        --output <weights-dir>/Gemma/gemma4_26b_a4b_it_qat_image_reference.safetensors
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse

import torch
from safetensors.torch import save_file

from common import ShardedCheckpoint
from convert_weights import _resolve_checkpoint

# Columns by rows of soft tokens, each 3 x 3 patches: the default budget whole, a strip, and one token alone.
CASES = { 'full': ( 20, 14 ), 'strip': ( 90, 1 ), 'single': ( 1, 1 ) }
TRACED = 'single'
PATCH = 16
POOL = 3


def synthetic_patches( columns: int, rows: int, seed: int ):
    generator = torch.Generator().manual_seed( seed )
    side = PATCH * POOL
    height, width = rows * side, columns * side

    y = torch.linspace( 0, 1, height ).view( height, 1, 1 )
    x = torch.linspace( 0, 1, width ).view( 1, width, 1 )
    image = 0.5 * x + 0.3 * y + 0.2 * torch.rand( height, width, 3, generator=generator )

    # Every third token's square of the diagonal is one flat colour, black and white among them.
    for index in range( 1, max( rows, columns ), 3 ):
        r, c = index % rows, index % columns
        image[ r * side:( r + 1 ) * side, c * side:( c + 1 ) * side ] = ( index % 9 ) / 7.0

    # Pixels are whole 8-bit values, as an image's are.
    image = ( image.clamp( 0, 1 ) * 255 ).round() / 255

    across, down = columns * POOL, rows * POOL
    patches = image.view( down, PATCH, across, PATCH, 3 ).permute( 0, 2, 1, 3, 4 ).reshape( down * across, -1 )
    positions = torch.tensor( [ [ c, r ] for r in range( down ) for c in range( across ) ], dtype=torch.int32 )

    return patches.contiguous(), positions


def main():
    parser = argparse.ArgumentParser( description=__doc__.splitlines()[ 0 ] )
    parser.add_argument( '--model', default='google/gemma-4-26B-A4B-it-qat-q4_0-unquantized' )
    parser.add_argument( '--device', default='cuda' )
    parser.add_argument( '--output', type=Path, required=True )
    args = parser.parse_args()

    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    root = _resolve_checkpoint( args.model )
    config = Gemma4Config.from_pretrained( root )
    config.vision_config._attn_implementation = 'eager'
    checkpoint = ShardedCheckpoint( root )

    tower = Gemma4VisionModel( config.vision_config ).eval()
    tower.load_state_dict( checkpoint.state_dict_for( 'model.vision_tower.' ), strict=True )
    projection = Gemma4MultimodalEmbedder( config.vision_config, config.text_config ).eval()
    projection.load_state_dict( checkpoint.state_dict_for( 'model.embed_vision.' ), strict=True )

    traced = []
    tower.patch_embedder.register_forward_hook( lambda _, __, output: traced.append( output ) )

    for layer in tower.encoder.layers:
        layer.register_forward_hook(
            lambda _, __, output: traced.append( output[ 0 ] if isinstance( output, tuple ) else output ) )

    tensors = {}
    patches_of = {}

    for seed, ( case, ( columns, rows ) ) in enumerate( CASES.items() ):
        patches, positions = synthetic_patches( columns, rows, seed )
        patches_of[ case ] = ( patches, positions )
        tensors[ f'{case}.pixel_values' ] = patches

    # The weights are BF16 as shipped, so an FP32 run loses nothing to the conversion.
    for name, dtype in ( ( 'fp32', torch.float32 ), ( 'bf16', torch.bfloat16 ) ):
        tower.to( args.device, dtype )
        projection.to( args.device, dtype )

        for case, ( patches, positions ) in patches_of.items():
            traced.clear()

            with torch.no_grad():
                hidden = tower( patches[ None ].to( args.device ), positions[ None ].long().to( args.device ) ).last_hidden_state
                output = projection( hidden.view( 1, -1, hidden.shape[ -1 ] ) )[ 0 ]

            tensors[ f'{case}.{name}' ] = output.float().cpu().contiguous()

            if case == TRACED:
                tensors[ f'{case}.{name}.layers' ] = torch.cat( traced ).float().cpu().contiguous()

    for case, ( columns, rows ) in CASES.items():
        fp32, bf16 = tensors[ f'{case}.fp32' ], tensors[ f'{case}.bf16' ]
        error = ( bf16 - fp32 ).abs().mean()
        relative = ( bf16 - fp32 ).norm() / fp32.norm()
        print( f'{case:7s} {columns:3d} x {rows:2d} tokens: mean |output| {fp32.abs().mean():.5f}, HF BF16 mean |difference| '
               f'from FP32 {error:.6f}, relative L2 {relative:.5f}' )

    save_file( tensors, args.output )
    print( f'Wrote {args.output}' )


if __name__ == '__main__':
    main()
