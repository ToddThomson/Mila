"""HuggingFace's Qwen 4 vision tower on images made here, for Mila's to be held to (Qwen4-MoE.md section 2.1).

Writes each image as 8-bit pixels, what the 35B-A3B's tower makes of it in FP32 and in BF16, and for the smallest image the
stream after the patch projection and after each layer, so that a difference can be traced to its layer. Mila computes in
BF16, so the yardstick is HuggingFace's own BF16 run against its FP32 one. That error more than doubles from one small image
to another, half of it in a twentieth of the tokens, so there are images enough to add their errors up. They are synthetic: a
gradient with noise and flat areas, so no image library is needed and the resize is not part of the comparison.

Read by the Qwen4VisionTowerCudaTests in Lib/Tests.

Usage:
    python Qwen4/hf_qwen4_vision_tower_reference.py --model Qwen/Qwen4-35B-A3B \
        --output <weights-dir>/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_image_reference.safetensors
    python Qwen4/hf_qwen4_vision_tower_reference.py --model <checkpoint-dir> --weights <safetensors with model.visual.*> --output <file>
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse

import torch
from safetensors.torch import save_file

from convert_image import tower_layout, tower_state

# Columns by rows of soft tokens, each 2 x 2 patches: a 2560 x 1440 screen, sixteen small pictures taller than wide, a strip,
# and one token alone.
CASES = { 'screen': ( 80, 45 ), **{ f'small_{i}': ( 14, 20 ) for i in range( 16 ) }, 'strip': ( 90, 1 ), 'single': ( 1, 1 ) }
TRACED = 'single'


def synthetic_image( columns: int, rows: int, side: int, seed: int ):
    generator = torch.Generator().manual_seed( seed )
    height, width = rows * side, columns * side

    y = torch.linspace( 0, 1, height ).view( height, 1, 1 )
    x = torch.linspace( 0, 1, width ).view( 1, width, 1 )
    image = 0.5 * x + 0.3 * y + 0.2 * torch.rand( height, width, 3, generator=generator )

    # Every third token's square of the diagonal is one flat colour, black and white among them.
    for index in range( 1, max( rows, columns ), 3 ):
        r, c = index % rows, index % columns
        image[ r * side:( r + 1 ) * side, c * side:( c + 1 ) * side ] = ( index % 9 ) / 7.0

    return ( image.clamp( 0, 1 ) * 255 ).round().to( torch.uint8 )


def patches_of( image, patch: int, merge: int, frames: int ):
    """The image as Qwen's processor gives it: a merged square's patches together, each colour, frame, row, column."""
    height, width = image.shape[ 0 ] // patch, image.shape[ 1 ] // patch
    values = 2.0 * ( image.float() / 255 ) - 1.0
    patches = values.view( height // merge, merge, patch, width // merge, merge, patch, 3 ).permute( 0, 3, 1, 4, 6, 2, 5 )
    patches = patches.reshape( height * width, 3, 1, patch, patch ).expand( -1, -1, frames, -1, -1 )

    return patches.reshape( height * width, -1 ), torch.tensor( [ [ 1, height, width ] ] )


def main():
    parser = argparse.ArgumentParser( description=__doc__.splitlines()[ 0 ] )
    parser.add_argument( '--model', default='Qwen/Qwen4-35B-A3B' )
    parser.add_argument( '--weights', help='One safetensors file with the model.visual.* tensors, in place of the shards' )
    parser.add_argument( '--device', default='cuda' )
    parser.add_argument( '--output', type=Path, required=True )
    args = parser.parse_args()

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    config, state = tower_state( args.model, args.weights )
    vision = Qwen4MoeVisionConfig( **config[ 'vision_config' ] )
    vision._attn_implementation = 'sdpa'

    # The converter states the theta that HuggingFace fills in for a config without one.
    theta = tower_layout( config )[ 0 ][ 'image_rope_theta' ]

    if vision.rope_parameters[ 'rope_theta' ] != theta:
        raise ValueError( f"HuggingFace turns by theta {vision.rope_parameters[ 'rope_theta' ]}, the converter writes {theta}" )

    tower = Qwen4MoeVisionModel( vision ).eval()
    tower.load_state_dict( state, strict=True )

    traced = []
    tower.patch_embed.register_forward_hook( lambda _, __, output: traced.append( output ) )

    for block in tower.blocks:
        block.register_forward_hook( lambda _, __, output: traced.append( output[ 0 ] if isinstance( output, tuple ) else output ) )

    side = vision.patch_size * vision.spatial_merge_size
    images = { case: synthetic_image( *grid, side, seed ) for seed, ( case, grid ) in enumerate( CASES.items() ) }
    tensors = { f'{case}.pixels': image.contiguous() for case, image in images.items() }

    # The weights are BF16 as shipped, so an FP32 run loses nothing to the conversion.
    for name, dtype in ( ( 'fp32', torch.float32 ), ( 'bf16', torch.bfloat16 ) ):
        tower.to( args.device, dtype )

        for case, image in images.items():
            traced.clear()
            patches, grid = patches_of( image, vision.patch_size, vision.spatial_merge_size, vision.temporal_patch_size )

            with torch.no_grad():
                output = tower( patches.to( args.device ), grid.to( args.device ) ).pooler_output

            tensors[ f'{case}.{name}' ] = output.float().cpu().contiguous()

            if case == TRACED:
                tensors[ f'{case}.{name}.layers' ] = torch.stack( traced ).float().cpu().contiguous()

    for case, ( columns, rows ) in CASES.items():
        fp32, bf16 = tensors[ f'{case}.fp32' ], tensors[ f'{case}.bf16' ]
        relative = ( bf16 - fp32 ).norm() / fp32.norm()
        print( f'{case:8s} {columns:3d} x {rows:2d} tokens: mean |output| {fp32.abs().mean():.5f}, '
               f'HF BF16 relative L2 from FP32 {relative:.5f}' )

    save_file( tensors, args.output )
    print( f'Wrote {args.output}' )


if __name__ == '__main__':
    main()
