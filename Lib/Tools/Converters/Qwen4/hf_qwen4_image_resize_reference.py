# What HuggingFace's image processor for Qwen 4 makes of drawn pictures: each one's grid and a hash of its squares, for
# Lib/Tests/Dnn/Models/Qwen4/Qwen4.ImagePreparation.cpp, which draws the same pictures and holds Mila's to them.
#
# Needs torchvision and Pillow beside the converters' environment.
#
#   python Qwen4/hf_qwen4_image_resize_reference.py

import sys
from pathlib import Path

import torch
import torchvision
import transformers
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

sys.path.insert( 0, str( Path( __file__ ).resolve().parents[ 1 ] / 'Gemma' ) )
from hf_gemma_image_resize_reference import drawn, fnv

SQUARE = 32
NORMAL_TOKENS = 4096

# The last three round a half to even, down and then up, and are scaled down to NORMAL_TOKENS.
SIZES = [ ( 1056, 576 ), ( 2017, 1511 ), ( 640, 480 ), ( 480, 640 ), ( 97, 61 ), ( 30, 30 ), ( 1, 1 ), ( 3000, 40 ), ( 40, 3000 ),
    ( 1400, 7 ), ( 1920, 1080 ), ( 400, 432 ), ( 1520, 816 ), ( 4032, 3024 ) ]


def main():
    # The preprocessor_config.json of Qwen4-35B-A3B, with the normal picture size (Qwen4-MoE.md 2.1) in place of its own.
    processor = Qwen2VLImageProcessor( patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[ 0.5 ] * 3, image_std=[ 0.5 ] * 3,
        size={ 'shortest_edge': 65536, 'longest_edge': NORMAL_TOKENS * SQUARE * SQUARE } )
    print( f'// transformers {transformers.__version__}, torch {torch.__version__}, torchvision {torchvision.__version__}' )

    for width, height in SIZES:
        picture = torch.from_numpy( drawn( width, height ) ).permute( 2, 0, 1 )
        out = processor( images=[ picture ], return_tensors='pt' )
        rows, columns = ( int( side ) // 2 for side in out[ 'image_grid_thw' ][ 0 ][ 1: ] )

        # [ squares, 2 x 2 patches, channel, frame, 16 x 16 ], the frames alike, to each square's own rows of pixels.
        values = ( ( out[ 'pixel_values' ] * 0.5 + 0.5 ) * 255 ).round().to( torch.uint8 )
        squares = values.view( rows * columns, 2, 2, 3, 2, 16, 16 )[ :, :, :, :, 0 ].permute( 0, 1, 4, 2, 5, 3 )
        print( f'{{ {width}, {height}, {columns}, {rows}, 0x{fnv( squares.contiguous().numpy().tobytes() ):016X} }},', flush=True )


if __name__ == '__main__':
    main()
