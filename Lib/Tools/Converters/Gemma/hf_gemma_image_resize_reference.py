# What HuggingFace's Gemma 4 image processor makes of drawn pictures: each one's grid and a hash of its patches, for
# Lib/Tests/Dnn/Models/Gemma/Gemma.ImagePreparation.cpp, which draws the same pictures and holds Mila's resize to them.
#
# Needs torchvision and Pillow beside the converters' environment.
#
#   python Gemma/hf_gemma_image_resize_reference.py

import numpy as np
import torch
import torchvision
import transformers
from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor

SIZES = [ ( 1056, 576 ), ( 2017, 1511 ), ( 640, 480 ), ( 480, 640 ), ( 97, 61 ), ( 30, 30 ), ( 1, 1 ), ( 3000, 40 ), ( 40, 3000 ),
    ( 20000, 7 ), ( 1920, 1080 ), ( 4032, 3024 ) ]


def drawn( width, height ):
    """Slopes, a fine checker and hard edges: values a cubic overshoots on, so that the clamp is in the comparison."""
    y, x = np.mgrid[ : height, : width ].astype( np.uint32 )
    planes = [ ( x * 3 + y * 5 + channel * 40 + ( x * y >> 4 ) + ( ( x // 5 + y // 7 ) % 2 ) * 160 ) & 255 for channel in range( 3 ) ]

    return np.stack( planes, axis=-1 ).astype( np.uint8 )


def fnv( data ):
    value = np.uint64( 14695981039346656037 )
    prime = 1099511628211
    value = int( value )

    for byte in data:
        value = ( ( value ^ byte ) * prime ) & 0xFFFFFFFFFFFFFFFF

    return value


def main():
    processor = Gemma4UnifiedImageProcessor()
    print( f'// transformers {transformers.__version__}, torch {torch.__version__}, torchvision {torchvision.__version__}' )

    for width, height in SIZES:
        picture = torch.from_numpy( drawn( width, height ) ).permute( 2, 0, 1 )
        out = processor( images=[ picture ], return_tensors='pt' )
        count = int( out[ 'num_soft_tokens_per_image' ][ 0 ] )
        positions = out[ 'image_position_ids' ][ 0 ][ : count ]
        columns, rows = int( positions[ :, 0 ].max() ) + 1, int( positions[ :, 1 ].max() ) + 1
        patches = ( out[ 'pixel_values' ][ 0 ][ : count ] * 255 ).round().to( torch.uint8 ).numpy().tobytes()
        print( f'{{ {width}, {height}, {columns}, {rows}, 0x{fnv( patches ):016X}ull }},', flush=True )


if __name__ == '__main__':
    main()
