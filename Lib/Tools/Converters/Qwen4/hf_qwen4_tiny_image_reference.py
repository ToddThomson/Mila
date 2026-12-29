"""The tiny Qwen 4 decoder on a prompt with two images, for Mila's to be held to (Qwen4-MoE.md section 2.1).

The decoder is hf_qwen4_tiny_reference.py's, from the checkpoint that script saved; the vision tower is two layers drawn at
random at the published attention width. The capture holds the token ids, the images' pixels, HuggingFace's own positions
for the prompt, and the logits at every position of three FP32 runs and one in BF16:

  positions.logits  the ids alone, an image's tokens embedded as their placeholder: the three-part positions and nothing else,
                    which an FP32 decoder can be held to without a tower
  images.logits     the images' tokens in their places, from the tower in FP32
  images.bf16       the same, all of it in BF16: how far BF16 alone moves the logits
  text.logits       the ids at the positions text has, so that a test can tell that the positions matter

The second image ends two tokens before the first decode step of a 22-token prompt, inside a block of the key selection, so
that the block completes in decode and turns by the position of a token of the image.

Read by the Qwen4 image tests in Lib/Tests.

Usage:
    python Qwen4/hf_qwen4_tiny_image_reference.py --tiny-dir ../../../Data/Models/Qwen4/qwen4_tiny_moe
"""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from convert_image import convert_image
from hf_qwen4_tiny_reference import randomize, sequence_ids
from hf_qwen4_vision_tower_reference import patches_of, synthetic_image

TOTAL = 32
IMAGE_TOKEN = 7

# First row in the prompt, then columns by rows of soft tokens: a wide one in the first chunk, a tall one in the second.
IMAGES = ( ( 3, 3, 2 ), ( 14, 2, 4 ) )

VISION = { 'depth': 2, 'hidden_size': 288, 'num_heads': 4, 'intermediate_size': 512, 'num_position_embeddings': 64,
           'patch_size': 16, 'temporal_patch_size': 2, 'spatial_merge_size': 2, 'in_channels': 3, 'hidden_act': 'gelu_pytorch_tanh',
           'out_hidden_size': 256 }


def main():
    parser = argparse.ArgumentParser( description=__doc__.splitlines()[ 0 ] )
    parser.add_argument( '--tiny-dir', type=Path, required=True, help='What hf_qwen4_tiny_reference.py --variant moe wrote' )
    parser.add_argument( '--seed', type=int, default=20261245, help='At the default no row chooses its keys by less than 0.12, so '
                         'BF16 chooses the same ones; most seeds leave a near tie, which it may break either way' )
    args = parser.parse_args()

    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration

    decoder = Qwen4ExpForCausalLM.from_pretrained( args.tiny_dir / 'hf_checkpoint', dtype=torch.float32, use_kernels=False,
                                                    attn_implementation='eager' )
    config = Qwen4ExpConfig( text_config=decoder.config.to_dict(), vision_config=VISION, image_token_id=IMAGE_TOKEN )
    model = Qwen4ExpForConditionalGeneration._from_config( config, attn_implementation='eager' ).eval()

    # Mila keeps a tower's weights in BF16, so they are drawn there.
    randomize( model.model.visual, args.seed )
    model.model.visual.to( torch.bfloat16 ).to( torch.float32 )
    model.model.language_model.load_state_dict( decoder.model.state_dict(), strict=True )
    model.lm_head.load_state_dict( decoder.lm_head.state_dict(), strict=True )

    ids = [ 11 if token == IMAGE_TOKEN else token for token in sequence_ids( TOTAL, config.text_config.vocab_size ) ]
    tensors, patches, grids = {}, [], []

    for index, ( first, columns, rows ) in enumerate( IMAGES ):
        ids[ first:first + columns * rows ] = [ IMAGE_TOKEN ] * ( columns * rows )
        image = synthetic_image( columns, rows, 32, index )
        tensors[ f'image{index}.pixels' ] = image.contiguous()
        cut, grid = patches_of( image, 16, 2, 2 )
        patches.append( cut )
        grids.append( grid )

    tokens = torch.tensor( [ ids ], dtype=torch.long )
    pixels, grid = torch.cat( patches ), torch.cat( grids )
    kinds = ( tokens == IMAGE_TOKEN ).int()
    positions, shift = model.model.get_rope_index( tokens, image_grid_thw=grid, mm_token_type_ids=kinds )

    with torch.no_grad():
        text = model.model.language_model
        logits = lambda **inputs: model.lm_head( text( use_cache=False, **inputs ).last_hidden_state )[ 0 ].float().contiguous()
        tensors[ 'text.logits' ] = logits( input_ids=tokens )
        tensors[ 'positions.logits' ] = logits( input_ids=tokens, position_ids=positions )

        for name, dtype in ( ( 'images.logits', torch.float32 ), ( 'images.bf16', torch.bfloat16 ) ):
            model.to( dtype )
            tensors[ name ] = model( input_ids=tokens, pixel_values=pixels.to( dtype ), image_grid_thw=grid,
                                     mm_token_type_ids=kinds, use_cache=False ).logits[ 0 ].float().contiguous()

    tensors[ 'tokens' ] = tokens[ 0 ].to( torch.int32 ).contiguous()
    tensors[ 'positions' ] = positions[ :, 0 ].T.to( torch.int32 ).contiguous()
    tensors[ 'shift' ] = shift.view( 1 ).to( torch.int32 )
    save_file( tensors, args.tiny_dir / 'qwen4_tiny_moe_image_reference.safetensors' )

    model.to( torch.bfloat16 )
    tower = { f'model.visual.{name}': tensor.contiguous() for name, tensor in model.model.visual.state_dict().items() }

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path( directory )
        ( checkpoint / 'config.json' ).write_text( json.dumps( config.to_dict(), default=str ), encoding='utf-8' )
        save_file( tower, checkpoint / 'tower.safetensors' )
        convert_image( checkpoint.as_posix(), str( args.tiny_dir / 'qwen4_tiny_moe_image_bf16.bin' ), str( checkpoint / 'tower.safetensors' ) )

    exact = tensors[ 'images.logits' ]

    for name in ( 'text.logits', 'positions.logits', 'images.bf16' ):
        print( f'{name:18s} largest |difference| from images.logits {( tensors[ name ] - exact ).abs().max():.4f}' )

    print( f"positions against text, largest |difference| {( tensors[ 'positions.logits' ] - tensors[ 'text.logits' ] ).abs().max():.4f}" )
    print( f"positions {tensors[ 'positions' ].T.tolist()}, shift {int( shift )}" )


if __name__ == '__main__':
    main()
