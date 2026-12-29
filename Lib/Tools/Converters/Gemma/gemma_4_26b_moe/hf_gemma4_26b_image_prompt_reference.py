# HuggingFace reference for Gemma 4 26B-A4B reading a picture, on Mila's Q4_0 package decoded (Gemma4Modality.md section 6).
#
# The decoder's weights are the package's own, every Q4_0 and six-bit tensor decoded to FP32, run one layer at a time by
# hf_gemma_layer_stream.py's driver; the picture goes through HuggingFace's own vision tower and projection, and the masks
# are its own with the picture's tokens attending each other in both directions. Records a picture and a question,
# HuggingFace's FP32 greedy reply, and the logits at the prompt's last position and at every replied one: in FP32, in
# BF16, and in FP32 with causal masks throughout, which is the mistake the comparison must see. Before the final softcap.
#
# The picture is one in this repository, cropped to whole squares of 48 pixels so that no resize is part of the comparison.
# A greedy step reads the whole package again, so the reply takes a few seconds a token.
#
#   python Gemma/gemma_4_26b_moe/hf_gemma4_26b_image_prompt_reference.py \
#       --output <Data>/Models/Gemma/gemma4_26b_a4b_it_q4_0_image_prompt_reference.safetensors

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path( __file__ ).resolve().parent
sys.path[ : 0 ] = [ str( HERE ), str( HERE.parent / 'gemma_4_BF16' ), str( HERE.parent ), str( HERE.parent.parent ) ]

import torch
import transformers
from safetensors.torch import save_file

from common import ShardedCheckpoint
from convert_weights import _resolve_checkpoint
from hf_gemma4_12b_image_prompt_reference import BEGIN_IMAGE, END_IMAGE, IMAGE, PATCH, PICTURE, QUESTION, final_hidden, read_png
from hf_gemma4_12b_q4_0_reference import DecodedPackage, project, release
from hf_gemma_layer_stream import StreamedReference, _text_config

MODEL = 'google/gemma-4-26B-A4B-it-qat-q4_0-unquantized'
PACKAGE = HERE.parents[ 4 ] / 'Data' / 'Hub' / 'gemma-4-26b-a4b-it-q4_0' / 'gemma4_26b_a4b_it_q4_0.safetensors'
GREEDY_TOKENS = 40
TOWER_PATCH = 16
POOL = PATCH // TOWER_PATCH


class DecodedMoePackage( DecodedPackage ):
    """The package's routed layers beside its dense ones: the router, the expert bank and their norms."""

    def bank( self, name ):
        """An expert bank, decoded as one matrix of every expert's rows."""
        codes, scales = self._raw( name ), self._raw( f'{name}_scale' )

        return self.int4( codes.flatten( 0, 1 ), scales.flatten( 0, 1 ) ).view( codes.shape[ 0 ], codes.shape[ 1 ], -1 )

    def state_dict_for( self, prefix ):
        mila = f"tf_layer_{int( prefix.split( '.' )[ 2 ] )}.ffn"
        state = super().state_dict_for( prefix )

        for hf, name in ( ( 'post_feedforward_layernorm_1.weight', 'dense_post_norm.weight' ),
                          ( 'pre_feedforward_layernorm_2.weight', 'experts_pre_norm.weight' ),
                          ( 'post_feedforward_layernorm_2.weight', 'experts_post_norm.weight' ),
                          ( 'router.proj.weight', 'router.proj.weight' ),
                          ( 'router.scale', 'router.scale' ),
                          ( 'router.per_expert_scale', 'router.per_expert_scale' ) ):
            state[ hf ] = self._raw( f'{mila}.{name}' ).float()

        state[ 'experts.gate_up_proj' ] = self.bank( f'{mila}.experts.gate_up_proj' )
        state[ 'experts.down_proj' ] = self.bank( f'{mila}.experts.down_proj' )

        return state


@torch.no_grad()
def soft_tokens( root, pixels, dtype, device ):
    """The tower's and the projection's output for a picture [height, width, 3] of 8-bit values."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    config = Gemma4Config.from_pretrained( root )
    config.vision_config._attn_implementation = 'eager'
    checkpoint = ShardedCheckpoint( root )
    tower = Gemma4VisionModel( config.vision_config ).eval()
    tower.load_state_dict( checkpoint.state_dict_for( 'model.vision_tower.' ), strict=True )
    projection = Gemma4MultimodalEmbedder( config.vision_config, config.text_config ).eval()
    projection.load_state_dict( checkpoint.state_dict_for( 'model.embed_vision.' ), strict=True )
    tower.to( device, dtype )
    projection.to( device, dtype )

    down, across = pixels.shape[ 0 ] // TOWER_PATCH, pixels.shape[ 1 ] // TOWER_PATCH
    patches = ( pixels.float() / 255 ).view( down, TOWER_PATCH, across, TOWER_PATCH, 3 ).permute( 0, 2, 1, 3, 4 ).reshape( down * across, -1 )
    positions = torch.tensor( [ [ c, r ] for r in range( down ) for c in range( across ) ] )
    hidden = tower( patches[ None ].to( device ), positions[ None ].to( device ) ).last_hidden_state

    return projection( hidden.view( 1, -1, hidden.shape[ -1 ] ) )[ 0 ].to( dtype )


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( '--output', type=Path, required=True )
    parser.add_argument( '--device', default='cuda' )
    arguments = parser.parse_args()
    started = time.time()

    root = Path( _resolve_checkpoint( MODEL ) )
    config = _text_config( json.loads( ( root / 'config.json' ).read_text( encoding='utf-8' ) ) )
    tokenizer = transformers.AutoTokenizer.from_pretrained( root )

    pixels = read_png( PICTURE )
    rows, columns = pixels.shape[ 0 ] // PATCH, pixels.shape[ 1 ] // PATCH
    top = ( pixels.shape[ 0 ] - rows * PATCH ) // 2
    pixels = torch.from_numpy( pixels[ top : top + rows * PATCH, : columns * PATCH ].copy() )
    squares = pixels.view( rows, PATCH, columns, PATCH, 3 ).permute( 0, 2, 1, 3, 4 ).reshape( rows * columns, -1 ).contiguous()

    rendered = tokenizer.apply_chat_template( [ { 'role': 'user', 'content': [ { 'type': 'image' }, { 'type': 'text', 'text': QUESTION } ] } ],
        add_generation_prompt=True, return_dict=True )[ 'input_ids' ]
    at = rendered.index( IMAGE )
    chat = rendered[ : at ] + [ BEGIN_IMAGE ] + [ IMAGE ] * ( rows * columns ) + [ END_IMAGE ] + rendered[ at + 1 : ]
    print( f'picture {columns} x {rows}; chat {len( chat )} tokens  {time.time() - started:.0f} s', flush=True )

    weights = DecodedMoePackage( PACKAGE, config, arguments.device )
    tensors = { 'pixels': squares, 'grid': torch.tensor( [ columns, rows ], dtype=torch.int32 ), 'chat.prompt': torch.tensor( chat, dtype=torch.int32 ) }
    reply = []

    for name, dtype in ( ( 'fp32', torch.float32 ), ( 'bf16', torch.bfloat16 ) ):
        soft = soft_tokens( root, pixels, dtype, arguments.device )
        release( arguments.device )
        driver = StreamedReference( config, weights, 'model.', arguments.device, dtype )

        def logits_of( ids, first, bidirectional=True ):
            normed = final_hidden( driver, ids, soft, bidirectional )[ first : ]
            table = weights.tensor( 'model.embed_tokens.weight' ).to( dtype )
            logits = project( normed, table ).float().cpu()
            del normed, table
            release( arguments.device )

            return logits

        # Greedy by re-running the whole prefix per token; the softcap does not move an argmax.
        while name == 'fp32' and len( reply ) < GREEDY_TOKENS and not ( reply and reply[ -1 ] in ( 1, 106 ) ):
            reply.append( int( logits_of( chat + reply, -1 )[ 0 ].argmax() ) )

            if len( reply ) in ( 1, 2, 8, 20 ):
                print( f'{len( reply )} replied  {time.time() - started:.0f} s', flush=True )

        tensors[ f'chat.{name}.logits' ] = logits_of( chat + reply[ : -1 ], len( chat ) - 1 )

        if name == 'fp32':
            tensors[ 'chat.causal.logits' ] = logits_of( chat + reply[ : -1 ], len( chat ) - 1, bidirectional=False )

        print( f'{name} done  {time.time() - started:.0f} s', flush=True )

    tensors[ 'reply' ] = torch.tensor( reply, dtype=torch.int32 )
    want = tensors[ 'chat.fp32.logits' ]

    for name in ( 'bf16', 'causal' ):
        got = tensors[ f'chat.{name}.logits' ]
        relative = ( got - want ).norm( dim=1 ) / want.norm( dim=1 )
        print( f'chat: {name} from FP32, relative L2 mean {relative.mean():.3e} worst {relative.max():.3e}, '
               f'argmax differs at {int( ( got.argmax( 1 ) != want.argmax( 1 ) ).sum() )} of {len( want )}' )

    save_file( { key: value.contiguous() for key, value in tensors.items() }, str( arguments.output ), metadata={
        'model': MODEL, 'weights': PACKAGE.name, 'picture': PICTURE.name, 'question': QUESTION,
        'transformers': transformers.__version__, 'torch': torch.__version__ } )
    print( f'wrote {arguments.output}  {time.time() - started:.0f} s' )
    print( f'reply: {tokenizer.decode( reply )!r}' )


if __name__ == '__main__':
    main()
