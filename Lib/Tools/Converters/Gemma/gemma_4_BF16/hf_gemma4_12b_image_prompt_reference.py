# HuggingFace reference for Gemma 4 12B reading a picture, on Mila's Q4_0 package decoded (Gemma4Modality.md section 6).
#
# The weights and the layer loop are hf_gemma4_12b_q4_0_reference.py's; the picture goes through HuggingFace's own image
# embedder, and the masks are its own with the picture's tokens attending each other in both directions. Two prompts:
#   - `chat`: a picture and a question, HuggingFace's FP32 greedy reply, and the logits at the prompt's last position
#     and every replied one;
#   - `across`: the same after about 900 tokens of a book, so a prefill chunk of 1024 would cut the picture, with the
#     logits along the same reply, teacher-forced.
# Each is run in FP32, in BF16, and in FP32 with causal masks throughout, which is the mistake the comparison must see.
# Logits are before the final softcap.
#
# The picture is one in this repository, cropped to whole patches so that no resize is part of the comparison. With
# --whole it is the picture as its file holds it, resized by HuggingFace's own image processor (torchvision), and only
# the `chat` prompt's reply is recorded: what an application that opens the file must answer.
#
#   python Gemma/gemma_4_BF16/hf_gemma4_12b_image_prompt_reference.py \
#       --output <Data>/Models/Gemma/gemma4_12b_it_q4_0_image_prompt_reference.safetensors
#   python Gemma/gemma_4_BF16/hf_gemma4_12b_image_prompt_reference.py --whole \
#       --output <Data>/Models/Gemma/gemma4_12b_it_q4_0_whole_picture_reference.safetensors

import argparse
import json
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert( 0, str( Path( __file__ ).resolve().parent ) )
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent.parent ) )

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from hf_gemma4_12b_q4_0_reference import BOOK, MODEL, PACKAGE, DecodedPackage, project, release
from hf_gemma_layer_stream import StreamedReference, _text_config
from hf_long_context_loss import join_wraps
from common import ShardedCheckpoint

PICTURE = Path( __file__ ).resolve().parents[ 5 ] / 'Apps' / 'Assistant' / 'Ui' / 'mock' / 'harbour-at-dusk.png'
QUESTION = 'What is in this picture? Answer in one sentence.'
PATCH = 48
BEGIN_IMAGE, IMAGE, END_IMAGE = 255999, 258880, 258882
GREEDY_TOKENS = 40
BOOK_TOKENS = 900


def read_png( path ):
    """An 8-bit RGB PNG as [height, width, 3], with no image library."""
    data = path.read_bytes()
    width, height, depth, colour, _, _, interlace = struct.unpack( '>IIBBBBB', data[ 16 : 29 ] )

    if ( depth, colour, interlace ) != ( 8, 2, 0 ):
        raise ValueError( f'{path}: not a plain 8-bit RGB PNG' )

    compressed, at = b'', 8

    while at < len( data ):
        size, kind = struct.unpack( '>I4s', data[ at : at + 8 ] )
        compressed += data[ at + 8 : at + 8 + size ] if kind == b'IDAT' else b''
        at += size + 12

    raw = np.frombuffer( zlib.decompress( compressed ), dtype=np.uint8 ).reshape( height, 1 + width * 3 )
    rows = np.zeros( ( height + 1, 3 + width * 3 ), dtype=np.int64 )

    for y in range( height ):
        kind, line = raw[ y, 0 ], raw[ y, 1 : ].astype( np.int64 )
        above, out = rows[ y ], rows[ y + 1 ]

        if kind == 0:
            out[ 3 : ] = line
        elif kind == 2:
            out[ 3 : ] = ( line + above[ 3 : ] ) % 256
        else:
            for x in range( 3, 3 + width * 3 ):
                a, b, c = int( out[ x - 3 ] ), int( above[ x ] ), int( above[ x - 3 ] )

                if kind == 1:
                    predicted = a
                elif kind == 3:
                    predicted = ( a + b ) // 2
                else:
                    p = a + b - c
                    distance = ( abs( p - a ), abs( p - b ), abs( p - c ) )
                    predicted = ( a, b, c )[ distance.index( min( distance ) ) ]

                out[ x ] = ( int( line[ x - 3 ] ) + predicted ) % 256

    return rows[ 1 :, 3 : ].reshape( height, width, 3 ).astype( np.uint8 )


def processed( pixels ):
    """The whole picture's patches and grid, as the checkpoint's processor resizes it."""
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import Gemma4UnifiedImageProcessor

    out = Gemma4UnifiedImageProcessor()( images=[ torch.from_numpy( pixels.copy() ).permute( 2, 0, 1 ) ], return_tensors='pt' )
    count = int( out[ 'num_soft_tokens_per_image' ][ 0 ] )
    positions = out[ 'image_position_ids' ][ 0 ][ : count ]
    patches = ( out[ 'pixel_values' ][ 0 ][ : count ] * 255 ).round().to( torch.uint8 )

    return patches, int( positions[ :, 1 ].max() ) + 1, int( positions[ :, 0 ].max() ) + 1


class HeldPackage( DecodedPackage ):
    """The package with its packed tensors kept on the card, so that a pass decodes them and reads no file."""

    def __init__( self, *arguments ):
        super().__init__( *arguments )
        self.held = {}

    def _raw( self, name ):
        if name not in self.held:
            self.held[ name ] = super()._raw( name )

        return self.held[ name ]

    def table_rows( self, row_ids ):
        rows = torch.tensor( list( row_ids ), device=self.device )

        return self.int6( self._raw( 'temb.wte' )[ rows ], self._raw( 'temb.wte_scale' )[ rows ] )


def soft_tokens( root, patches, positions, dtype, device ):
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedVisionEmbedder

    config = Gemma4UnifiedConfig.from_pretrained( root )
    checkpoint = ShardedCheckpoint( root )
    state = { name.removeprefix( 'model.vision_embedder.' ): tensor
              for name, tensor in checkpoint.state_dict_for( 'model.vision_embedder.' ).items() }
    state[ 'multimodal_embedder.embedding_projection.weight' ] = checkpoint.tensor( 'model.embed_vision.embedding_projection.weight' )

    embedder = Gemma4UnifiedVisionEmbedder( config.vision_config, config.text_config ).eval()
    embedder.load_state_dict( state, strict=True )

    with torch.no_grad():
        return embedder.to( device, dtype )( patches[ None ].to( device ), positions[ None ].to( device ) )[ 0 ].to( dtype )


@torch.no_grad()
def final_hidden( driver, token_ids, soft, bidirectional=True ):
    """The final norm's output at every position, the picture's rows in place of its tokens' embeddings."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    ids = torch.tensor( token_ids, device=driver.device )
    picture = ids == IMAGE
    embedded = driver.weights.rows( 'model.embed_tokens.weight', token_ids ).to( driver.dtype )
    hidden = embedded * torch.tensor( driver.config.hidden_size ** 0.5 ).to( driver.device, driver.dtype )
    hidden[ picture ] = soft
    hidden = hidden[ None ]
    position_ids = torch.arange( len( ids ), device=driver.device )[ None ]

    mask_arguments = { 'config': driver.config, 'inputs_embeds': hidden, 'attention_mask': None, 'past_key_values': None,
        'position_ids': position_ids }

    if bidirectional:
        # One picture, so one block: 0 on its tokens and -1 on the text, as get_block_sequence_ids_for_mask gives.
        mask_arguments[ 'block_sequence_ids' ] = torch.where( picture, 0, -1 )[ None ]

    masks = { 'full_attention': create_causal_mask( **mask_arguments ),
              'sliding_attention': create_sliding_window_causal_mask( **mask_arguments ) }
    embeddings = { kind: driver.rotary( hidden, position_ids, kind ) for kind in set( driver.config.layer_types ) }

    for i in range( driver.config.num_hidden_layers ):
        kind = driver.config.layer_types[ i ]
        layer = driver._build_layer( i )
        hidden = layer( hidden, None, shared_kv_states={}, position_embeddings=embeddings[ kind ],
            attention_mask=masks[ kind ], position_ids=position_ids, past_key_values=None )
        del layer

    with torch.device( 'meta' ):
        norm = Gemma4RMSNorm( driver.config.hidden_size, eps=driver.config.rms_norm_eps )

    norm.load_state_dict( { 'weight': driver.weights.tensor( 'model.norm.weight' ).to( driver.device, driver.dtype ) }, assign=True )

    return norm( hidden )[ 0 ]


def main():
    parser = argparse.ArgumentParser( description=__doc__ )
    parser.add_argument( '--output', type=Path, required=True )
    parser.add_argument( '--device', default='cuda' )
    parser.add_argument( '--whole', action='store_true' )
    arguments = parser.parse_args()
    started = time.time()

    root = Path( snapshot_download( MODEL, allow_patterns=[ '*.json', '*.jinja', '*.safetensors' ], local_files_only=True ) )
    config = _text_config( json.loads( ( root / 'config.json' ).read_text( encoding='utf-8' ) ) )
    tokenizer = transformers.AutoTokenizer.from_pretrained( root )

    pixels = read_png( PICTURE )

    if arguments.whole:
        patches, rows, columns = processed( pixels )
    else:
        rows, columns = pixels.shape[ 0 ] // PATCH, pixels.shape[ 1 ] // PATCH
        top = ( pixels.shape[ 0 ] - rows * PATCH ) // 2
        pixels = torch.from_numpy( pixels[ top : top + rows * PATCH, : columns * PATCH ].copy() )
        patches = pixels.view( rows, PATCH, columns, PATCH, 3 ).permute( 0, 2, 1, 3, 4 ).reshape( rows * columns, -1 ).contiguous()

    positions = torch.tensor( [ [ c, r ] for r in range( rows ) for c in range( columns ) ] )

    rendered = tokenizer.apply_chat_template( [ { 'role': 'user', 'content': [ { 'type': 'image' }, { 'type': 'text', 'text': QUESTION } ] } ],
        add_generation_prompt=True, return_dict=True )[ 'input_ids' ]
    at = rendered.index( IMAGE )
    run = [ BEGIN_IMAGE ] + [ IMAGE ] * ( rows * columns ) + [ END_IMAGE ]
    chat = rendered[ : at ] + run + rendered[ at + 1 : ]

    with open( BOOK, 'rb' ) as f:
        text = join_wraps( f.read( BOOK_TOKENS * 8 ).decode( 'utf-8', errors='ignore' ) )

    book = tokenizer( text, add_special_tokens=False )[ 'input_ids' ][ : BOOK_TOKENS ]
    across = rendered[ : at ] + book + run + rendered[ at + 1 : ]
    print( f'picture {columns} x {rows}; chat {len( chat )} tokens, across {len( across )}  {time.time() - started:.0f} s', flush=True )

    weights = HeldPackage( PACKAGE, config, arguments.device )
    tensors = { 'pixels': patches, 'grid': torch.tensor( [ columns, rows ], dtype=torch.int32 ),
        'chat.prompt': torch.tensor( chat, dtype=torch.int32 ), 'across.prompt': torch.tensor( across, dtype=torch.int32 ) }
    reply = []

    for name, dtype in ( ( 'fp32', torch.float32 ), ( 'bf16', torch.bfloat16 ) ):
        driver = StreamedReference( config, weights, 'model.', arguments.device, dtype )
        soft = soft_tokens( root, patches.float() / 255, positions, dtype, arguments.device )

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

            if len( reply ) in ( 1, 2, 8 ):
                print( f'{len( reply )} replied  {time.time() - started:.0f} s', flush=True )

        if arguments.whole:
            del tensors[ 'across.prompt' ]
            break

        for case, prompt in ( ( 'chat', chat ), ( 'across', across ) ):
            tensors[ f'{case}.{name}.logits' ] = logits_of( prompt + reply[ : -1 ], len( prompt ) - 1 )

            if name == 'fp32':
                tensors[ f'{case}.causal.logits' ] = logits_of( prompt + reply[ : -1 ], len( prompt ) - 1, bidirectional=False )

        print( f'{name} done  {time.time() - started:.0f} s', flush=True )

    tensors[ 'reply' ] = torch.tensor( reply, dtype=torch.int32 )

    for case in () if arguments.whole else ( 'chat', 'across' ):
        want = tensors[ f'{case}.fp32.logits' ]

        for name in ( 'bf16', 'causal' ):
            got = tensors[ f'{case}.{name}.logits' ]
            relative = ( got - want ).norm( dim=1 ) / want.norm( dim=1 )
            print( f'{case}: {name} from FP32, relative L2 mean {relative.mean():.3e} worst {relative.max():.3e}, '
                   f'argmax differs at {int( ( got.argmax( 1 ) != want.argmax( 1 ) ).sum() )} of {len( want )}' )

    save_file( { key: value.contiguous() for key, value in tensors.items() }, str( arguments.output ), metadata={
        'model': MODEL, 'weights': PACKAGE.name, 'picture': PICTURE.name, 'question': QUESTION,
        'transformers': transformers.__version__, 'torch': torch.__version__ } )
    print( f'wrote {arguments.output}  {time.time() - started:.0f} s' )
    print( f'reply: {tokenizer.decode( reply )!r}' )


if __name__ == '__main__':
    main()
