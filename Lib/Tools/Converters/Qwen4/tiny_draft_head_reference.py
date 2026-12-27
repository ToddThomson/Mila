"""A tiny Qwen 4 draft head with random weights, and the tokens it drafts (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7).

transformers ignores a checkpoint's `mtp.*`, so there is no published forward to capture. The parts are its own -- the
decoder layer with its indexer, the read-only mixer, the norms -- and only their wiring is written here, the wiring the
real head's drafts were measured with (Tools/Drafting/qwen4_draft_acceptance.py).

Reads the tiny target hf_qwen4_tiny_reference.py --variant moe wrote and adds beside it:

    qwen4_tiny_moe_drafter_{fp32,bf16}.bin          the head, through convert_drafter.py
    qwen4_tiny_moe_drafter_reference.safetensors    row p - 1 for each position p of the token drafted from, 1 on:
        draft.tokens       [28, 3]  the drafts, each the likeliest token given the ones before it
        draft.probability  [28, 3]  the head's probability for each
        draft.margin       [28, 3]  how far each one's logit is above the next best
    qwen4_tiny_moe_drafter_fitted_{fp32,bf16}.bin   a second head, fitted to the target's own greedy reply to the first
                                                    24 tokens: sure of its drafts and right, but for every fourth
                                                    position, where it is sure and wrong. A random head is never sure,
                                                    so a loop that stops drafting when it is unsure needs this one.

    python tiny_draft_head_reference.py --directory ../../../../Data/Models/Qwen4/qwen4_tiny_moe
"""

import argparse
import sys
from pathlib import Path

sys.path.insert( 0, str( Path( __file__ ).resolve().parent ) )

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM, Qwen4ExpTextDecoderLayer, Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNorm )

from convert_drafter import convert_drafter
from hf_qwen4_tiny_reference import randomize

DRAFTS = 3
POSITIONS = 28
FULL_ATTENTION_LAYER = 3
PROMPT = 24
FITTED_LENGTH = 64
FITTED_STEPS = 400


class DraftHead( torch.nn.Module ):
    """Named as the checkpoint names it, under `mtp.`."""

    def __init__( self, config ):
        super().__init__()
        self.hidden, self.streams = config.hidden_size, config.hc_count
        self.fc_hidden = torch.nn.Linear( self.hidden, self.hidden, bias=False )
        self.fc_embedding = torch.nn.Linear( self.hidden, self.hidden, bias=False )
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm( self.hidden, eps=config.rms_norm_eps )
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm( self.hidden * self.streams, group_size=self.hidden, eps=config.rms_norm_eps )
        self.layers = torch.nn.ModuleList( [ Qwen4ExpTextDecoderLayer( config, FULL_ATTENTION_LAYER ) ] )
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual( config, use_combine=False )

    def combine( self, state, embedded ):
        streams = self.pre_fc_norm_hidden( state ).unflatten( -1, ( self.streams, self.hidden ) )
        token = self.fc_embedding( self.pre_fc_norm_embedding( embedded ) )

        return ( self.fc_hidden( streams ) + token.unsqueeze( -2 ) ).flatten( -2 )


def run( head, text, rows ):
    """The head's layer over rows from position 0: its output streams."""
    length = rows.shape[ 1 ]
    positions = torch.arange( length ).view( 1, 1, -1 ).expand( 3, 1, -1 )
    mask = torch.full( ( length, length ), torch.finfo( torch.float32 ).min ).triu( 1 )[ None, None ]

    return head.layers[ 0 ]( rows, position_embeddings=text.rotary_emb( rows, positions ), attention_mask=mask )


def target_state( model, tokens ):
    """The target's streams before its last mixer, and its logits."""
    state = {}
    handle = model.model.hyper_connection_mixer.register_forward_pre_hook( lambda module, inputs: state.update( target=inputs[ 0 ] ) )
    logits = model( input_ids=tokens[ None ], use_cache=False ).logits[ 0 ]
    handle.remove()

    return state[ 'target' ], logits


def write( head, directory, name ):
    checkpoint = directory / f'mtp_{name}fp32.safetensors'
    save_file( { f'mtp.{key}': tensor.detach().contiguous().clone() for key, tensor in head.state_dict().items() }, checkpoint )

    for suffix, dtype in ( ( 'fp32', 'float32' ), ( 'bf16', 'bfloat16' ) ):
        convert_drafter( str( checkpoint ), str( directory / f'qwen4_tiny_moe_drafter_{name}{suffix}.bin' ), dtype,
            str( directory / 'hf_checkpoint' / 'model.safetensors' ) )


def fit( head, model, prompt ):
    """Fits the head's first draft at every position of the target's greedy reply, wrong on purpose at every fourth."""
    reply = model.generate( prompt[ None ], attention_mask=torch.ones_like( prompt[ None ] ), do_sample=False,
        max_new_tokens=FITTED_LENGTH - len( prompt ), eos_token_id=None, pad_token_id=0 )[ 0 ]
    state, _ = target_state( model, reply )
    embedded = model.model.embed_tokens( reply[ None, 1 : -1 ] )
    wanted = reply[ 2 : ].clone()
    wrong = torch.arange( 2, len( reply ) ) % 4 == 3
    wanted[ wrong ] = ( wanted[ wrong ] + 1 ) % model.config.vocab_size
    replied = slice( len( prompt ) - 1, None )

    head.requires_grad_( True )
    optimizer = torch.optim.Adam( head.parameters(), lr=3e-3 )

    with torch.enable_grad():
        for _ in range( FITTED_STEPS ):
            output = run( head, model.model, head.combine( state[ :, : -2 ], embedded ) )
            guess = model.lm_head( head.hyper_connection_mixer( output ) )[ 0 ]
            loss = torch.nn.functional.cross_entropy( guess[ replied ], wanted[ replied ] )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    probability, token = guess[ replied ].softmax( -1 ).max( -1 )
    right = token == reply[ 2 : ][ replied ]
    sure = probability >= 0.8

    print( f'fitted: loss {loss.item():.4f}; of {len( right )} first drafts {( sure & right ).sum()} sure and right, '
           f'{( sure & ~right ).sum()} sure and wrong, {( ~sure ).sum()} unsure; {len( reply.unique() )} different tokens in the reply' )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser( description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter )
    parser.add_argument( '--directory', type=Path, required=True )
    parser.add_argument( '--seed', type=int, default=20261223 )
    arguments = parser.parse_args()
    directory = arguments.directory.resolve()

    # Tensors this small lose more to handing work between threads than the threads give.
    torch.set_num_threads( 1 )

    model = Qwen4ExpForCausalLM.from_pretrained( directory / 'hf_checkpoint', dtype=torch.float32, attn_implementation='eager' ).eval()
    text = model.model
    capture = load_file( directory / 'qwen4_tiny_moe_reference.safetensors' )
    tokens = capture[ 'tokens' ].long()

    torch.manual_seed( arguments.seed )
    head = DraftHead( model.config )
    head.eval()
    randomize( head, arguments.seed + 1 )

    target, logits = target_state( model, tokens )

    if ( logits - capture[ 'full.logits' ] ).abs().max() > 1e-4:
        raise RuntimeError( 'the checkpoint does not give the captured logits' )

    drafted, probability, margin = ( torch.zeros( POSITIONS, DRAFTS, dtype=t ) for t in ( torch.int32, torch.float32, torch.float32 ) )

    for index in range( POSITIONS ):
        position = index + 1
        rows = head.combine( target[ :, : position ], text.embed_tokens( tokens[ None, 1 : position + 1 ] ) )

        for step in range( DRAFTS ):
            output = run( head, text, rows )[ :, -1 : ]
            guess = model.lm_head( head.hyper_connection_mixer( output ) )[ 0, -1 ]
            best = guess.topk( 2 ).values
            token = guess.argmax()

            drafted[ index, step ] = token
            probability[ index, step ] = guess.softmax( -1 )[ token ]
            margin[ index, step ] = best[ 0 ] - best[ 1 ]
            rows = torch.cat( ( rows, head.combine( output, text.embed_tokens( token.view( 1, 1 ) ) ) ), 1 )

    write( head, directory, '' )
    save_file( { 'draft.tokens': drafted, 'draft.probability': probability, 'draft.margin': margin },
               directory / 'qwen4_tiny_moe_drafter_reference.safetensors' )

    print( f'{len( drafted.unique() )} different tokens in {drafted.numel()} drafts; probabilities {probability.min():.4f} to '
           f'{probability.max():.4f}; smallest margin {margin.min():.2e}' )

    fit( head, model, tokens[ : PROMPT ] )
    write( head, directory, 'fitted_' )


if __name__ == '__main__':
    main()
