"""Convert the draft head a Qwen 4 checkpoint carries (`mtp.*`) to Mila format.

The head is one full-attention layer over the target's residual streams, with a projection of those streams and one of
the next token's embedding in front of it and a read-only mixer behind it (Specifications/Models/Qwen4-MoE.md 9,
decision 7). It shares the target's embedding and its lm_head, neither of which is written here. Its Mila file is
separate from the target's: a deployment that does not draft never reads it.

Mapping (HF -> Mila):

    mtp.fc_hidden.weight                     -> drafter.fc_hidden.weight
    mtp.fc_embedding.weight                  -> drafter.fc_embedding.weight
    mtp.pre_fc_norm_hidden.weight            -> drafter.norm_hidden.weight
    mtp.pre_fc_norm_embedding.weight         -> drafter.norm_embedding.weight
    mtp.layers.0.*                           -> drafter.layer.*, as a full-attention layer of the target (convert_weights.py)
    mtp.hyper_connection_mixer.*             -> drafter.final_mixer.*

Every size is read from the tensors, so the head converts without the target's config.json; loading it checks each
against the target.

Usage:
    python Qwen4/convert_drafter.py --model Qwen/Qwen4-35B-A3B --output <weights-dir>/Qwen4/qwen4_35b_a3b_drafter_bf16.bin
    python Qwen4/convert_drafter.py --model <checkpoint-dir | file.safetensors> --output <file>
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse
import json

from common import MilaStreamingWeightWriter, TensorMapping, shard_header
from convert_weights import (
    _attention, _feed_forward, _gated_residual, _qwen38, fp8_block_size, fp8_scale_name, output_shape, read_source, transform )

PREFIX = 'mtp.'
LAYER = f'{PREFIX}layers.0'
INDEX_NAME = 'model.safetensors.index.json'


class DraftHeadCheckpoint:
    """The `mtp.*` tensors of a checkpoint. Only the files that hold them are opened, or downloaded."""

    def __init__( self, model_name: str ):
        path = Path( model_name )
        self.config = {}

        if path.is_file():
            files = { name: path for name in shard_header( path ) }
        elif path.is_dir():
            files = self._listed( lambda name: path / name, ( path / INDEX_NAME ).exists() )
            config = path / 'config.json'
            self.config = json.loads( config.read_text( encoding='utf-8' ) ) if config.exists() else {}
        else:
            from huggingface_hub import hf_hub_download

            files = self._listed( lambda name: Path( hf_hub_download( model_name, name ) ), True )
            self.config = json.loads( Path( hf_hub_download( model_name, 'config.json' ) ).read_text( encoding='utf-8' ) )

        self.files = { name: file for name, file in files.items() if name.startswith( PREFIX ) }

        if not self.files:
            raise ValueError( f'{model_name} holds no {PREFIX}* tensors: this checkpoint has no draft head' )

        self.shapes = {}

        for file in sorted( set( self.files.values() ) ):
            self.shapes.update( { name: tuple( entry[ 'shape' ] ) for name, entry in shard_header( file ).items() } )

        self._handles = {}

    @staticmethod
    def _listed( locate, indexed: bool ) -> dict:
        """Each tensor's file. Only the files with a tensor of the head are located, which is what downloads them."""
        if not indexed:
            file = locate( 'model.safetensors' )

            return { name: file for name in shard_header( file ) }

        weight_map = json.loads( locate( INDEX_NAME ).read_text( encoding='utf-8' ) )[ 'weight_map' ]
        located = { shard: locate( shard ) for shard in { s for n, s in weight_map.items() if n.startswith( PREFIX ) } }

        return { name: located[ shard ] for name, shard in weight_map.items() if name.startswith( PREFIX ) }

    def names( self ) -> set:
        return set( self.files )

    def shape( self, name: str ) -> tuple:
        if name not in self.files:
            raise KeyError( f"expected tensor '{name}' not in the checkpoint" )

        return self.shapes[ name ]

    def tensor( self, name: str ):
        from safetensors import safe_open

        file = self.files[ name ]

        if file not in self._handles:
            self._handles[ file ] = safe_open( file, framework='pt' )

        return self._handles[ file ].get_tensor( name )


def expand_drafter_tensor_map( names, num_experts: int ) -> list:
    return [
        TensorMapping( 'drafter.norm_hidden.weight', ( f'{PREFIX}pre_fc_norm_hidden.weight', ) ),
        TensorMapping( 'drafter.fc_hidden.weight', ( f'{PREFIX}fc_hidden.weight', ), is_linear=True ),
        TensorMapping( 'drafter.norm_embedding.weight', ( f'{PREFIX}pre_fc_norm_embedding.weight', ) ),
        TensorMapping( 'drafter.fc_embedding.weight', ( f'{PREFIX}fc_embedding.weight', ), is_linear=True ),
        *_gated_residual( 'drafter.layer.attn_residual', f'{LAYER}.attn_hyper_connection' ),
        *_attention( 'drafter.layer', LAYER ),
        *_gated_residual( 'drafter.layer.mlp_residual', f'{LAYER}.mlp_hyper_connection' ),
        *_feed_forward( 'drafter.layer', LAYER, names, num_experts ),
        *_gated_residual( 'drafter.final_mixer', f'{PREFIX}hyper_connection_mixer', read_only=True ),
    ]


def _verify( checkpoint: DraftHeadCheckpoint, hidden: int, width: int, head_dim: int ):
    """What the head's wiring needs of its sizes: the rest is checked against the target when it loads."""
    expected = {
        f'{PREFIX}fc_hidden.weight': ( hidden, hidden ),
        f'{PREFIX}fc_embedding.weight': ( hidden, hidden ),
        f'{PREFIX}pre_fc_norm_embedding.weight': ( hidden, ),
        f'{LAYER}.self_attn.k_norm.weight': ( head_dim, ),
        f'{PREFIX}hyper_connection_mixer.hc_norm.weight': ( width, ),
        f'{LAYER}.attn_hyper_connection.hc_norm.weight': ( width, ),
    }

    if width % hidden != 0:
        raise ValueError( f'a residual state of {width} is not a whole number of streams of {hidden}' )

    if f'{PREFIX}layers.1.self_attn.q_proj.weight' in checkpoint.names():
        raise ValueError( 'the draft head has more than one layer; one is modelled' )

    for name, want in expected.items():
        if checkpoint.shape( name ) != want:
            raise ValueError( f'{name}: checkpoint gives {checkpoint.shape( name )}, the others imply {want}' )


def convert_drafter( model_name: str, output_path: str, dtype: str = 'bfloat16' ):
    checkpoint = DraftHeadCheckpoint( model_name )
    names = checkpoint.names()

    width = checkpoint.shape( f'{PREFIX}pre_fc_norm_hidden.weight' )[ 0 ]
    hidden = checkpoint.shape( f'{PREFIX}fc_hidden.weight' )[ 0 ]
    head_dim = checkpoint.shape( f'{LAYER}.self_attn.q_norm.weight' )[ 0 ]
    num_experts = checkpoint.shape( f'{LAYER}.mlp.gate.weight' )[ 0 ]

    _verify( checkpoint, hidden, width, head_dim )

    block_size = fp8_block_size( checkpoint.config )
    mappings = expand_drafter_tensor_map( names, num_experts )
    model_id = Path( model_name.rstrip( '/\\' ) ).stem.replace( '.', '_' ).replace( '-', '_' )

    writer = MilaStreamingWeightWriter( output_path )
    writer.set_metadata( {
        'architecture': 'qwen4_drafter',
        'model_name': model_id,
        'dtype': dtype,
        'embedding_dim': hidden,
        'hc_count': width // hidden,
        'head_dim': head_dim,
        'num_experts': num_experts,
    } )

    for mapping in mappings:
        writer.declare( mapping.mila, dtype, output_shape( mapping, checkpoint, 1 ) )

    consumed = set()

    with writer:
        for mapping in mappings:
            sources = [ read_source( checkpoint, source, names, block_size ) for source in mapping.sources ]
            consumed.update( mapping.sources )
            consumed.update( scale for scale in ( fp8_scale_name( source, names ) for source in mapping.sources ) if scale )
            writer.write( mapping.mila, _qwen38._tensor_to_numpy( transform( mapping, sources, head_dim, 1 ), dtype ) )

    if unconsumed := names - consumed:
        raise ValueError( f'{len( unconsumed )} tensors of the head were not consumed: {sorted( unconsumed )[ :10 ]}' )

    print( f'  {len( mappings )} Mila tensors, {writer.total_data_bytes() / 1024**3:.3f} GiB, every {PREFIX}* tensor consumed' )
    print( f'  Output: {output_path}' )


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description='Convert the draft head of a Qwen 4 checkpoint to Mila format' )
    parser.add_argument( '--model', type=str, required=True,
        help='HuggingFace model name, a local checkpoint directory, or a safetensors file with the mtp.* tensors' )
    parser.add_argument( '--output', type=str, required=True, help='Output path for the Mila weight file' )
    parser.add_argument( '--dtype', type=str, default='bfloat16', choices=[ 'float32', 'bfloat16' ],
        help='Target dtype (default: bfloat16)' )

    args = parser.parse_args()
    convert_drafter( args.model, args.output, args.dtype )
