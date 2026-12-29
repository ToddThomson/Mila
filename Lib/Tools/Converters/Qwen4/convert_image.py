"""Convert the vision tower of a Qwen 4 checkpoint to Mila format, as a file of its own.

The file is separate from the text model's, so a build or a deployment that does not take images never reads it
(Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 2.1). Mapping (HF -> Mila), all BF16, i = 0..26:

    model.visual.patch_embed.proj.weight [1152,3,2,16,16] -> vision_tower.patch_proj.weight                 [1152, 1536]
    model.visual.patch_embed.proj.bias                    -> vision_tower.patch_proj.bias                   [1152]
    model.visual.pos_embed.weight                         -> vision_tower.position_table                    [2304, 1152]
    ....blocks.{i}.norm1.{weight,bias}                    -> vision_tower.layer_{i}.attn_norm.{weight,bias} [1152]
    ....blocks.{i}.attn.qkv.{weight,bias} [3456, ...]     -> vision_tower.layer_{i}.{q,k,v}_proj.{weight,bias}, a third each
    ....blocks.{i}.attn.proj.{weight,bias}                -> vision_tower.layer_{i}.o_proj.{weight,bias}    [1152, 1152]
    ....blocks.{i}.norm2.{weight,bias}                    -> vision_tower.layer_{i}.ffn_norm.{weight,bias}  [1152]
    ....blocks.{i}.mlp.linear_fc1.{weight,bias}           -> vision_tower.layer_{i}.fc_up.{weight,bias}     [4304, 1152]
    ....blocks.{i}.mlp.linear_fc2.{weight,bias}           -> vision_tower.layer_{i}.fc_down.{weight,bias}   [1152, 4304]
    ....merger.norm.{weight,bias}                         -> vision_tower.merger.norm.{weight,bias}         [1152]
    ....merger.linear_fc1.{weight,bias}                   -> vision_tower.merger.fc_in.{weight,bias}        [4608, 4608]
    ....merger.linear_fc2.{weight,bias}                   -> vision_tower.merger.fc_out.{weight,bias}       [2048, 4608]

The patch projection's inputs are reordered from colour, frame, row, column to frame, row, column, colour, the order an
image's pixels are in. Its two frames are kept apart: added together for a still image they would be rounded to BF16.

Usage:
    python Qwen4/convert_image.py --model Qwen/Qwen4-35B-A3B --output <weights-dir>/Qwen4/qwen4_35b_a3b_image_bf16.bin
    python Qwen4/convert_image.py --model <checkpoint-dir> --weights <safetensors with model.visual.*> --output <file>

    # ExportArtifact --transcode makes the .safetensors a package carries
"""

import sys
from pathlib import Path
sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

import argparse
import json

import torch

from common import MilaStreamingWeightWriter, convert_dtype
from safetensors import safe_open

PREFIX = 'model.visual.'

# Qwen's rotary embedding for images takes this when the config states none, as the 35B-A3B's does not.
DEFAULT_ROPE_THETA = 10000.0

# Fixed in the modeling code, not in the config.
NORM_EPSILON = 1e-6


def tower_layout( config: dict ):
    """The tower's metadata, and each Mila tensor with its shape, its source and what is taken from it."""
    vision = config[ 'vision_config' ]
    width, hidden, layers = vision[ 'hidden_size' ], vision[ 'intermediate_size' ], vision[ 'depth' ]
    patch, frames, merge = vision[ 'patch_size' ], vision[ 'temporal_patch_size' ], vision[ 'spatial_merge_size' ]
    positions, model_dim = vision[ 'num_position_embeddings' ], vision[ 'out_hidden_size' ]
    side = round( positions ** 0.5 )
    rope = vision.get( 'rope_parameters' ) or {}

    # How the decoder's rotary embedding divides a head's pairs among time, row and column.
    decoder_rope = config[ 'text_config' ][ 'rope_parameters' ]
    time_pairs, row_pairs, column_pairs = decoder_rope[ 'mrope_section' ]

    # What the tower is built without; a checkpoint that has one of these is a different tower.
    unsupported = { 'deepstack': bool( vision.get( 'deepstack_visual_indexes' ) ), 'colours': vision[ 'in_channels' ] != 3,
                    'activation': vision[ 'hidden_act' ] != 'gelu_pytorch_tanh', 'position grid': side * side != positions,
                    'rotary embedding': rope.get( 'rope_type', 'axial' ) != 'axial',
                    'decoder positions': decoder_rope.get( 'mrope_interleaved' ) is not True or time_pairs < max( row_pairs, column_pairs ),
                    'output width': model_dim != config[ 'text_config' ][ 'hidden_size' ] }

    if any( unsupported.values() ):
        raise ValueError( f"not the tower Mila builds: {[ name for name, differs in unsupported.items() if differs ]}" )

    metadata = {
        'architecture': 'qwen4_vision_tower',
        'image_patch_size': patch,
        'image_frames': frames,
        'image_merge_size': merge,
        'image_embedding_dim': width,
        'image_hidden_dim': hidden,
        'image_num_heads': vision[ 'num_heads' ],
        'image_num_layers': layers,
        'image_position_side': side,
        'image_row_pairs': row_pairs,
        'image_column_pairs': column_pairs,
        'image_rope_theta': float( rope.get( 'rope_theta', DEFAULT_ROPE_THETA ) ),
        'embedding_dim': model_dim,
        'norm_epsilon': NORM_EPSILON,
    }

    def pixels_last( weight ):
        return weight.permute( 0, 2, 3, 4, 1 )

    def third( index: int ):
        return lambda fused: fused.chunk( 3 )[ index ]

    layout = [
        ( 'patch_proj.weight', ( width, 3 * frames * patch * patch ), 'patch_embed.proj.weight', pixels_last ),
        ( 'patch_proj.bias', ( width, ), 'patch_embed.proj.bias', None ),
        ( 'position_table', ( positions, width ), 'pos_embed.weight', None ),
    ]

    def pair( to: str, source: str, rows: int, columns: int = None, take=None ):
        layout.append( ( f'{to}.weight', ( rows, columns ) if columns else ( rows, ), f'{source}.weight', take ) )
        layout.append( ( f'{to}.bias', ( rows, ), f'{source}.bias', take ) )

    for i in range( layers ):
        to, block = f'layer_{i}', f'blocks.{i}'
        pair( f'{to}.attn_norm', f'{block}.norm1', width )

        for index, name in enumerate( ( 'q_proj', 'k_proj', 'v_proj' ) ):
            pair( f'{to}.{name}', f'{block}.attn.qkv', width, width, third( index ) )

        pair( f'{to}.o_proj', f'{block}.attn.proj', width, width )
        pair( f'{to}.ffn_norm', f'{block}.norm2', width )
        pair( f'{to}.fc_up', f'{block}.mlp.linear_fc1', hidden, width )
        pair( f'{to}.fc_down', f'{block}.mlp.linear_fc2', width, hidden )

    joined = merge * merge * width
    pair( 'merger.norm', 'merger.norm', width )
    pair( 'merger.fc_in', 'merger.linear_fc1', joined, joined )
    pair( 'merger.fc_out', 'merger.linear_fc2', model_dim, joined )

    return metadata, layout


def tower_files( model_name: str, weights: str ):
    """The checkpoint's config, and the file that holds each of the tower's tensors."""
    if Path( model_name ).is_dir():
        locate = lambda name: Path( model_name ) / name
    else:
        from huggingface_hub import hf_hub_download

        locate = lambda name: Path( hf_hub_download( model_name, name ) )

    config = json.loads( locate( 'config.json' ).read_text( encoding='utf-8' ) )

    if weights:
        with safe_open( weights, framework='pt' ) as file:
            return config, { name: Path( weights ) for name in file.keys() if name.startswith( PREFIX ) }

    weight_map = json.loads( locate( 'model.safetensors.index.json' ).read_text( encoding='utf-8' ) )[ 'weight_map' ]
    shards = { name: shard for name, shard in weight_map.items() if name.startswith( PREFIX ) }
    located = { shard: locate( shard ) for shard in sorted( set( shards.values() ) ) }

    return config, { name: located[ shard ] for name, shard in shards.items() }


def tower_state( model_name: str, weights: str = None ):
    """The checkpoint's config, and the tower's tensors under the names HuggingFace's module has for them."""
    config, files = tower_files( model_name, weights )

    if not files:
        raise ValueError( f'{weights or model_name} holds no {PREFIX}* tensors: this checkpoint has no vision tower' )

    state = {}

    for path in sorted( set( files.values() ) ):
        with safe_open( path, framework='pt' ) as file:
            state |= { name[ len( PREFIX ): ]: file.get_tensor( name ) for name, at in files.items() if at == path }

    return config, state


def convert_image( model_name: str, output_path: str, weights: str = None ):
    config, state = tower_state( model_name, weights )
    metadata, layout = tower_layout( config )

    print( 'Resolved image input config:' )
    for k, v in metadata.items():
        print( f'  {k:22s} {v}' )

    unconsumed = set( state ) - { source for _, _, source, _ in layout }

    if unconsumed:
        raise ValueError( f'{len( unconsumed )} image tensors were not consumed: {sorted( unconsumed )[ :10 ]}' )

    raw_name = model_name.rstrip( '/\\' ).replace( '\\', '/' ).rsplit( '/', 1 )[ -1 ]
    writer = MilaStreamingWeightWriter( output_path )
    writer.set_metadata( {
        'architecture': metadata.pop( 'architecture' ),
        'model_name': raw_name.replace( '.', '_' ).replace( '-', '_' ),
        'dtype': 'bfloat16',
        **metadata } )

    tensors = {}

    for name, want, source, take in layout:
        tensor = take( state[ source ] ) if take else state[ source ]

        if name == 'patch_proj.weight':
            tensor = tensor.reshape( tensor.shape[ 0 ], -1 )

        if tuple( tensor.shape ) != want or tensor.dtype != torch.bfloat16:
            raise ValueError( f'{name}: checkpoint gives {tensor.dtype} {tuple( tensor.shape )}, the config implies BF16 {want}' )

        tensors[ name ] = tensor
        writer.declare( f'vision_tower.{name}', 'bfloat16', want )

    with writer:
        for name, tensor in tensors.items():
            writer.write( f'vision_tower.{name}', convert_dtype( tensor.float().contiguous().numpy(), 'bfloat16' ) )

    print( f'\n  {len( layout )} Mila tensors, every image tensor of the checkpoint consumed' )
    print( f'  Output: {output_path}' )


if __name__ == '__main__':
    parser = argparse.ArgumentParser( description="Convert a Qwen 4 checkpoint's vision tower to Mila format" )
    parser.add_argument( '--model', type=str, required=True, help='HuggingFace name or a local checkpoint directory' )
    parser.add_argument( '--weights', type=str, help='One safetensors file with the model.visual.* tensors, in place of the shards' )
    parser.add_argument( '--output', type=str, required=True, help='Output path for the Mila weight file' )

    args = parser.parse_args()
    convert_image( args.model, args.output, args.weights )
