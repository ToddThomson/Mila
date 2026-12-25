"""The tiny Qwen 4 model and its fitted draft head with their integer weights stored packed, for a backend that reads them
only as stored (Specifications/Metal/MetalBackend.md 5).

mila-export plans a context of 512 and the tiny model holds 64, so it cannot write these. Reads the BF16 files that
convert_weights.py and tiny_draft_head_reference.py wrote and adds beside them, as safetensors:

    qwen4_tiny_moe_q4_0                       the routed experts Q4_0, the rest BF16
    qwen4_tiny_moe_q4_0_q8_0                  the attention, DeltaNet and shared-expert projections and lm_head Q8_0 as well
    qwen4_tiny_moe_drafter_fitted_q4_0        the draft head of the first; its lm_head is Q4_0 in the BF16 file already
    qwen4_tiny_moe_drafter_fitted_q4_0_q8_0   the draft head of the second

    python Qwen4/tiny_packed_files.py --directory <data-dir>/Models/Qwen4/qwen4_tiny_moe
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

from common import pack_q4_0

GROUP = 32
DTYPES = { 0: 'F32', 1: 'F16', 2: 'BF16', 3: 'I32', 4: 'U8' }

EXPERTS = ( 'ffn.experts.gate_up_proj', 'ffn.experts.down_proj' )
DENSE = ( 'fc_in_proj_a', 'fc_in_proj_b', 'fc_in_proj_qk', 'fc_in_proj_v', 'fc_in_proj_z', 'fc_o_proj', 'fc_out_proj',
    'fc_qkv_proj', 'ffn.shared.fc_down', 'ffn.shared.fc_gate_up' )


def read_weights( path: Path ):
    """A Mila .bin's metadata, and its tensors by name as (dtype, shape, bytes)."""
    data = path.read_bytes()
    magic, _, count, metadata_bytes = struct.unpack_from( '<4sIII', data )

    if magic != b'ALIM':
        raise ValueError( f'{path} is not a Mila weights file' )

    metadata = json.loads( data[ 16:16 + metadata_bytes ] )
    at, tensors = 16 + metadata_bytes, {}

    for _ in range( count ):
        length, = struct.unpack_from( '<I', data, at )
        name = data[ at + 4:at + 4 + length ].decode( 'utf-8' )
        at += 4 + length
        dtype, rank = struct.unpack_from( '<II', data, at )
        shape = struct.unpack_from( f'<{rank}I', data, at + 8 )
        offset, size = struct.unpack_from( '<QQ', data, at + 8 + 4 * rank )
        at += 24 + 4 * rank
        tensors[ name ] = ( DTYPES[ dtype ], list( shape ), data[ offset:offset + size ] )

    return metadata, tensors


def write_safetensors( path: Path, metadata: dict, tensors: dict ):
    header, offset = { '__metadata__': metadata }, 0

    for name, ( dtype, shape, data ) in tensors.items():
        header[ name ] = { 'dtype': dtype, 'shape': shape, 'data_offsets': [ offset, offset + len( data ) ] }
        offset += len( data )

    encoded = json.dumps( header ).encode()
    encoded += b' ' * ( -len( encoded ) % 64 )

    with open( path, 'wb' ) as file:
        file.write( struct.pack( '<Q', len( encoded ) ) + encoded )

        for _, _, data in tensors.values():
            file.write( data )

    print( f'{path.name}: {sum( dtype == "U8" for dtype, _, _ in tensors.values() )} packed of {len( tensors )} tensors' )


def values( tensor ) -> np.ndarray:
    dtype, shape, data = tensor

    if dtype != 'BF16':
        raise ValueError( f'expected BF16 weights, not {dtype}' )

    return ( np.frombuffer( data, '<u2' ).astype( '<u4' ) << 16 ).view( '<f4' ).reshape( shape )


def pack_q4( tensor ):
    weight = values( tensor )
    codes, scales = pack_q4_0( weight.reshape( -1, weight.shape[ -1 ] ).copy() )
    leading = list( weight.shape[ :-1 ] )

    return ( ( 'U8', [ *leading, weight.shape[ -1 ] // 2 ], codes.tobytes() ),
        ( 'F16', [ *leading, weight.shape[ -1 ] // GROUP ], scales.astype( '<f2' ).tobytes() ) )


def pack_q8( tensor ):
    """Int8Packing.ixx's rule: a group's largest magnitude at 127, codes rounded half to even against the stored scale."""
    weight = values( tensor )
    rows, columns = weight.shape
    groups = weight.reshape( rows, columns // GROUP, GROUP )
    scales = ( np.abs( groups ).max( -1 ) / 127 ).astype( '<f2' )
    divisor = scales[ ..., None ].astype( np.float32 )
    codes = np.rint( np.divide( groups, divisor, out=np.zeros_like( groups ), where=divisor > 0 ) ).clip( -127, 127 ).astype( np.int8 )

    return ( 'U8', [ rows, columns ], codes.tobytes() ), ( 'F16', [ rows, columns // GROUP ], scales.tobytes() )


def packed( tensors: dict, dense: bool ) -> dict:
    result = {}

    for name, tensor in tensors.items():
        # The draft head's lm_head is packed by convert_drafter.py, whatever the target's format.
        is_dense = name == 'lm_head.weight' or any( name.endswith( f'.{part}.weight' ) for part in DENSE )

        if name.endswith( EXPERTS ):
            result[ name ], result[ f'{name}_scale' ] = pack_q4( tensor )
        elif dense and is_dense:
            result[ name ], result[ f'{name}_scale' ] = pack_q8( tensor )
        else:
            result[ name ] = tensor

    return result


def main():
    parser = argparse.ArgumentParser( description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter )
    parser.add_argument( '--directory', type=Path, required=True, help='the tiny model\'s directory, read and written' )
    directory = parser.parse_args().directory

    for name in ( 'qwen4_tiny_moe', 'qwen4_tiny_moe_drafter_fitted' ):
        config, tensors = read_weights( directory / f'{name}_bf16.bin' )

        for quantization, dense in ( ( 'q4_0', False ), ( 'q4_0_q8_0', True ) ):
            metadata = { 'mila_config': json.dumps( config ) }

            # A draft head's file names no format: its tensors do.
            if name == 'qwen4_tiny_moe':
                metadata[ 'mila_quantization' ] = quantization

            write_safetensors( directory / f'{name}_{quantization}.safetensors', metadata, packed( tensors, dense ) )


if __name__ == '__main__':
    main()
