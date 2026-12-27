"""The tiny Qwen 4 model and its fitted draft head with their integer weights stored packed, for a backend that reads them
only as stored (Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md 5).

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
from pathlib import Path

import numpy as np

from packed_weights import QUANTIZATIONS, packing_of

DTYPES = { 0: 'F32', 1: 'F16', 2: 'BF16', 3: 'I32', 4: 'U8' }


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


def packed( tensors: dict, quantization: str ) -> dict:
    result = {}

    for name, tensor in tensors.items():
        packing = packing_of( name, quantization )

        if packing is None:
            result[ name ] = tensor
            continue

        codes, scales = packing( values( tensor ) )
        result[ name ] = ( 'U8', list( codes.shape ), codes.tobytes() )
        result[ f'{name}_scale' ] = ( 'F16', list( scales.shape ), scales.tobytes() )

    return result


def main():
    parser = argparse.ArgumentParser( description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter )
    parser.add_argument( '--directory', type=Path, required=True, help='the tiny model\'s directory, read and written' )
    directory = parser.parse_args().directory

    for name in ( 'qwen4_tiny_moe', 'qwen4_tiny_moe_drafter_fitted' ):
        config, tensors = read_weights( directory / f'{name}_bf16.bin' )

        for quantization in QUANTIZATIONS:
            stored = quantization.replace( '-', '_' )
            metadata = { 'mila_config': json.dumps( config ) }

            # A draft head's file names no format: its tensors do.
            if name == 'qwen4_tiny_moe':
                metadata[ 'mila_quantization' ] = stored

            write_safetensors( directory / f'{name}_{stored}.safetensors', metadata, packed( tensors, quantization ) )


if __name__ == '__main__':
    main()
