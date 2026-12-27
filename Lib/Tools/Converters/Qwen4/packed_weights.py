"""Qwen 4's integer weight formats as they are stored: which tensors each packs, and the bytes Mila packs on load."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert( 0, str( Path( __file__ ).resolve().parent.parent ) )

from common import pack_q4_0

GROUP = 32
QUANTIZATIONS = ( 'q4_0', 'q4_0-q8_0' )

EXPERTS = ( 'ffn.experts.gate_up_proj', 'ffn.experts.down_proj' )
DENSE = ( 'fc_in_proj_a', 'fc_in_proj_b', 'fc_in_proj_qk', 'fc_in_proj_v', 'fc_in_proj_z', 'fc_o_proj', 'fc_out_proj',
    'fc_qkv_proj', 'ffn.shared.fc_down', 'ffn.shared.fc_gate_up' )


def packing_of( name: str, quantization: str ):
    """The function that packs a tensor of this name, or None where the format leaves it as it is.

    A draft head's own lm_head is not named here: convert_drafter.py packs it as Q4_0 whatever the format.
    """
    if quantization not in QUANTIZATIONS:
        raise ValueError( f'{quantization} is not one of {", ".join( QUANTIZATIONS )}' )

    if name.endswith( EXPERTS ):
        return pack_q4

    is_dense = name == 'lm_head.weight' or any( name.endswith( f'.{part}.weight' ) for part in DENSE )

    return pack_q8 if quantization == 'q4_0-q8_0' and is_dense else None


def packed_shapes( packing, shape ) -> tuple:
    """The shapes of the codes and the scales, for a file that declares its tensors before it writes them."""
    *leading, columns = shape

    return ( *leading, columns // 2 if packing is pack_q4 else columns ), ( *leading, columns // GROUP )


def pack_q4( weight: np.ndarray ) -> tuple:
    """A float32 tensor as Q4_0 over its last axis: codes in uint8, two to a byte, and a float16 scale a group."""
    codes, scales = pack_q4_0( weight.reshape( -1, weight.shape[ -1 ] ).copy() )
    codes_shape, scales_shape = packed_shapes( pack_q4, weight.shape )

    return codes.reshape( codes_shape ), scales.reshape( scales_shape )


def pack_q8( weight: np.ndarray ) -> tuple:
    """A float32 matrix as Q8_0, by Int8Packing.ixx's rule: a group's largest magnitude at 127, codes rounded half to
    even against the stored scale. The codes are signed bytes, held in uint8 as the weights file types them."""
    rows, columns = weight.shape
    groups = weight.reshape( rows, columns // GROUP, GROUP )
    scales = ( np.abs( groups ).max( -1 ) / 127 ).astype( np.float16 )
    divisor = scales[ ..., None ].astype( np.float32 )
    codes = np.rint( np.divide( groups, divisor, out=np.zeros_like( groups ), where=divisor > 0 ) ).clip( -127, 127 )

    return codes.astype( np.int8 ).view( np.uint8 ).reshape( rows, columns ), scales
