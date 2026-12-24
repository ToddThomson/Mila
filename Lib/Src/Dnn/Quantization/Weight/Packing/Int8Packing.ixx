/**
 * @file Int8Packing.ixx
 * @brief Normative layout and CPU reference codec for the PerGroupInt8 policy.
 * The device quantizers and kernels must match this file exactly; a disagreement is resolved in its favor.
 */

export module Dnn.Quantization.Weight.Int8Packing;

import std;
import Dnn.TensorTypes;
import Dnn.Quantization.Weight.CodebookPacking;

namespace Mila::Dnn::Quant::Weight
{
    // -------------------------------------------------------------------------
    // Layout contract
    //
    // A quantized tensor of [rows, columns] (rows = output features, columns =
    // input features, a multiple of the group size) is stored as two tensors:
    //
    //   codes    [rows, columns] bytes, row-major, each a two's complement code
    //            from -127 to 127. -128 is never written.
    //   scales   IEEE half bits (uint16_t), row-major [row][group], never
    //            negative.
    //
    //   dequantized[row][column] = code * half( scales[row][column / groupSize] )
    //
    // Reference encode:
    //
    //   magnitude = the largest absolute value of the group
    //   scale     = half( magnitude / 127 ), round to nearest even
    //   code      = clamp( rint( x / scale ), -127, 127 ), or 0 where scale is 0
    //
    // The code is taken against the scale as stored, so the rounding of the
    // scale to FP16 costs at most the largest value its last code step.
    // -------------------------------------------------------------------------

    /**
     * @brief Encode one group into its codes and its scale.
     *
     * @param values    groupSize input values.
     * @param groupSize Elements in the group.
     * @param codes     Receives groupSize codes.
     * @return          The group's scale as IEEE half bits.
     */
    export inline std::uint16_t encodeInt8Group( const float* values, dim_t groupSize, std::int8_t* codes ) noexcept
    {
        float magnitude = 0.0f;

        for ( dim_t index = 0; index < groupSize; ++index )
            magnitude = std::max( magnitude, std::fabs( values[ index ] ) );

        const std::uint16_t scale_bits = floatToHalfBits( magnitude / 127.0f );
        const float scale = halfBitsToFloat( scale_bits );

        for ( dim_t index = 0; index < groupSize; ++index )
        {
            // nearbyint rounds half to even in the default rounding mode.
            const float step = scale > 0.0f ? std::nearbyint( values[ index ] / scale ) : 0.0f;

            codes[ index ] = static_cast<std::int8_t>( std::clamp( step, -127.0f, 127.0f ) );
        }

        return scale_bits;
    }

    /**
     * @brief Quantize a row-major matrix into the code tensor and the scale plane.
     *
     * @param weights     [rows, columns] FP32 (a BF16 source widens exactly).
     * @param rows        Rows of the matrix.
     * @param columns     A multiple of groupSize.
     * @param groupSize   Elements that share one scale.
     * @param codes       [rows, columns] codes, fully overwritten.
     * @param scaleBits   [rows, columns / groupSize] IEEE half bits.
     */
    export inline void quantizeInt8(
        const float* weights, dim_t rows, dim_t columns, dim_t groupSize,
        std::int8_t* codes, std::uint16_t* scaleBits ) noexcept
    {
        const dim_t groups = rows * ( columns / groupSize );

        for ( dim_t group = 0; group < groups; ++group )
            scaleBits[ group ] = encodeInt8Group( weights + group * groupSize, groupSize, codes + group * groupSize );
    }

    export inline void dequantizeInt8(
        const std::int8_t* codes, const std::uint16_t* scaleBits,
        dim_t rows, dim_t columns, dim_t groupSize, float* output ) noexcept
    {
        for ( dim_t element = 0; element < rows * columns; ++element )
            output[ element ] = static_cast<float>( codes[ element ] ) * halfBitsToFloat( scaleBits[ element / groupSize ] );
    }
}
