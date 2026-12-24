/**
 * @file Int8Packing.Cpu.cpp
 * @brief Validates the normative layout and reference rounding of the PerGroupInt8 codec: signed codes from -127 to 127
 * against the group's scale as stored in FP16.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

import Dnn.TensorTypes;
import Dnn.Quantization.Weight.CodebookPacking;
import Dnn.Quantization.Weight.Int8Packing;

using namespace Mila::Dnn;
using namespace Mila::Dnn::Quant::Weight;

namespace
{
    constexpr dim_t kGroup = 32;

    std::vector<float> group( std::initializer_list<float> leading )
    {
        std::vector<float> values( kGroup, 0.0f );
        std::copy( leading.begin(), leading.end(), values.begin() );

        return values;
    }
}

TEST( Int8Packing, BothExtremesTakeFullCodesAndHalvesRoundToEven )
{
    // The largest value is 127 quarters, so a code is four times its value.
    const auto values = group( { 31.75f, -31.75f, 0.125f, 0.375f, -0.625f, 0.25f } );
    std::vector<std::int8_t> codes( kGroup );

    EXPECT_EQ( halfBitsToFloat( encodeInt8Group( values.data(), kGroup, codes.data() ) ), 0.25f );
    EXPECT_EQ( codes[ 0 ], 127 );
    EXPECT_EQ( codes[ 1 ], -127 );
    EXPECT_EQ( codes[ 2 ], 0 );
    EXPECT_EQ( codes[ 3 ], 2 );
    EXPECT_EQ( codes[ 4 ], -2 );
    EXPECT_EQ( codes[ 5 ], 1 );
    EXPECT_EQ( codes[ 6 ], 0 );
}

TEST( Int8Packing, AllZeroGroupHasZeroScaleAndCodes )
{
    for ( const float zero : { 0.0f, -0.0f } )
    {
        const std::vector<float> values( kGroup, zero );
        std::vector<std::int8_t> codes( kGroup, 5 );

        EXPECT_EQ( encodeInt8Group( values.data(), kGroup, codes.data() ), 0 );
        EXPECT_TRUE( std::all_of( codes.begin(), codes.end(), []( std::int8_t code ) { return code == 0; } ) );
    }
}

// A scale below FP16's normal range loses bits, so the largest value may ask for more than 127 steps; it stays at 127.
TEST( Int8Packing, ACodeNeverLeavesItsRange )
{
    std::vector<std::int8_t> codes( kGroup );

    for ( float magnitude = 1.0e-7f; magnitude < 1.0e-2f; magnitude *= 1.07f )
    {
        const auto values = group( { magnitude, -magnitude } );
        encodeInt8Group( values.data(), kGroup, codes.data() );

        EXPECT_GE( codes[ 1 ], -127 ) << magnitude;
        EXPECT_EQ( codes[ 0 ], -codes[ 1 ] ) << magnitude;
    }
}

TEST( Int8Packing, EveryWeightIsWithinHalfAStep )
{
    const dim_t rows = 4;
    const dim_t columns = 256;
    std::mt19937 generator( 13 );
    std::normal_distribution<float> distribution( 0.0f, 0.02f );
    std::vector<float> weights( rows * columns );

    for ( auto& weight : weights )
        weight = distribution( generator );

    std::vector<std::int8_t> codes( weights.size() );
    std::vector<std::uint16_t> scales( rows * columns / kGroup );
    quantizeInt8( weights.data(), rows, columns, kGroup, codes.data(), scales.data() );

    std::vector<float> dequantized( weights.size() );
    dequantizeInt8( codes.data(), scales.data(), rows, columns, kGroup, dequantized.data() );

    for ( dim_t element = 0; element < rows * columns; ++element )
    {
        const float scale = halfBitsToFloat( scales[ element / kGroup ] );

        EXPECT_EQ( dequantized[ element ], static_cast<float>( codes[ element ] ) * scale );

        // Rounding the scale down in FP16 leaves the group's largest value at most 127 * 2^-11 of a step past the last code.
        EXPECT_LE( std::fabs( dequantized[ element ] - weights[ element ] ), ( 0.5f + 127.0f * 0x1p-11f ) * scale )
            << "element " << element;
    }
}
