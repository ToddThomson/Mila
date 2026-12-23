/**
 * @file Fp8CacheRows.h
 * @brief A KV row as the FP8 cache holds it (PerTokenKvFp8), computed on the host in double.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace Mila::Tests::Dnn::Components::Attention::GQA
{
    /// E4M3 round to nearest even, saturating at 448; subnormals below 2^-6 in steps of 2^-9.
    inline double roundE4m3( double x )
    {
        const double magnitude = std::min( std::fabs( x ), 448.0 );

        if ( magnitude == 0.0 )
        {
            return 0.0;
        }

        const int exponent = std::max( static_cast<int>( std::floor( std::log2( magnitude ) ) ), -6 );
        const double step = std::ldexp( 1.0, exponent - 3 );
        const double rounded = std::min( std::nearbyint( magnitude / step ) * step, 448.0 );

        return std::copysign( rounded, x );
    }

    /// A row as the cache holds it: codes times the row's scale.
    inline std::vector<double> quantizedRow( const float* row, int length )
    {
        float absmax = 0.0f;

        for ( int i = 0; i < length; ++i )
        {
            absmax = std::max( absmax, std::fabs( row[ i ] ) );
        }

        const float scale = absmax / 448.0f;
        const float inverse = absmax > 0.0f ? 1.0f / scale : 0.0f;
        std::vector<double> values( static_cast<std::size_t>( length ) );

        for ( int i = 0; i < length; ++i )
        {
            values[ static_cast<std::size_t>( i ) ] = roundE4m3( row[ i ] * inverse ) * scale;
        }

        return values;
    }
}
