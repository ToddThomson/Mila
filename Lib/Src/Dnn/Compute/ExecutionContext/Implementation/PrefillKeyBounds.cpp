/**
 * @file PrefillKeyBounds.cpp
 * @brief The checks on a prefill chunk's key bounds. The interface is PrefillKeyBounds.ixx.
 */

module Compute.PrefillKeyBounds;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    PrefillKeyBounds::PrefillKeyBounds( dim_t position_offset, std::span<const dim_t> bounds )
        : position_offset_( position_offset )
    {
        const dim_t rows = static_cast<dim_t>( bounds.size() );
        const dim_t last_row = position_offset + rows - 1;

        if ( rows < 1 || rows > kMostRows )
        {
            throw std::invalid_argument( std::format(
                "A prefill chunk with key bounds has 1 to {} rows, and this one has {}", kMostRows, rows ) );
        }

        last_keys_.reserve( bounds.size() );

        for ( dim_t i = 0; i < rows; ++i )
        {
            const dim_t row = position_offset + i;
            const dim_t bound = bounds[ static_cast<std::size_t>( i ) ];

            if ( bound < row || bound > last_row || ( i > 0 && bound < bounds[ static_cast<std::size_t>( i - 1 ) ] ) )
            {
                throw std::invalid_argument( std::format(
                    "Prefill key bound {} for row {} must lie in [{}, {}] and not fall below the bound of the row before it",
                    bound, row, row, last_row ) );
            }

            last_keys_.push_back( narrowToKernelIndex( bound ) );
        }
    }

    void PrefillKeyBounds::requireChunk( dim_t position_offset, dim_t rows ) const
    {
        const dim_t own_rows = static_cast<dim_t>( last_keys_.size() );

        if ( position_offset != position_offset_ || rows != own_rows )
        {
            throw std::logic_error( std::format(
                "The prefill key bounds were set for rows [{}, {}), and a prefill of rows [{}, {}) asked for them",
                position_offset_, position_offset_ + own_rows, position_offset, position_offset + rows ) );
        }
    }
}
