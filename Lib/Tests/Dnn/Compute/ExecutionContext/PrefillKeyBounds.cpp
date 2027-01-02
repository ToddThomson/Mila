/**
 * @file PrefillKeyBounds.cpp
 * @brief The check on how far a prefill chunk's rows attend, which every device's execution context makes.
 */

#include <gtest/gtest.h>

import Mila;
import std;

namespace Mila::Tests::Dnn::Compute
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    TEST( PrefillKeyBounds, HoldsTheLastKeyOfEachRow )
    {
        // Four rows from position 10, the middle two an image's.
        const PrefillKeyBounds bounds( 10, std::vector<dim_t>{ 10, 12, 12, 13 } );

        EXPECT_TRUE( std::ranges::equal( bounds.lastKeys(), std::vector<int>{ 10, 12, 12, 13 } ) );
    }

    TEST( PrefillKeyBounds, RefusesABoundOutsideItsRowAndChunk )
    {
        // Before the row's own position, falling, and past the chunk.
        EXPECT_THROW( PrefillKeyBounds( 10, std::vector<dim_t>{ 10, 10, 11 } ), std::invalid_argument );
        EXPECT_THROW( PrefillKeyBounds( 0, std::vector<dim_t>{ 2, 2, 2, 3, 2 } ), std::invalid_argument );
        EXPECT_THROW( PrefillKeyBounds( 0, std::vector<dim_t>{ 0, 3, 3 } ), std::invalid_argument );
    }

    TEST( PrefillKeyBounds, RefusesNoRowsAndMoreThanAContextHolds )
    {
        std::vector<dim_t> bounds( static_cast<std::size_t>( PrefillKeyBounds::kMostRows ) );
        std::ranges::iota( bounds, dim_t{ 0 } );

        EXPECT_NO_THROW( PrefillKeyBounds( 0, bounds ) );

        bounds.push_back( PrefillKeyBounds::kMostRows );

        EXPECT_THROW( PrefillKeyBounds( 0, bounds ), std::invalid_argument );
        EXPECT_THROW( PrefillKeyBounds( 0, std::vector<dim_t>{} ), std::invalid_argument );
    }

    TEST( PrefillKeyBounds, AreOneChunksAlone )
    {
        const PrefillKeyBounds bounds( 32, std::vector<dim_t>{ 33, 33 } );

        EXPECT_NO_THROW( bounds.requireChunk( 32, 2 ) );
        EXPECT_THROW( bounds.requireChunk( 0, 2 ), std::logic_error );
        EXPECT_THROW( bounds.requireChunk( 32, 3 ), std::logic_error );
    }
}
