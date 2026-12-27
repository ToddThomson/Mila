/**
 * @file PinnableHostMemoryInfo.Cpu.cpp
 * @brief The rule that says whether blocks can be pinned, against what a system was measured to pin.
 */

#include <gtest/gtest.h>

import Mila;
import std;

namespace Dnn::Compute::Devices::Tests
{
    using namespace Mila::Dnn::Compute;

    namespace
    {
        constexpr std::size_t kMebibyte = std::size_t{ 1 } << 20;

        // What the measured computer had left: 15.131 GiB less the program's own 0.072 (Deployment.md 3.7).
        constexpr PinnableHostMemoryInfo kMeasured{ .available_bytes = 15420 * kMebibyte, .total_bytes = 16261 * kMebibyte };

        std::size_t blocksThatFit( const PinnableHostMemoryInfo& memory, std::size_t block_bytes )
        {
            std::vector<std::size_t> blocks;

            do
            {
                blocks.push_back( block_bytes );
            } while ( memory.fits( blocks ) );

            return blocks.size() - 1;
        }
    }

    TEST( PinnableHostMemoryInfo, BlocksOfOneSizeStopWhereTheSystemStopped )
    {
        EXPECT_EQ( blocksThatFit( kMeasured, 16 * kMebibyte ), 962u );
        EXPECT_EQ( blocksThatFit( kMeasured, 64 * kMebibyte ), 239u );
        EXPECT_EQ( blocksThatFit( kMeasured, 256 * kMebibyte ), 59u );
        EXPECT_EQ( blocksThatFit( kMeasured, 360 * kMebibyte ), 41u );
    }

    TEST( PinnableHostMemoryInfo, OneBlockNeedsTwiceItsSize )
    {
        EXPECT_TRUE( kMeasured.fits( std::array{ 7680 * kMebibyte } ) );
        EXPECT_FALSE( kMeasured.fits( std::array{ 8192 * kMebibyte } ) );
        EXPECT_FALSE( kMeasured.fits( std::array{ std::numeric_limits<std::size_t>::max() } ) );
    }

    TEST( PinnableHostMemoryInfo, TheOrderOfTheBlocksCounts )
    {
        const PinnableHostMemoryInfo memory{ .available_bytes = 100 * kMebibyte, .total_bytes = 100 * kMebibyte };

        EXPECT_TRUE( memory.fits( std::array{ 40 * kMebibyte, 30 * kMebibyte } ) );
        EXPECT_FALSE( memory.fits( std::array{ 30 * kMebibyte, 40 * kMebibyte } ) );
    }

    TEST( PinnableHostMemoryInfo, ABlockCountsRoundedUpToTheSystemsGranularity )
    {
        const PinnableHostMemoryInfo memory{ .available_bytes = 7 * kMebibyte, .total_bytes = 7 * kMebibyte };

        EXPECT_TRUE( memory.fits( std::array{ 2 * kMebibyte, 2 * kMebibyte } ) );
        EXPECT_FALSE( memory.fits( std::array{ 2 * kMebibyte + 1, 2 * kMebibyte } ) );
    }

    // What a load needs left is said in the same terms as what there is: the sum, and the last large block again.
    TEST( PinnableHostMemoryInfo, WhatIsRequiredIsTheLeastThatFits )
    {
        const std::array blocks{ 300 * kMebibyte, 64 * kMebibyte, 100 * kMebibyte, 1 * kMebibyte };
        const std::size_t required = PinnableHostMemoryInfo::required( blocks );

        EXPECT_EQ( required, 600 * kMebibyte );
        EXPECT_TRUE( PinnableHostMemoryInfo{ .available_bytes = required }.fits( blocks ) );
        EXPECT_FALSE( PinnableHostMemoryInfo{ .available_bytes = required - 1 }.fits( blocks ) );
        EXPECT_EQ( PinnableHostMemoryInfo::required( std::array{ 64 * kMebibyte, 64 * kMebibyte } ), 192 * kMebibyte );
        EXPECT_EQ( PinnableHostMemoryInfo::required( {} ), 0u );
    }

    TEST( PinnableHostMemoryInfo, NothingAlwaysFitsAndAnythingNeedsMemory )
    {
        EXPECT_TRUE( PinnableHostMemoryInfo{}.fits( {} ) );
        EXPECT_FALSE( PinnableHostMemoryInfo{}.fits( std::array{ std::size_t{ 1 } } ) );
    }
}
