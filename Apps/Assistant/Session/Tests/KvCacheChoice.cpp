/**
 * @file KvCacheChoice.cpp
 * @brief The harness runs a model with the FP8 cache only where that reaches the context agentic work is measured at and
 *        the uncompressed cache does not (AssistantOnboarding.md 4.4, round 12), or holds more experts on the device.
 */

#include <gtest/gtest.h>
#include <optional>

import Mila;
import Assistant.KvCacheChoice;
import Assistant.KvCachePrice;

namespace Mila::Tests::Apps::Assistant
{
    using Mila::Assistant::chooseKvCache;
    using Mila::Assistant::KvCachePrice;
    using Mila::Dnn::KvCacheCompression;
    using Mila::Deployment::kAgenticContextLength;

    // Gemma 4 26B-A4B Q4_0 on the 16 GB card, as the planner priced it on 2026-11-25: 37,888 uncompressed, 65,536 FP8.
    TEST( KvCacheChoiceTest, AModelTheFp8CacheTakesToTheAgenticDepthRunsWithIt )
    {
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 37888 }, KvCachePrice{ 65536 } ), KvCacheCompression::FP8 );
        EXPECT_EQ( chooseKvCache( std::nullopt, KvCachePrice{ 65536 } ), KvCacheCompression::FP8 ) << "fitting only with the FP8 cache";
    }

    // Gemma 4 12B Q4_0 there plans 262,144 uncompressed.
    TEST( KvCacheChoiceTest, AModelThatReachesTheAgenticDepthUncompressedStaysUncompressed )
    {
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 262144 }, KvCachePrice{ 262144 } ), KvCacheCompression::None );
        EXPECT_EQ( chooseKvCache( KvCachePrice{ kAgenticContextLength }, KvCachePrice{ kAgenticContextLength + 1024 } ),
            KvCacheCompression::None );
    }

    // Qwen 4 35B-A3B Q4_0 on the 16 GB card, planned 2026-12-22: 229,376 with 56 experts a layer uncompressed, 262,144 with
    // 76 at FP8.
    TEST( KvCacheChoiceTest, AModelWhoseExpertsAreSplitTakesTheCacheThatHoldsMoreOfThem )
    {
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 229376, 56 }, KvCachePrice{ 262144, 76 } ), KvCacheCompression::FP8 );
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 32768, 120 }, KvCachePrice{ 32768, 124 } ), KvCacheCompression::FP8 )
            << "a context the person fixed, short of the agentic depth";
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 262144, 76 }, KvCachePrice{ 262144, 76 } ), KvCacheCompression::None )
            << "nothing gained";
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 262144, 56 }, KvCachePrice{ 131072, 90 } ), KvCacheCompression::None )
            << "less context";
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 262144, 56 }, std::nullopt ), KvCacheCompression::None );
    }

    TEST( KvCacheChoiceTest, AnFp8CacheThatStillFallsShortIsNotTaken )
    {
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 16384 }, KvCachePrice{ 32768 } ), KvCacheCompression::None ) << "longer, but still no agent";
        EXPECT_EQ( chooseKvCache( KvCachePrice{ 16384 }, std::nullopt ), KvCacheCompression::None ) << "no FP8 cache for it";
        EXPECT_EQ( chooseKvCache( std::nullopt, std::nullopt ), KvCacheCompression::None );
    }
}
