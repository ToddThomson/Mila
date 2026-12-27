/**
 * @file SharedExpertGateConfig.cpp
 * @brief Config-archetype tests for SharedExpertGateConfig (see Specifications/Tests/Testing.md).
 */

#include <gtest/gtest.h>
#include <stdexcept>

import Mila;

namespace Mila::Tests::Dnn::Components::MixtureOfExperts
{
    using namespace Mila::Dnn;

    TEST( SharedExpertGateConfigTests, Construct_StoresHiddenSize )
    {
        EXPECT_EQ( SharedExpertGateConfig( 2048 ).getHiddenSize(), 2048 );
    }

    TEST( SharedExpertGateConfigTests, Construct_ThrowsForNonPositiveHiddenSize )
    {
        EXPECT_THROW( SharedExpertGateConfig( 0 ), std::invalid_argument );
        EXPECT_THROW( SharedExpertGateConfig( -1 ), std::invalid_argument );
    }

    TEST( SharedExpertGateConfigTests, Metadata_RoundTripPreservesHiddenSize )
    {
        SharedExpertGateConfig restored( 1 );

        restored.fromMetadata( SharedExpertGateConfig( 2048 ).toMetadata() );

        EXPECT_EQ( restored.getHiddenSize(), 2048 );
    }

    TEST( SharedExpertGateConfigTests, ToString_NonEmpty )
    {
        EXPECT_FALSE( SharedExpertGateConfig( 2048 ).toString().empty() );
    }
}
