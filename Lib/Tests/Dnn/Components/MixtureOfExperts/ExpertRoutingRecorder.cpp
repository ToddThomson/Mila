/**
 * @file ExpertRoutingRecorder.cpp
 * @brief ExpertRoutingRecorder's trace records: labels from the publishing block, tags, weights at BF16, and no file
 *        when nothing routed (Specifications/MixtureOfExperts.md 8.1).
 */

#include <gtest/gtest.h>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;

#include "ExpertRoutingTrace.h"

namespace Mila::Tests::Dnn::Components::MixtureOfExperts
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char* kLayer0 = "gemma.tf_layer_0.ffn.router";
        constexpr const char* kLayer1 = "gemma.tf_layer_1.ffn.router";

        fs::path temporaryTrace()
        {
            std::random_device entropy;
            const unsigned int suffix = entropy();
            const std::string name = "expert_routing_" + std::to_string( suffix ) + ".mert";

            return fs::temp_directory_path() / name;
        }

        /// Removes the trace when the test ends, pass or fail.
        class TraceFile
        {
        public:

            TraceFile()
                : path_( temporaryTrace() )
            {
            }

            ~TraceFile()
            {
                std::error_code ignored;
                fs::remove( path_, ignored );
            }

            const fs::path& path() const noexcept
            {
                return path_;
            }

        private:

            fs::path path_;
        };
    }

    TEST( ExpertRoutingRecorderTests, BlockOutput_LabelsTheRoutingBelowIt )
    {
        TraceFile file;

        {
            ExpertRoutingRecorder recorder( file.path(), "conversation", "master" );
            const std::vector<std::int32_t> experts{ 3, 7, 1, 0 };
            const std::vector<float> weights{ 0.75f, 0.25f, 0.5f, 0.5f };

            recorder.expertCount( kLayer0, 8 );
            recorder.routed( kLayer0, 2, 2, experts, weights );

            // An unrelated path, and a sibling whose name only begins the same, label nothing.
            recorder.finished( "gemma.tf_layer_0.attention", ComputePass::Prefill );
            recorder.finished( "gemma.tf_layer_", ComputePass::Prefill );
            recorder.finished( "gemma.tf_layer_0", ComputePass::Forward );
            recorder.finished( "gemma.tf_layer_0", ComputePass::Prefill );

            const std::vector<std::int32_t> decoded{ 5, 6 };

            recorder.routed( kLayer0, 1, 2, decoded, {} );
            recorder.finished( "gemma.tf_layer_0", ComputePass::Decode );

            EXPECT_EQ( recorder.routingCount(), 2u );
        }

        const auto trace = ExpertRoutingTrace::read( file.path() );

        EXPECT_EQ( trace.version, ExpertRoutingRecorder::kFormatVersion );
        ASSERT_EQ( trace.layer_paths.size(), 1u );
        EXPECT_EQ( trace.layer_paths[ 0 ], kLayer0 );
        ASSERT_EQ( trace.routings.size(), 2u );

        const auto& prefill = trace.routings[ 0 ];

        EXPECT_EQ( prefill.pass, 1 );
        EXPECT_EQ( prefill.layer, 0 );
        EXPECT_EQ( prefill.expert_count, 8 );
        EXPECT_EQ( prefill.top_k, 2 );
        EXPECT_EQ( prefill.rows, 2u );
        EXPECT_EQ( prefill.experts, ( std::vector<std::uint16_t>{ 3, 7, 1, 0 } ) );
        EXPECT_EQ( prefill.weights, ( std::vector<float>{ 0.75f, 0.25f, 0.5f, 0.5f } ) );
        EXPECT_EQ( prefill.session, "conversation" );
        EXPECT_EQ( prefill.role, "master" );

        const auto& decode = trace.routings[ 1 ];

        EXPECT_EQ( decode.pass, 2 );
        EXPECT_EQ( decode.rows, 1u );
        EXPECT_TRUE( decode.weights.empty() );
    }

    TEST( ExpertRoutingRecorderTests, RoutingNeverLabelled_IsWrittenUnlabelled )
    {
        TraceFile file;

        {
            ExpertRoutingRecorder recorder( file.path(), "s", "r" );
            const std::vector<std::int32_t> first{ 1, 2 };
            const std::vector<std::int32_t> second{ 3, 4 };

            recorder.routed( kLayer0, 1, 2, first, {} );
            recorder.routed( kLayer0, 1, 2, second, {} );
        }

        const auto trace = ExpertRoutingTrace::read( file.path() );

        ASSERT_EQ( trace.routings.size(), 2u );
        EXPECT_EQ( trace.routings[ 0 ].pass, 0 );
        EXPECT_EQ( trace.routings[ 0 ].experts, ( std::vector<std::uint16_t>{ 1, 2 } ) );
        EXPECT_EQ( trace.routings[ 1 ].pass, 0 );
        EXPECT_EQ( trace.routings[ 1 ].expert_count, 0 );
    }

    TEST( ExpertRoutingRecorderTests, SetTag_TagsWhatFollowsAndNumbersLayersInFirstSeenOrder )
    {
        TraceFile file;

        {
            ExpertRoutingRecorder recorder( file.path(), "first", "master" );
            const std::vector<std::int32_t> experts{ 0, 1 };

            recorder.routed( kLayer1, 1, 2, experts, {} );
            recorder.finished( "gemma.tf_layer_1", ComputePass::Decode );
            recorder.setTag( "first", "master" );
            recorder.setTag( "second", "worker" );
            recorder.routed( kLayer0, 1, 2, experts, {} );
            recorder.finished( "gemma", ComputePass::Decode );
        }

        const auto trace = ExpertRoutingTrace::read( file.path() );

        EXPECT_EQ( trace.tags, 2u );
        ASSERT_EQ( trace.layer_paths.size(), 2u );
        EXPECT_EQ( trace.layer_paths[ 0 ], kLayer1 );
        EXPECT_EQ( trace.layer_paths[ 1 ], kLayer0 );
        ASSERT_EQ( trace.routings.size(), 2u );
        EXPECT_EQ( trace.routings[ 0 ].session, "first" );
        EXPECT_EQ( trace.routings[ 1 ].session, "second" );
        EXPECT_EQ( trace.routings[ 1 ].role, "worker" );
        EXPECT_EQ( trace.routings[ 1 ].layer, 1 );
        EXPECT_EQ( trace.routings[ 1 ].pass, 2 );
    }

    TEST( ExpertRoutingRecorderTests, Weights_RoundToNearestEvenBfloat16 )
    {
        TraceFile file;

        // 1 + 2^-8 sits halfway between two BF16 values and rounds to the even one, 1; 1 + 3 * 2^-8 rounds up.
        const float halfway = 1.0f + 1.0f / 256.0f;
        const float above = 1.0f + 3.0f / 256.0f;

        {
            ExpertRoutingRecorder recorder( file.path(), "s", "r" );
            const std::vector<std::int32_t> experts{ 0, 1 };
            const std::vector<float> weights{ halfway, above };

            recorder.routed( kLayer0, 1, 2, experts, weights );
        }

        const auto trace = ExpertRoutingTrace::read( file.path() );

        ASSERT_EQ( trace.routings.size(), 1u );
        ASSERT_EQ( trace.routings[ 0 ].weights.size(), 2u );
        EXPECT_EQ( trace.routings[ 0 ].weights[ 0 ], 1.0f );
        EXPECT_EQ( trace.routings[ 0 ].weights[ 1 ], 1.0f + 4.0f / 256.0f );
    }

    TEST( ExpertRoutingRecorderTests, NothingRouted_LeavesNoFile )
    {
        TraceFile file;

        {
            ExpertRoutingRecorder recorder( file.path(), "s", "r" );

            recorder.expertCount( kLayer0, 8 );
            recorder.setTag( "other", "r" );
            recorder.flush();
            recorder.finished( "gemma", ComputePass::Decode );
        }

        EXPECT_FALSE( fs::exists( file.path() ) );
    }

    TEST( ExpertRoutingRecorderTests, Routed_ThrowsWhenSpansDoNotMatchRows )
    {
        TraceFile file;
        ExpertRoutingRecorder recorder( file.path(), "s", "r" );
        const std::vector<std::int32_t> three{ 0, 1, 2 };
        const std::vector<std::int32_t> two{ 0, 1 };
        const std::vector<float> one_weight{ 1.0f };
        const std::vector<std::int32_t> negative{ -1, 0 };

        EXPECT_THROW( recorder.routed( kLayer0, 1, 2, three, {} ), std::invalid_argument );
        EXPECT_THROW( recorder.routed( kLayer0, 1, 2, two, one_weight ), std::invalid_argument );
        EXPECT_THROW( recorder.routed( kLayer0, 1, 2, negative, {} ), std::invalid_argument );
        EXPECT_EQ( recorder.routingCount(), 0u );
    }
}
