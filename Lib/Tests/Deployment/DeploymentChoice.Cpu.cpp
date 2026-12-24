/**
 * @file KvCacheChoice.Cpu.cpp
 * @brief A model runs with the FP8 cache only where that reaches the context agentic work is measured at and the
 *        uncompressed cache does not (Deployment.md 12.11), or holds more experts on the device; and what is planned to
 *        find that out. Its draft model is used where it takes neither context nor prefill chunk (2.1). On described
 *        plans; no device is read.
 */

#include <gtest/gtest.h>
#include <expected>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

import Mila;

namespace Mila::Tests::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Deployment;

    namespace
    {
        /// Plans a model as the test says, remembering what it was asked.
        class DescribedModel
        {
        public:

            using Answer = std::function<std::optional<KvCachePrice>( const DeploymentRequest& )>;

            explicit DescribedModel( Answer answer ) : answer_( std::move( answer ) )
            {
            }

            PlanModel planner()
            {
                return [this]( const DeploymentRequest& request ) -> std::expected<DeploymentPlans, DeploymentRefusal>
                    {
                        asked.push_back( request );

                        const std::optional<KvCachePrice> price = answer_( request );

                        if ( !price )
                            throw std::runtime_error( "it fits nowhere" );

                        DeviceReading reading{ .device = Compute::DeviceId{ Compute::DeviceType::Cuda, 0 } };
                        reading.pinnable_host = { .bytes = 1000 };

                        DeploymentPlan plan( reading, price->context_length, DeploymentPlan::ContextLimit::DeviceMemory, {}, {},
                            WeightQuantization::Q4_0, request.getKvCacheCompression(), {}, "q4_0", request.getSpeculativeDecode() );

                        if ( price->experts_on_device )
                            plan = plan.withExpertsOnDevice( *price->experts_on_device, {}, {} );

                        return DeploymentPlans( { plan } );
                    };
            }

            std::vector<DeploymentRequest> asked;

        private:

            Answer answer_;
        };

        bool isFp8( const DeploymentRequest& request )
        {
            return request.getKvCacheCompression() == KvCacheCompression::FP8;
        }
    }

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

    // A model the uncompressed cache takes to the depth, no expert left off the device, is planned once.
    TEST( KvCacheChoiceTest, AnAutomaticContextIsAskedForAtTheAgenticDepthAndPlannedOnceWhereItIsReached )
    {
        DescribedModel model( []( const DeploymentRequest& ) { return KvCachePrice{ 262144 }; } );

        const ChosenDeployment chosen = chooseDeployment(
            DeploymentRequest().withAutomaticContextLength().withKvCacheCompression( KvCacheCompression::FP8 ), model.planner() );

        ASSERT_EQ( model.asked.size(), 1u );
        EXPECT_EQ( model.asked[ 0 ].getContextFloor(), kAgenticContextLength );
        EXPECT_FALSE( isFp8( chosen.request ) ) << "the request's own cache is not read";
        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_EQ( chosen.plan->contextLength(), 262144 );
    }

    TEST( KvCacheChoiceTest, AModelWhoseExpertsAreSplitIsPlannedWithBothOnOneReadingOfHostMemory )
    {
        DescribedModel model( []( const DeploymentRequest& request )
            { return isFp8( request ) ? KvCachePrice{ 262144, 76 } : KvCachePrice{ 229376, 56 }; } );

        const ChosenDeployment chosen =
            chooseDeployment( DeploymentRequest().withAutomaticContextLength(), model.planner() );

        ASSERT_EQ( model.asked.size(), 2u );
        EXPECT_EQ( model.asked[ 0 ].getPinnableHostMemory().bytes, 0u );
        EXPECT_EQ( model.asked[ 1 ].getPinnableHostMemory().bytes, 1000u );
        EXPECT_TRUE( isFp8( chosen.request ) );
        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_EQ( chosen.plan->expertsOnDevice(), 76 );
        EXPECT_EQ( chosen.plan->kvCacheCompression(), KvCacheCompression::FP8 );
    }

    // Neither cache reaches the depth: the load is left the request as it came, with no floor, and no plan.
    TEST( KvCacheChoiceTest, AModelNeitherCacheTakesToTheDepthIsLeftToItsLoad )
    {
        DescribedModel model( []( const DeploymentRequest& ) { return std::nullopt; } );

        const ChosenDeployment chosen =
            chooseDeployment( DeploymentRequest().withAutomaticContextLength(), model.planner() );

        EXPECT_EQ( model.asked.size(), 2u );
        EXPECT_FALSE( chosen.plan.has_value() );
        EXPECT_FALSE( isFp8( chosen.request ) );
        EXPECT_EQ( chosen.request.getContextFloor(), DeploymentRequest::kContextStep );
        EXPECT_NE( chosen.account.find( "it fits nowhere" ), std::string::npos ) << chosen.account;
    }

    // A context the person fixed is never changed, and one that fits only with the FP8 cache below the depth is not
    // rescued by it: the person asked for that length, and the load says what does not fit.
    TEST( KvCacheChoiceTest, AFixedContextIsPlannedAsFixed )
    {
        DescribedModel model( []( const DeploymentRequest& request ) { return KvCachePrice{ request.getContextLength() }; } );

        const ChosenDeployment chosen = chooseDeployment( DeploymentRequest().withContextLength( 32768 ), model.planner() );

        for ( const DeploymentRequest& asked : model.asked )
            EXPECT_EQ( asked.getContextLength(), 32768 );

        EXPECT_EQ( model.asked.size(), 2u );
        EXPECT_FALSE( isFp8( chosen.request ) );
        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_EQ( chosen.plan->contextLength(), 32768 );
    }

    // A ceiling below the depth is the person's, so no floor is raised past it.
    TEST( KvCacheChoiceTest, ACeilingBelowTheDepthIsKept )
    {
        DescribedModel model( []( const DeploymentRequest& ) { return KvCachePrice{ 16384 }; } );

        const ChosenDeployment chosen = chooseDeployment(
            DeploymentRequest().withAutomaticContextLength( DeploymentRequest::kContextStep, 16384 ), model.planner() );

        EXPECT_EQ( model.asked[ 0 ].getContextFloor(), DeploymentRequest::kContextStep );
        EXPECT_EQ( model.asked[ 0 ].getContextCeiling(), 16384 );
        EXPECT_FALSE( isFp8( chosen.request ) );
    }

    namespace
    {
        const SpeculativeDecode kDraft{ "draft.safetensors", 6 };

        bool isDrafted( const DeploymentRequest& request )
        {
            return request.getSpeculativeDecode().has_value();
        }
    }

    // The draft model costs experts on the device and no context: Qwen 4 35B-A3B on the 16 GB card, 84 a layer without
    // it and 70 with it.
    TEST( DraftModelChoiceTest, ADraftModelThatLeavesTheContextIsUsed )
    {
        DescribedModel model( []( const DeploymentRequest& request )
            { return KvCachePrice{ 262144, isDrafted( request ) ? 70 : isFp8( request ) ? 84 : 56 }; } );

        const ChosenDeployment chosen =
            chooseDeployment( DeploymentRequest().withAutomaticContextLength(), model.planner(), {}, kDraft );

        ASSERT_EQ( model.asked.size(), 3u );
        EXPECT_FALSE( isDrafted( model.asked[ 0 ] ) || isDrafted( model.asked[ 1 ] ) ) << "the cache is chosen without it";
        EXPECT_TRUE( isFp8( model.asked[ 2 ] ) );
        EXPECT_EQ( model.asked[ 2 ].getContextFloor(), 262144 ) << "the planner is not left to give up context for it";
        EXPECT_EQ( model.asked[ 2 ].getPinnableHostMemory().bytes, 1000u );
        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_EQ( chosen.plan->speculativeDecode(), kDraft );
        EXPECT_EQ( chosen.request.getSpeculativeDecode(), kDraft );
        EXPECT_EQ( chosen.plan->expertsOnDevice(), 70 );
    }

    TEST( DraftModelChoiceTest, ADraftModelThatDoesNotFitBesideTheContextIsLeftOut )
    {
        for ( const bool refused : { true, false } )
        {
            DescribedModel model( [&]( const DeploymentRequest& request ) -> std::optional<KvCachePrice>
                {
                    if ( !isDrafted( request ) )
                        return KvCachePrice{ 81920 };

                    return refused ? std::nullopt : std::optional<KvCachePrice>( KvCachePrice{ 80896 } );
                } );

            const ChosenDeployment chosen =
                chooseDeployment( DeploymentRequest().withAutomaticContextLength(), model.planner(), {}, kDraft );

            ASSERT_TRUE( chosen.plan.has_value() );
            EXPECT_EQ( chosen.plan->contextLength(), 81920 );
            EXPECT_FALSE( chosen.plan->speculativeDecode().has_value() );
            EXPECT_FALSE( isDrafted( chosen.request ) );
        }
    }

    TEST( DraftModelChoiceTest, AShorterPrefillChunkIsNotTradedForTheDraftModel )
    {
        const auto plan = []( dim_t chunk )
        {
            const DeviceReading reading{ .device = Compute::DeviceId{ Compute::DeviceType::Cuda, 0 } };

            return DeploymentPlan( reading, 65536, DeploymentPlan::ContextLimit::DeviceMemory, { .chunk_rows = chunk }, {},
                WeightQuantization::Q4_0, KvCacheCompression::FP8, {}, "q4_0" );
        };

        EXPECT_TRUE( draftModelFits( plan( 2048 ), plan( 2048 ) ) );
        EXPECT_FALSE( draftModelFits( plan( 2048 ), plan( 1024 ) ) );
    }

    TEST( DraftModelChoiceTest, WhatThePersonSettledIsNotChosenAgain )
    {
        DescribedModel model( []( const DeploymentRequest& ) { return KvCachePrice{ 16384 }; } );
        const DeploymentRequest request = DeploymentRequest().withAutomaticContextLength();

        const ChosenDeployment off = chooseDeployment( request, model.planner(), { .draft_model = false }, kDraft );

        for ( const DeploymentRequest& asked : model.asked )
            EXPECT_FALSE( isDrafted( asked ) );

        EXPECT_FALSE( off.plan->speculativeDecode().has_value() );

        model.asked.clear();
        const ChosenDeployment fp8 = chooseDeployment( request, model.planner(), { .kv_cache = KvCacheCompression::FP8 }, kDraft );

        ASSERT_EQ( model.asked.size(), 2u ) << "one plan with the cache named, one with the draft model";
        EXPECT_TRUE( isFp8( model.asked[ 0 ] ) && isFp8( model.asked[ 1 ] ) );
        EXPECT_EQ( model.asked[ 0 ].getContextFloor(), DeploymentRequest::kContextStep );
        EXPECT_EQ( fp8.plan->speculativeDecode(), kDraft );
    }
}
