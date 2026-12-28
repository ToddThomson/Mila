/**
 * @file DeploymentChoice.Cpu.cpp
 * @brief Plans are compared whole, by one order (Specifications/Deployment/Deployment.md section 5): the order itself, what is
 *        planned to choose a model's KV cache and draft model by it, and that more memory never plans less. On described
 *        plans and a made-up network; no device is read.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <expected>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

import Mila;

namespace Mila::Tests::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Deployment;

    namespace
    {
        constexpr PrefillChunking kFull{ .chunk_rows = 1024, .unconstrained_chunk_rows = 1024 };

        PrefillChunking reducedTo( dim_t rows )
        {
            return { .chunk_rows = rows, .unconstrained_chunk_rows = 1024 };
        }

        /// What a described model gives a request.
        struct Described
        {
            dim_t context_length;
            std::optional<dim_t> experts_on_device{};
            PrefillChunking prefill{ kFull };
            Plan::ContextLimit limit{ Plan::ContextLimit::DeviceMemory };
        };

        Plan planOf( const Described& described, const Request& request )
        {
            const DeviceReading reading{ .device = Compute::DeviceId{ Compute::DeviceType::Cuda, 0 } };
            const Plan plan( reading, described.context_length, described.limit, described.prefill, {}, WeightQuantization::Q4_0,
                request.getKvCacheCompression(), {}, "q4_0", request.getSpeculativeDecode() );

            return described.experts_on_device ? plan.withExpertsOnDevice( *described.experts_on_device, {}, {} ) : plan;
        }

        /// Plans a model as the test says, remembering what it was asked.
        class DescribedModel
        {
        public:

            using Answer = std::function<std::optional<Described>( const Request& )>;

            explicit DescribedModel( Answer answer ) : answer_( std::move( answer ) )
            {
            }

            PlanModel planner()
            {
                return [this]( const Request& request ) -> std::expected<Plans, Refusal>
                    {
                        asked.push_back( request );

                        const std::optional<Described> described = answer_( request );

                        if ( !described )
                            throw std::runtime_error( "it fits nowhere" );

                        return Plans( { planOf( *described, request ) } );
                    };
            }

            std::vector<Request> asked;

        private:

            Answer answer_;
        };

        const SpeculativeDecode kDraft{ "draft.safetensors", 6 };

        bool isFp8( const Request& request )
        {
            return request.getKvCacheCompression() == KvCacheCompression::FP8;
        }

        bool isDrafted( const Request& request )
        {
            return request.getSpeculativeDecode().has_value();
        }

        PlanMerit meritOf( const Described& described, bool fp8 = false, bool drafted = false )
        {
            Request request;
            request.withKvCacheCompression( fp8 ? KvCacheCompression::FP8 : KvCacheCompression::None );

            if ( drafted )
                request.withSpeculativeDecode( kDraft.draft_model, kDraft.draft_tokens );

            return PlanMerit::of( planOf( described, request ) );
        }
    }

    // Each is better than the next by the first thing that differs, though the next has more of everything after it.
    TEST( PlanMeritTest, TheFirstPartThatDiffersDecides )
    {
        const PrefillChunking longer_chunk{ .chunk_rows = 4096, .unconstrained_chunk_rows = 4096 };

        EXPECT_GT( meritOf( { 65536, 0, reducedTo( 64 ) }, true ), meritOf( { 64512, 256, longer_chunk }, false, true ) ) << "the agentic depth";
        EXPECT_GT( meritOf( { 65536, 0, reducedTo( 128 ) }, true ), meritOf( { 262144, 256, reducedTo( 64 ) }, false, true ) ) << "the chunk";
        EXPECT_GT( meritOf( { 65536, 0, longer_chunk }, true ), meritOf( { 65536, 256 }, false, true ) ) << "a chunk past 1,024 rows";
        EXPECT_GT( meritOf( { 65536, 0 }, true, true ), meritOf( { 65536, 256 } ) ) << "the draft model";
        EXPECT_GT( meritOf( { 65536, 9 }, true ), meritOf( { 65536, 8 } ) ) << "experts on the device";
        EXPECT_GT( meritOf( { 65536, 9 } ), meritOf( { 65536, 9 }, true ) ) << "the uncompressed cache";
    }

    // Provisional: context over experts is as the planner had it, and not settled. It waits for tokens a second at several
    // splits with a long conversation loaded (Deployment.md section 5, the open item), and this case goes with that answer.
    TEST( PlanMeritTest, Provisional_ALongerContextOutranksExpertsOnTheDevice )
    {
        EXPECT_GT( meritOf( { 66560, 0 }, true ), meritOf( { 65536, 256 }, false, true ) );
    }

    // Short of the agentic depth context comes first, whatever the chunk.
    TEST( PlanMeritTest, ShortOfTheAgenticDepthNoChunkIsWorthContext )
    {
        EXPECT_GT( meritOf( { 17408, {}, reducedTo( 64 ) } ), meritOf( { 16384 } ) );
        EXPECT_GT( meritOf( { 64512, {}, reducedTo( 64 ) } ), meritOf( { 63488 } ) );
        EXPECT_GT( meritOf( { 64512, {}, reducedTo( 512 ) } ), meritOf( { 64512, {}, reducedTo( 64 ) } ) );
    }

    // The uncompressed cache is taken where it costs nothing, and the FP8 one for whatever counts more.
    TEST( DeploymentChoiceTest, TheCacheIsTheOneOfTheBetterPlan )
    {
        const auto chosenIsFp8 = []( std::optional<Described> uncompressed, std::optional<Described> fp8 )
        {
            DescribedModel model( [&]( const Request& request ) { return isFp8( request ) ? fp8 : uncompressed; } );
            const ChosenDeployment chosen = chooseDeployment( Request(), model.planner() );

            EXPECT_TRUE( chosen.plan.has_value() );
            EXPECT_EQ( chosen.plan->kvCacheCompression(), chosen.request.getKvCacheCompression() );

            return isFp8( chosen.request );
        };

        EXPECT_TRUE( chosenIsFp8( Described{ 37888 }, Described{ 65536 } ) );
        EXPECT_TRUE( chosenIsFp8( Described{ 65536, {}, reducedTo( 64 ) }, Described{ 92160 } ) ) << "a chunk memory did not reduce";
        EXPECT_TRUE( chosenIsFp8( Described{ 66560 }, Described{ 109568 } ) ) << "longer, past the agentic depth";
        EXPECT_TRUE( chosenIsFp8( Described{ 16384 }, Described{ 32768 } ) ) << "longer, short of it";
        EXPECT_TRUE( chosenIsFp8( Described{ 262144, 230 }, Described{ 262144, 256 } ) ) << "more experts on the device";
        EXPECT_TRUE( chosenIsFp8( std::nullopt, Described{ 16384 } ) ) << "it fits with no other";
        EXPECT_FALSE( chosenIsFp8( Described{ 262144 }, Described{ 262144 } ) ) << "nothing gained";
        EXPECT_FALSE( chosenIsFp8( Described{ 262144, 56 }, Described{ 131072, 90 } ) ) << "less context";
        EXPECT_FALSE( chosenIsFp8( Described{ 16384 }, std::nullopt ) ) << "no FP8 cache for it";
    }

    // With and without the draft model, a cache at a time: the head displaces experts the uncompressed cache then has no
    // room for, though without the head both caches hold every one.
    TEST( DeploymentChoiceTest, TheCacheAndTheDraftModelAreChosenTogether )
    {
        DescribedModel model( []( const Request& request )
            { return Described{ 262144, isDrafted( request ) && !isFp8( request ) ? 234 : 256 }; } );

        const ChosenDeployment chosen = chooseDeployment( Request(), model.planner(), {}, kDraft );

        std::set<std::pair<bool, bool>> asked;

        for ( const Request& request : model.asked )
            asked.emplace( isFp8( request ), isDrafted( request ) );

        EXPECT_EQ( asked.size(), 4u );
        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_TRUE( isFp8( chosen.request ) );
        EXPECT_EQ( chosen.request.getSpeculativeDecode(), kDraft );
        EXPECT_EQ( chosen.plan->speculativeDecode(), kDraft );
        EXPECT_EQ( chosen.plan->expertsOnDevice(), 256 );
    }

    TEST( DeploymentChoiceTest, ADraftModelIsUsedWhereItCostsNoContextAndNoChunk )
    {
        const auto drafts = []( std::optional<Described> with, const Described& without )
        {
            DescribedModel model( [&]( const Request& request ) { return isDrafted( request ) ? with : std::optional( without ); } );

            return isDrafted( chooseDeployment( Request(), model.planner(), {}, kDraft ).request );
        };

        EXPECT_TRUE( drafts( Described{ 262144, 70 }, Described{ 262144, 84 } ) ) << "it costs experts alone";
        EXPECT_FALSE( drafts( Described{ 80896 }, Described{ 81920 } ) );
        EXPECT_FALSE( drafts( Described{ 81920, {}, reducedTo( 512 ) }, Described{ 81920 } ) );
        EXPECT_FALSE( drafts( std::nullopt, Described{ 81920 } ) );
    }

    // The first plan has everything another could, so no other is made.
    TEST( DeploymentChoiceTest, AModelWithRoomForEverythingIsPlannedOnce )
    {
        DescribedModel model( []( const Request& ) { return Described{ .context_length = 262144, .limit = Plan::ContextLimit::TrainedMaximum }; } );

        const ChosenDeployment chosen = chooseDeployment(
            Request().withKvCacheCompression( KvCacheCompression::FP8 ), model.planner(), {}, kDraft );

        ASSERT_EQ( model.asked.size(), 1u );
        EXPECT_FALSE( isFp8( chosen.request ) ) << "the request's own cache is not read";
        EXPECT_TRUE( isDrafted( chosen.request ) );
    }

    // All the context without the draft model does not end the search: the FP8 cache may have it with the draft model.
    TEST( DeploymentChoiceTest, AllTheContextWithoutTheDraftModelIsNotEverything )
    {
        DescribedModel model( []( const Request& request )
            {
                return isDrafted( request ) && !isFp8( request ) ? Described{ 200704 }
                    : Described{ .context_length = 262144, .limit = Plan::ContextLimit::TrainedMaximum };
            } );

        const ChosenDeployment chosen = chooseDeployment( Request(), model.planner(), {}, kDraft );

        EXPECT_TRUE( isFp8( chosen.request ) );
        EXPECT_TRUE( isDrafted( chosen.request ) );
    }

    TEST( DeploymentChoiceTest, AModelThatFitsNowhereIsLeftToItsLoad )
    {
        DescribedModel model( []( const Request& ) { return std::nullopt; } );

        const ChosenDeployment chosen = chooseDeployment( Request(), model.planner(), {}, kDraft );

        EXPECT_FALSE( chosen.plan.has_value() );
        EXPECT_FALSE( isFp8( chosen.request ) );
        EXPECT_FALSE( isDrafted( chosen.request ) );
        EXPECT_NE( chosen.account.find( "it fits nowhere" ), std::string::npos ) << chosen.account;
    }

    // The load refuses it again, and what it says is needed is then the least that would do.
    TEST( DeploymentChoiceTest, AModelRefusedWithEveryChoiceIsLeftTheOneThatNeedsLeast )
    {
        const auto refuse = []( const Request& request ) -> std::expected<Plans, Refusal>
            {
                if ( isFp8( request ) && isDrafted( request ) )
                    throw std::runtime_error( "it cannot be planned so" );

                return std::unexpected( Refusal( Refusal::Reason::NoAllowedDeviceFits, {}, {} ) );
            };

        const ChosenDeployment chosen = chooseDeployment( Request(), refuse, {}, kDraft );

        EXPECT_FALSE( chosen.plan.has_value() );
        EXPECT_TRUE( isFp8( chosen.request ) );
        EXPECT_FALSE( isDrafted( chosen.request ) );
    }

    // A context the person fixed is never changed, and the cache is the one it fits with.
    TEST( DeploymentChoiceTest, AFixedContextIsPlannedAsFixed )
    {
        DescribedModel model( []( const Request& request )
            { return isFp8( request ) ? std::optional( Described{ request.getContextLength() } ) : std::nullopt; } );

        const ChosenDeployment chosen = chooseDeployment( Request().withContextLength( 32768 ), model.planner() );

        for ( const Request& asked : model.asked )
            EXPECT_EQ( asked.getContextLength(), 32768 );

        ASSERT_TRUE( chosen.plan.has_value() );
        EXPECT_EQ( chosen.plan->contextLength(), 32768 );
        EXPECT_TRUE( isFp8( chosen.request ) );
    }

    TEST( DeploymentChoiceTest, WhatThePersonSettledIsNotChosenAgain )
    {
        DescribedModel model( []( const Request& ) { return Described{ 16384 }; } );

        EXPECT_FALSE( isDrafted( chooseDeployment( Request(), model.planner(), { .draft_model = false }, kDraft ).request ) );

        for ( const Request& asked : model.asked )
            EXPECT_FALSE( isDrafted( asked ) );

        model.asked.clear();
        const ChosenDeployment fp8 = chooseDeployment( Request(), model.planner(), { .kv_cache = KvCacheCompression::FP8 }, kDraft );

        for ( const Request& asked : model.asked )
            EXPECT_TRUE( isFp8( asked ) );

        EXPECT_EQ( fp8.plan->speculativeDecode(), kDraft );
    }

    namespace
    {
        constexpr std::size_t kMiB = std::size_t{ 1 } << 20;

        /// A network whose footprint is its weights, bytes a context position and bytes a chunk row.
        struct MadeUpNetwork
        {
            static constexpr dim_t kPrefillChunkRungs[] = { 1024, 512, 256, 128, 64 };

            std::size_t weight_bytes;
            std::size_t bytes_a_position;

            MemoryStats getRequiredMemory( const BuildContext& context ) const
            {
                MemoryStats stats;
                stats.device_parameter_bytes = weight_bytes;
                stats.device_state_bytes = static_cast<std::size_t>( context.inputShape()[ 1 ] ) * bytes_a_position
                    + static_cast<std::size_t>( context.getResolvedPrefillSize() ) * ( kMiB / 4 );

                return stats;
            }

            bool wantsPrefillScoreRows() const noexcept
            {
                return false;
            }
        };
    }

    namespace
    {
        std::expected<Plan, DeviceShortfall> planWith( std::size_t free_mib, const Request& request, dim_t trained_maximum = 262144 )
        {
            DeviceReading reading{ .device = Compute::DeviceId{ Compute::DeviceType::Cuda, 0 } };
            reading.free_bytes = free_mib * kMiB;
            reading.total_bytes = free_mib * kMiB;

            return planOnDevice( MadeUpNetwork{ 1000 * kMiB, 16384 }, request, reading, trained_maximum, Serialization::WeightsMetadata{}, "" );
        }
    }

    // 1,000 MiB of weights, and 16 KiB a token: 1,024 MiB hold 65,536 tokens, and a chunk is 16 MiB at 64 rows, 256 at 1,024.
    TEST( DeploymentPlannerTest, PastTheAgenticDepthAFullChunkIsKeptAndShortOfItTheContextIs )
    {
        // 2,300 MiB: 82,176 tokens at 64 rows, and 66,816 at 1,024.
        const auto past = planWith( 2300, Request() );

        ASSERT_TRUE( past.has_value() );
        EXPECT_EQ( past->contextLength(), 66560 );
        EXPECT_EQ( past->prefillChunkRows(), 1024 );
        EXPECT_EQ( past->contextLimitedBy(), Plan::ContextLimit::FullPrefillChunk );

        // 2,000 MiB: 62,976 at 64 rows, and 47,616 at 1,024.
        const auto short_of = planWith( 2000, Request() );

        ASSERT_TRUE( short_of.has_value() );
        EXPECT_EQ( short_of->contextLength(), 62464 );
        EXPECT_EQ( short_of->prefillChunkRows(), 64 );
        EXPECT_EQ( short_of->contextLimitedBy(), Plan::ContextLimit::DeviceMemory );
    }

    // 16,384 tokens take 256 MiB, and the smallest chunk 16: with the weights, 1,272.
    TEST( DeploymentPlannerTest, NoContextTooShortToTalkInIsPlannedUnasked )
    {
        const auto shortest = planWith( 1272, Request() );

        ASSERT_TRUE( shortest.has_value() );
        EXPECT_EQ( shortest->contextLength(), Request::kShortestAutomaticContext );

        const auto refused = planWith( 1271, Request() );

        ASSERT_FALSE( refused.has_value() );
        EXPECT_EQ( refused.error().reason(), DeviceShortfall::Reason::NothingAboveTheFloorFits );
        EXPECT_EQ( refused.error().contextLength(), Request::kShortestAutomaticContext );
        EXPECT_EQ( refused.error().footprint().totalDeviceBytes(), 1272 * kMiB );

        // A person, or a program, can still ask for one.
        EXPECT_TRUE( planWith( 1271, Request().withContextLength( 8192 ) ).has_value() );
        EXPECT_EQ( planWith( 1271, Request().withAutomaticContextLength( 1024 ) )->contextLength(), 15360 );
    }

    TEST( DeploymentPlannerTest, AModelTrainedForLessIsPlannedAtAllItHas )
    {
        EXPECT_EQ( planWith( 4000, Request(), 8192 )->contextLength(), 8192 );
        EXPECT_FALSE( planWith( 1100, Request(), 8192 ).has_value() );
        EXPECT_EQ( planWith( 4000, Request().withAutomaticContextLength( 0, 4096 ) )->contextLength(), 4096 );
    }

    // From weights that just fit to room for everything, a step at a time: a chunk is 16 to 256 MiB, the cache 16 KiB a
    // token or half that, the draft model 500 MiB. Compared by the order itself, so it shows the order is followed, not
    // that the order is right.
    TEST( DeploymentChoiceTest, MoreMemoryNeverPlansLess )
    {
        std::optional<PlanMerit> smaller;

        for ( std::size_t free_mib = 1000; free_mib <= 6400; free_mib += 8 )
        {
            DeviceReading reading{ .device = Compute::DeviceId{ Compute::DeviceType::Cuda, 0 } };
            reading.free_bytes = free_mib * kMiB;
            reading.total_bytes = free_mib * kMiB;

            const ChosenDeployment chosen = chooseDeployment( Request(), [&]( const Request& asked ) -> std::expected<Plans, Refusal>
                {
                    const MadeUpNetwork network{ ( isDrafted( asked ) ? 1500 : 1000 ) * kMiB, isFp8( asked ) ? 8192u : 16384u };
                    auto planned = planOnDevice( network, asked, reading, 262144, Serialization::WeightsMetadata{}, "" );

                    if ( !planned )
                        return std::unexpected( Refusal( Refusal::Reason::NoAllowedDeviceFits, { planned.error() }, {} ) );

                    return Plans( { *planned } );
                }, {}, kDraft );

            if ( !chosen.plan )
            {
                EXPECT_FALSE( smaller.has_value() ) << free_mib << " MiB free plans nothing, and less memory did";

                continue;
            }

            const PlanMerit merit = PlanMerit::of( *chosen.plan );

            if ( smaller )
                EXPECT_GE( merit, *smaller ) << free_mib << " MiB free: " << chosen.account;

            smaller = merit;
        }

        ASSERT_TRUE( smaller.has_value() );
        EXPECT_EQ( smaller->context_length, 262144 );
        EXPECT_TRUE( smaller->drafts && smaller->uncompressed_cache );
    }
}
