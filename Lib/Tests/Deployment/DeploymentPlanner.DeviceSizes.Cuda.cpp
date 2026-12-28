/**
 * @file DeploymentPlanner.DeviceSizes.Cuda.cpp
 * @brief What is chosen for the two mixture-of-experts models as a device's free memory grows from 4 GiB to 48 in small
 *        steps: more memory never plans less.
 *
 * The models' own planners on readings given to them. Plans are compared by the order they were chosen by, so this shows
 * that the order is followed, not that it is right. That takes a measurement of what each part of it is worth. Two checks
 * do not lean on it: no context is shorter than the shortest one planned unasked, and none falls as memory grows until
 * the agentic depth is reached. It checks decisions, not speed: nothing is loaded. Needs the
 * packages' files for their geometry, so it never runs in CI.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

import Mila;

namespace Mila::Tests::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace fs = std::filesystem;

    namespace
    {
        constexpr std::size_t kMiB = std::size_t{ 1 } << 20;

        /// From too little for either model to what a 48 GB card has at the most.
        constexpr std::size_t kLeastFreeMiB = 4 * 1024;
        constexpr std::size_t kMostFreeMiB = 48 * 1024;

        /// The suite's step, and the finer one of the tests run by hand.
        constexpr std::size_t kStepMiB = 128;
        constexpr std::size_t kFineStepMiB = 32;

        constexpr std::size_t kLittleHostMemory = 15800 * kMiB;

        /// Rows of a prefill chunk that are worth more than a longer context, past the agentic depth.
        constexpr dim_t kFullChunk = 1024;

        /// Written out, so that a change to the library's is noticed here.
        constexpr dim_t kShortestContext = 16384;

        using Choose = std::function<ChosenDeployment( DeviceReadings& )>;

        DeviceReadings readingsOf( std::size_t free_bytes, std::size_t pinnable_host_bytes )
        {
            DeviceReading reading{ .device = Device::Cuda( 0 ) };
            reading.free_bytes = free_bytes;
            reading.total_bytes = free_bytes;
            reading.allocation_granularity = allocationGranularity( Device::Cuda( 0 ) );
            reading.pinnable_host.total_bytes = pinnable_host_bytes;
            reading.pinnable_host.available_bytes = pinnable_host_bytes;

            return DeviceReadings( { reading } );
        }

        /// The order of Deployment.md section 5, written out here so that it is checked and not repeated.
        auto worthOf( const Plan& plan )
        {
            const bool deep = plan.contextLength() >= kAgenticContextLength;

            return std::tuple( deep, deep ? std::min( plan.prefillChunkRows(), kFullChunk ) : 0,
                plan.contextLength(), plan.prefillChunkRows(), plan.speculativeDecode().has_value(),
                plan.expertsOnDevice().value_or( 0 ), plan.kvCacheCompression() == KvCacheCompression::None );
        }

        std::string describe( const std::optional<Plan>& plan )
        {
            if ( !plan )
                return "no plan";

            return std::format( "context {}, chunk {}, {} cache, {}{}", plan->contextLength(), plan->prefillChunkRows(),
                plan->kvCacheCompression() == KvCacheCompression::FP8 ? "FP8" : "uncompressed",
                plan->speculativeDecode() ? "draft model" : "no draft model",
                plan->expertsOnDevice() ? std::format( ", {} experts a layer", *plan->expertsOnDevice() ) : std::string{} );
        }

        /// Plans every size, printing where the kind of plan changes and counting where it is worth less than a smaller size's.
        void expectNoLessWithMoreMemory( std::size_t pinnable_host_bytes, const Choose& choose, std::size_t step_mib = kStepMiB,
            std::size_t least_free_mib = kLeastFreeMiB, std::size_t most_free_mib = kMostFreeMiB, bool print_all = false )
        {
            const auto kindOf = []( const std::optional<Plan>& plan )
            {
                return plan ? std::tuple( plan->contextLength() >= kAgenticContextLength, plan->prefillChunkRows(), plan->kvCacheCompression() == KvCacheCompression::FP8,
                    plan->speculativeDecode().has_value() ) : std::tuple( false, dim_t{ 0 }, false, false );
            };

            std::optional<Plan> smaller;
            std::vector<std::string> worse;

            for ( std::size_t free_mib = least_free_mib; free_mib <= most_free_mib; free_mib += step_mib )
            {
                DeviceReadings readings = readingsOf( free_mib * kMiB, pinnable_host_bytes );
                const std::optional<Plan> plan = choose( readings ).plan;

                if ( print_all || free_mib == least_free_mib || free_mib == most_free_mib || kindOf( plan ) != kindOf( smaller ) )
                    std::cout << std::format( "[sizes] {:>6} MiB free: {}\n", free_mib, describe( plan ) );

                if ( smaller && ( !plan || worthOf( *plan ) < worthOf( *smaller ) ) )
                    worse.push_back( std::format( "{} MiB free: {}; with {} MiB less: {}", free_mib, describe( plan ), step_mib, describe( smaller ) ) );

                if ( plan )
                    EXPECT_GE( plan->contextLength(), kShortestContext ) << free_mib << " MiB free";

                if ( plan && smaller && smaller->contextLength() < kAgenticContextLength )
                    EXPECT_GE( plan->contextLength(), smaller->contextLength() ) << free_mib << " MiB free";

                smaller = plan;
            }

            EXPECT_TRUE( worse.empty() ) << worse.size() << " sizes plan less than the one before, the first at " << worse.front();
            ASSERT_TRUE( smaller.has_value() ) << "nothing fits the largest device";
        }

        fs::path hubFile( const char* package, const char* file )
        {
            return fs::path( TEST_DATA_DIR ) / "Hub" / package / file;
        }
    }

    class DeploymentPlannerDeviceSizesCudaTests : public ::testing::Test
    {
    protected:

        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
                GTEST_SKIP() << "No CUDA device available";
        }

        static Choose gemma()
        {
            return []( DeviceReadings& readings )
            {
                return chooseDeployment( Request{}.withAllowedDevices( Device::Cuda( 0 ) ), [&]( const Request& asked )
                    {
                        return GemmaModel<DeviceType::Cuda, TensorDataType::BF16>::planDeployment( gemmaWeights(), asked, readings );
                    }, {}, SpeculativeDecode{ gemmaDrafter(), 2 } );
            };
        }

        static Choose qwen4()
        {
            return []( DeviceReadings& readings )
            {
                return chooseDeployment( Request{}.withAllowedDevices( Device::Cuda( 0 ) ), [&]( const Request& asked )
                    {
                        return Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>::planDeployment( qwen4Weights(),
                            Serialization::PackageFiles::besideWeights( qwen4Weights() ), asked, readings );
                    }, {}, SpeculativeDecode{ qwen4DraftHead(), 6 } );
            };
        }

        static fs::path gemmaWeights()
        {
            return hubFile( "gemma-4-26b-a4b-it-q4_0", "gemma4_26b_a4b_it_q4_0.safetensors" );
        }

        static fs::path gemmaDrafter()
        {
            return hubFile( "gemma-4-26b-a4b-it-q4_0", "gemma4_26b_a4b_it_qat_drafter_int6_head.safetensors" );
        }

        static fs::path qwen4Weights()
        {
            return hubFile( "qwen4-35b-a3b-q4_0-q8_0", "qwen4_35b_a3b_q4_0-q8_0.safetensors" );
        }

        static fs::path qwen4DraftHead()
        {
            return hubFile( "qwen4-35b-a3b-q4_0-q8_0", "qwen4_35b_a3b_drafter_q4_0-q8_0.safetensors" );
        }
    };

    TEST_F( DeploymentPlannerDeviceSizesCudaTests, Gemma4_26B_MoreMemoryPlansNoLess )
    {
        if ( !fs::exists( gemmaWeights() ) || !fs::exists( gemmaDrafter() ) )
            GTEST_SKIP() << "Not present: " << gemmaWeights().string();

        expectNoLessWithMoreMemory( 0, gemma() );
    }

    // From the first plan there is to a full chunk at the agentic depth, every size printed: where other programs' use of
    // a card would put it.
    TEST_F( DeploymentPlannerDeviceSizesCudaTests, Gemma4_26B_UpToTheAgenticDepth )
    {
        if ( !fs::exists( gemmaWeights() ) || !fs::exists( gemmaDrafter() ) )
            GTEST_SKIP() << "Not present: " << gemmaWeights().string();

        expectNoLessWithMoreMemory( 0, gemma(), 2 * kFineStepMiB, 13824, 15168, true );
    }

    TEST_F( DeploymentPlannerDeviceSizesCudaTests, Qwen4_35B_A3B_MoreMemoryPlansNoLess )
    {
        if ( !fs::exists( qwen4Weights() ) || !fs::exists( qwen4DraftHead() ) )
            GTEST_SKIP() << "Not present: " << qwen4Weights().string();

        expectNoLessWithMoreMemory( 0, qwen4() );
    }

    // Host memory decides the context of a small device, whose experts are mostly there.
    TEST_F( DeploymentPlannerDeviceSizesCudaTests, Qwen4_35B_A3B_MoreMemoryPlansNoLessBesideLittleHostMemory )
    {
        if ( !fs::exists( qwen4Weights() ) || !fs::exists( qwen4DraftHead() ) )
            GTEST_SKIP() << "Not present: " << qwen4Weights().string();

        expectNoLessWithMoreMemory( kLittleHostMemory, qwen4() );
    }

    // By hand, one at a time or side by side: about a minute each.
    TEST_F( DeploymentPlannerDeviceSizesCudaTests, DISABLED_Gemma4_26B_InFineSteps )
    {
        expectNoLessWithMoreMemory( 0, gemma(), kFineStepMiB );
    }

    TEST_F( DeploymentPlannerDeviceSizesCudaTests, DISABLED_Qwen4_35B_A3B_InFineSteps )
    {
        expectNoLessWithMoreMemory( 0, qwen4(), kFineStepMiB );
    }

    TEST_F( DeploymentPlannerDeviceSizesCudaTests, DISABLED_Qwen4_35B_A3B_InFineStepsBesideLittleHostMemory )
    {
        expectNoLessWithMoreMemory( kLittleHostMemory, qwen4(), kFineStepMiB );
    }
}
