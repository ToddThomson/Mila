/**
 * @file DeploymentPlanner.Load.Cuda.cpp
 * @brief Plan, then execute, through the public entry points: a load builds what its plan priced, FP8 KV cache
 *        included, keeps the plan, refuses a package it was not priced for, and throws a refusal it has no plan for.
 *
 * Specifications/Deployment/Deployment.md sections 3.6 and 7, and negative N4. Needs exported weights, so it never runs
 * in CI.
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <string_view>

#include "Common/CudaDeviceScope.h"

import Mila;

namespace Mila::Tests::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace fs = std::filesystem;

    namespace
    {
        using GemmaCudaModel = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        using LlamaCudaModel = LlamaModel<DeviceType::Cuda, TensorDataType::BF16>;
        using QwenCudaModel = QwenModel<DeviceType::Cuda, TensorDataType::BF16>;

        fs::path gemmaWeights()
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "gemma" / "gemma4_12b_it_fp4.safetensors";
        }

        fs::path llamaWeights()
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "llama" / "llama31_8b_instruct_fp4.safetensors";
        }

        fs::path qwenWeights()
        {
            return fs::path( TEST_DATA_DIR ) / "models" / "qwen" / "qwen38_27b_fp4.safetensors";
        }

        /**
         * An FP8 KV request is planned, loaded and built as one: the plan and the model report FP8, and the
         * build allocates what the plan priced. Against the BF16 plan at the same chunk, the state is smaller --
         * the cache that was asked for is the one that was built.
         */
        template<typename TModel>
        void expectFp8KvCacheBuiltAsPriced( const fs::path& weights, DeviceId device, std::string_view label )
        {
            const DeploymentRequest bf16_request =
                DeploymentRequest{}.withFP4Quantization().withContextLength( 8192 ).withAllowedDevices( device );
            const DeploymentRequest fp8_request =
                DeploymentRequest( bf16_request ).withKvCacheCompression( KvCacheCompression::FP8 );

            const auto bf16_planned = TModel::planDeployment( weights, bf16_request );
            const auto fp8_planned = TModel::planDeployment( weights, fp8_request );

            if ( !bf16_planned || !fp8_planned )
                GTEST_SKIP() << label << " at 8192 does not fit this device";

            const DeploymentPlan& plan = fp8_planned->best();

            EXPECT_EQ( plan.kvCacheCompression(), KvCacheCompression::FP8 );

            const auto model = TModel::load( weights, plan );
            const MemoryStats built = model->getMemoryStats();

            EXPECT_EQ( model->getDeploymentPlan().kvCacheCompression(), KvCacheCompression::FP8 );
            EXPECT_EQ( built.device_parameter_bytes, plan.footprint().device_parameter_bytes );
            EXPECT_EQ( built.device_state_bytes, plan.footprint().device_state_bytes );
            EXPECT_EQ( built.device_scratch_bytes, plan.footprint().device_scratch_bytes );

            const DeploymentPlan& bf16_plan = bf16_planned->best();

            std::cout << std::format( "[load] {} 8192 state: BF16 KV {} (chunk {}), FP8 KV {} (chunk {})\n", label,
                bf16_plan.footprint().device_state_bytes, bf16_plan.prefillChunkRows(),
                plan.footprint().device_state_bytes, plan.prefillChunkRows() );

            // A different chunk sizes a different sliding ring, so the states compare only at one chunk.
            if ( bf16_plan.prefillChunkRows() == plan.prefillChunkRows() )
            {
                EXPECT_LT( plan.footprint().device_state_bytes, bf16_plan.footprint().device_state_bytes );
            }
        }
    }

    class DeploymentLoadCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "No CUDA device available";
            }

            ASSERT_EQ( cudaGetDevice( &ordinal_ ), cudaSuccess );
            device_ = DeviceId{ DeviceType::Cuda, ordinal_ };
        }

        int ordinal_{ 0 };
        DeviceId device_{ DeviceType::Cuda, 0 };
    };

    // Section 3.6, depth 2: plan, inspect, run exactly that. The loaded model reports the plan it ran, and what it
    // allocated is what the plan priced (G1 through the entry points).
    TEST_F( DeploymentLoadCudaTests, ALoadBuildsWhatItsPlanPricedAndKeepsThePlan )
    {
        if ( !fs::exists( gemmaWeights() ) )
            GTEST_SKIP() << "Not present: " << gemmaWeights().string();

        const Common::ScopedCurrentCudaDevice current( ordinal_ );

        const auto planned = GemmaCudaModel::planDeployment( gemmaWeights(),
            DeploymentRequest{}.withFP4Quantization().withContextLength( 8192 ).withAllowedDevices( device_ ) );

        if ( !planned )
            GTEST_SKIP() << "does not fit CUDA device " << ordinal_ << ": " << planned.error().toString();

        const DeploymentPlan& plan = planned->best();
        const auto model = GemmaCudaModel::load( gemmaWeights(), plan );
        const MemoryStats built = model->getMemoryStats();

        std::cout << std::format( "[load] gemma 4 12b fp4 context {} chunk {} priced {} built {}\n",
            plan.contextLength(), plan.prefillChunkRows(), plan.footprint().totalDeviceBytes(), built.totalDeviceBytes() );

        EXPECT_EQ( built.device_parameter_bytes, plan.footprint().device_parameter_bytes );
        EXPECT_EQ( built.device_state_bytes, plan.footprint().device_state_bytes );
        EXPECT_EQ( built.device_scratch_bytes, plan.footprint().device_scratch_bytes );

        EXPECT_EQ( model->getDeploymentPlan().contextLength(), plan.contextLength() );
        EXPECT_EQ( model->getDeploymentPlan().prefillChunkRows(), plan.prefillChunkRows() );
        EXPECT_EQ( model->contextLength(), plan.contextLength() );
    }

    // Quantization.md KV decision 5: the request chooses an FP8 cache, and the planner prices exactly what the load
    // builds. Gemma's global layers take it; its sliding ring stays BF16.
    // Deployment.md 12.6: a request that names no weight format plans the one the weights are stored in, so a caller
    // never restates what a pre-quantized package already is. Naming another is still refused.
    TEST_F( DeploymentLoadCudaTests, ARequestNamingNoFormatPlansTheStoredOne )
    {
        if ( !fs::exists( gemmaWeights() ) )
            GTEST_SKIP() << "Not present: " << gemmaWeights().string();

        const Common::ScopedCurrentCudaDevice current( ordinal_ );

        const auto planned = GemmaCudaModel::planDeployment( gemmaWeights(),
            DeploymentRequest{}.withContextLength( 4096 ).withAllowedDevices( device_ ) );

        if ( !planned )
            GTEST_SKIP() << "does not fit CUDA device " << ordinal_ << ": " << planned.error().toString();

        EXPECT_EQ( planned->best().weightQuantization(), WeightQuantization::FP4 );

        EXPECT_THROW( (void)GemmaCudaModel::planDeployment( gemmaWeights(),
            DeploymentRequest{}.withFullPrecision().withContextLength( 4096 ).withAllowedDevices( device_ ) ),
            std::exception );
    }

    TEST_F( DeploymentLoadCudaTests, AnFp8KvCacheRequestIsBuiltAsPriced_Gemma )
    {
        if ( !fs::exists( gemmaWeights() ) )
            GTEST_SKIP() << "Not present: " << gemmaWeights().string();

        const Common::ScopedCurrentCudaDevice current( ordinal_ );

        expectFp8KvCacheBuiltAsPriced<GemmaCudaModel>( gemmaWeights(), device_, "gemma 4 12b fp4" );
    }

    TEST_F( DeploymentLoadCudaTests, AnFp8KvCacheRequestIsBuiltAsPriced_Llama )
    {
        if ( !fs::exists( llamaWeights() ) )
            GTEST_SKIP() << "Not present: " << llamaWeights().string();

        const Common::ScopedCurrentCudaDevice current( ordinal_ );

        expectFp8KvCacheBuiltAsPriced<LlamaCudaModel>( llamaWeights(), device_, "llama 3.1 8b fp4" );
    }

    // Only Qwen's 16 full-attention layers hold a cache; the request's setting is all of theirs.
    TEST_F( DeploymentLoadCudaTests, AnFp8KvCacheRequestIsBuiltAsPriced_Qwen )
    {
        if ( !fs::exists( qwenWeights() ) )
            GTEST_SKIP() << "Not present: " << qwenWeights().string();

        const Common::ScopedCurrentCudaDevice current( ordinal_ );

        expectFp8KvCacheBuiltAsPriced<QwenCudaModel>( qwenWeights(), device_, "qwen 3.8 27b fp4" );
    }

    // N4: a plan priced for one package is refused against another, naming both, before anything is built.
    TEST_F( DeploymentLoadCudaTests, APlanIsRefusedForAPackageItWasNotPricedFor )
    {
        if ( !fs::exists( gemmaWeights() ) || !fs::exists( llamaWeights() ) )
            GTEST_SKIP() << "Needs both the Gemma and the Llama weights";

        const auto planned = LlamaCudaModel::planDeployment( llamaWeights(),
            DeploymentRequest{}.withFP4Quantization().withContextLength( 1024 ).withAllowedDevices( device_ ) );

        if ( !planned )
            GTEST_SKIP() << planned.error().toString();

        try
        {
            [[maybe_unused]] auto model = GemmaCudaModel::load( gemmaWeights(), planned->best() );
            FAIL() << "a Llama plan loaded Gemma weights";
        } catch ( const std::invalid_argument& error )
        {
            std::string message = error.what();
            std::transform( message.begin(), message.end(), message.begin(),
                []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );

            EXPECT_NE( message.find( "llama" ), std::string::npos ) << error.what();
            EXPECT_NE( message.find( "gemma" ), std::string::npos ) << error.what();
        }
    }

    // Deployment.md 12.2 through the fixed entry point: a context length that fits at no chunk is refused before
    // anything is allocated, where it used to be attempted with a warning.
    TEST_F( DeploymentLoadCudaTests, AFixedContextThatDoesNotFitIsThrownAsARefusal )
    {
        if ( !fs::exists( llamaWeights() ) )
            GTEST_SKIP() << "Not present: " << llamaWeights().string();

        LlamaModelConfig config( 131072 );
        config.withFP4Quantization();

        try
        {
            [[maybe_unused]] auto model = LlamaCudaModel::load( llamaWeights(), config, device_ );
            GTEST_SKIP() << "a 131072 context fits CUDA device " << ordinal_ << "; nothing to refuse";
        } catch ( const DeploymentRefusedError& error )
        {
            EXPECT_EQ( error.refusal().reason(), DeploymentRefusal::Reason::NoAllowedDeviceFits ) << error.what();
            ASSERT_EQ( error.refusal().shortfalls().size(), 1u );
            EXPECT_EQ( error.refusal().shortfalls().front().reason(), DeviceShortfall::Reason::FixedContextDoesNotFit );
            EXPECT_EQ( error.refusal().shortfalls().front().contextLength(), 131072 );
            EXPECT_NE( std::string( error.what() ).find( "FixedContextDoesNotFit" ), std::string::npos );
        }
    }

    // Deployment.md 12.8 on the cards in this machine: a request that names no device plans each card alone and
    // ranks them; one that names a card plans only it, and a refusal from it names the cards it did not allow.
    TEST_F( DeploymentLoadCudaTests, AnUnsetRequestPlansEveryCardAndANamedOnePlansOnlyIt )
    {
        if ( !fs::exists( llamaWeights() ) )
            GTEST_SKIP() << "Not present: " << llamaWeights().string();

        const int card_count = static_cast<int>( getDeviceCount( DeviceType::Cuda ) );
        const DeploymentRequest automatic = DeploymentRequest{}.withFP4Quantization().withAutomaticContextLength();

        const auto every = LlamaCudaModel::planDeployment( llamaWeights(), automatic );

        ASSERT_TRUE( every.has_value() ) << every.error().toString();
        EXPECT_EQ( static_cast<int>( every->rankedPlans().size() ), card_count ) << "an 8B FP4 model fits every card";

        for ( std::size_t rank = 1; rank < every->rankedPlans().size(); ++rank )
        {
            const DeploymentPlan& better = every->rankedPlans()[ rank - 1 ];
            const DeploymentPlan& worse = every->rankedPlans()[ rank ];
            const bool better_full = !better.prefillChunking().isMemoryConstrained();
            const bool worse_full = !worse.prefillChunking().isMemoryConstrained();

            EXPECT_TRUE( better_full > worse_full
                || ( better_full == worse_full && better.contextLength() >= worse.contextLength() ) )
                << better.device().toString() << " ranked above " << worse.device().toString();
        }

        const DeviceId last{ DeviceType::Cuda, card_count - 1 };
        const auto named = LlamaCudaModel::planDeployment( llamaWeights(),
            DeploymentRequest( automatic ).withAllowedDevices( last ) );

        ASSERT_TRUE( named.has_value() ) << named.error().toString();
        ASSERT_EQ( named->rankedPlans().size(), 1u );
        EXPECT_EQ( named->best().device(), last );

        const auto refused = LlamaCudaModel::planDeployment( llamaWeights(),
            DeploymentRequest{}.withFP4Quantization().withContextLength( 131072 ).withAllowedDevices( last ) );

        if ( refused )
            GTEST_SKIP() << "a 131072 context fits " << last.toString() << "; nothing to refuse";

        ASSERT_EQ( refused.error().reason(), DeploymentRefusal::Reason::NoAllowedDeviceFits );
        ASSERT_EQ( refused.error().shortfalls().size(), 1u );
        EXPECT_EQ( refused.error().shortfalls().front().reading().device, last );
        EXPECT_EQ( static_cast<int>( refused.error().notAllowed().size() ), card_count - 1 );

        for ( const DeviceReading& other : refused.error().notAllowed() )
        {
            EXPECT_NE( other.device, last );
            EXPECT_FALSE( other.reportsMemory() ) << "a card not allowed is described, never read";
            EXPECT_FALSE( other.stable_identity.empty() );
        }
    }

    // A card named by its stable identity is the card a CUDA index names in this run; one that is not present is
    // refused by that name, never replaced by another card.
    TEST_F( DeploymentLoadCudaTests, ACardNamedByItsStableIdentityIsThatCardAndAnAbsentOneIsRefused )
    {
        if ( !fs::exists( llamaWeights() ) )
            GTEST_SKIP() << "Not present: " << llamaWeights().string();

        const DeviceReading description = DeviceReading::describe( device_ );
        const DeploymentRequest request = DeploymentRequest{}.withFP4Quantization().withContextLength( 1024 );

        const auto named = LlamaCudaModel::planDeployment( llamaWeights(),
            DeploymentRequest( request ).withAllowedDevices( AllowedDevices::parse( description.stable_identity ) ) );

        ASSERT_TRUE( named.has_value() ) << named.error().toString();
        EXPECT_EQ( named->best().device(), device_ );

        const std::string absent = "GPU-00000000-0000-0000-0000-000000000000";
        const auto refused = LlamaCudaModel::planDeployment( llamaWeights(),
            DeploymentRequest( request ).withAllowedDevices( AllowedDevices::parse( absent ) ) );

        ASSERT_FALSE( refused.has_value() );
        EXPECT_EQ( refused.error().reason(), DeploymentRefusal::Reason::AllowedDeviceAbsent );
        ASSERT_EQ( refused.error().absent().size(), 1u );
        EXPECT_EQ( refused.error().absent().front(), absent );
        EXPECT_TRUE( refused.error().shortfalls().empty() ) << "nothing is planned when a named card is absent";
    }
}
