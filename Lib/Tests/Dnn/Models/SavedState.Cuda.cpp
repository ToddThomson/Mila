/**
 * @file SavedState.Cuda.cpp
 * @brief A conversation's saved state, put back after another conversation ran over every layer, goes on as the run
 *        that never stopped, bit for bit; and a reply paused at its pause points is the reply never paused
 *        (Specifications/Apps/Assistant/AssistantMasterSession.md 8.2 to 8.4), on CUDA. The checks are SavedStateChecks.h.
 *
 * On small seeded Llama, Gemma and Qwen networks, decode replay on and off; and on the published models, through
 * LanguageModel, whose state carries the prefix-reuse records and the sampling stream as well.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

import Mila;

#include "Common/DecodeHarness.h"
#include "Measurement/LogLikelihoodHarness.h"
#include "Common/TinyDecodeNetworks.h"
#include "Dnn/Models/SavedStateChecks.h"

namespace Mila::Tests::Dnn::Models
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace SavedStateChecks;

    namespace
    {
        using TinyLlama = LlamaTransformer<DeviceType::Cuda, TensorDataType::BF16>;
        using TinyLlamaFp8Kv = LlamaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, Quant::KvCache::PerTokenKvFp8<>>;
        using TinyGemma = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, GemmaModel<DeviceType::Cuda, TensorDataType::BF16>::GemmaSlidingKvPolicy>;
        using TinyQwen = QwenTransformer<DeviceType::Cuda, TensorDataType::BF16>;

        const DeviceId kDevice = Device::Cuda( 0 );

        class SavedStateCudaTests : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if ( getDeviceCount( DeviceType::Cuda ) == 0 )
                    GTEST_SKIP() << "CUDA device not available";
            }
        };
    }

    TEST_F( SavedStateCudaTests, Llama_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kDevice, false );
        expectRestoredContinuesAsNeverParked<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kDevice, true );
        expectWithoutTheRestoreTheStepsDiffer<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateCudaTests, LlamaFp8Cache_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyLlamaFp8Kv>( Common::tinyLlamaConfig( kContextLength ), kDevice, true );
    }

    TEST_F( SavedStateCudaTests, GemmaRing_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, false );
        expectRestoredContinuesAsNeverParked<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, true );
        expectWithoutTheRestoreTheStepsDiffer<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateCudaTests, QwenHybrid_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, false );
        expectRestoredContinuesAsNeverParked<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, true );
        expectWithoutTheRestoreTheStepsDiffer<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateCudaTests, GemmaRing_AnotherConversationResumesAtTheSharedPrefix )
    {
        expectConversationsShareThePrefix<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, false );
        expectConversationsShareThePrefix<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, true );
    }

    TEST_F( SavedStateCudaTests, QwenHybrid_AnotherConversationResumesAtTheSharedPrefix )
    {
        expectConversationsShareThePrefix<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, false );
        expectConversationsShareThePrefix<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, true );
    }

    TEST_F( SavedStateCudaTests, RestoreRefusesAnotherNetworksState )
    {
        auto network = Common::buildTinyNetwork<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kContextLength, kDevice );
        auto other = Common::buildTinyNetwork<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kContextLength, kDevice );

        ( void )Measurement::hostLogits( *network, network->prefill( Measurement::deviceTokens( *network, tokensTo( kPrompt, 7 ) ) ) );

        ModelState state;
        network->saveState( state );

        EXPECT_THROW( other->restoreState( state ), std::invalid_argument );
    }

    // ====================================================================
    // Through LanguageModel, on the published models
    // ====================================================================

    TEST( SavedStateModelCudaTests, Llama32_3B_Bf16 )
    {
        using Llama = LlamaModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin";

        expectModelGoesOnAsNeverParked( "llama 3.2 3b bf16", weights,
            [&] { return Llama::load( weights, LlamaModelConfig( 4096 ), Device::Cuda( 0 ) ); } );
    }

    TEST( SavedStateModelCudaTests, Gemma4_12B_Fp4 )
    {
        using Gemma = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors";

        GemmaModelConfig config;
        config.withContextLength( 4096 ).withWeightQuantization( WeightQuantization::FP4 );

        expectModelGoesOnAsNeverParked( "gemma 4 12b fp4", weights,
            [&] { return Gemma::load( weights, config, Device::Cuda( 0 ) ); } );
    }

    // ====================================================================
    // Paused inside a reply (GenerationPause), through LanguageModel
    // ====================================================================

    TEST( PausedReplyModelCudaTests, Llama32_3B_Bf16 )
    {
        using Llama = LlamaModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin";

        expectPausedReplyAsNeverPaused( "llama 3.2 3b bf16", weights,
            [&] { return Llama::load( weights, LlamaModelConfig( 8192 ), Device::Cuda( 0 ) ); } );
    }

    TEST( PausedReplyModelCudaTests, Gemma4_12B_Fp4 )
    {
        using Gemma = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_fp4.safetensors";

        GemmaModelConfig config;
        config.withContextLength( 8192 ).withWeightQuantization( WeightQuantization::FP4 );

        expectPausedReplyAsNeverPaused( "gemma 4 12b fp4", weights,
            [&] { return Gemma::load( weights, config, Device::Cuda( 0 ) ); } );
    }

    // Every pause point is a draft round's, on a chat prompt in prose, where a draft can be wrong.
    TEST( PausedReplyModelCudaTests, Gemma4_12B_Q4_0_WithDraftModel )
    {
        using Gemma = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_q4_0.safetensors";
        const fs::path drafter = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_drafter_int6_head.safetensors";
        const fs::path tokenizer = modelsDirectory() / "gemma" / "gemma_tokenizer.bin";

        if ( !fs::exists( drafter ) || !fs::exists( tokenizer ) )
            GTEST_SKIP() << "Needs " << drafter.string() << " and " << tokenizer.string();

        const Deployment::Request request = Deployment::Request()
            .withWeightQuantization( WeightQuantization::Q4_0 )
            .withContextLength( 8192 )
            .withSpeculativeDecode( drafter, 4 );

        expectPausedProseReplyAsNeverPaused( "gemma 4 12b q4_0 drafted", weights,
            [&] { return Gemma::load( weights, request ); }, gemmaChatPrompt( tokenizer ), { 0, 2, 5 } );
    }

    // About 15 GiB of weights, so it runs only where the first device is that large.
    TEST( PausedReplyModelCudaTests, Qwen38_27B_Fp4 )
    {
        using Qwen = QwenModel<DeviceType::Cuda, TensorDataType::BF16>;
        const fs::path weights = modelsDirectory() / "qwen" / "qwen38_27b_fp4.safetensors";

        QwenModelConfig config( 8192 );
        config.withWeightQuantization( WeightQuantization::FP4 );

        const Deployment::Request request = Deployment::Request()
            .withWeightQuantization( WeightQuantization::FP4 )
            .withContextLength( 8192 )
            .withAllowedDevices( Device::Cuda( 0 ) );

        if ( fs::exists( weights ) && !Qwen::planDeployment( weights, request ) )
            GTEST_SKIP() << "The first CUDA device is too small for Qwen 3.8 27B";

        expectPausedReplyAsNeverPaused( "qwen 3.8 27b fp4", weights,
            [&] { return Qwen::load( weights, config, Device::Cuda( 0 ) ); } );
    }
}
