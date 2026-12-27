/**
 * @file SavedState.Metal.cpp
 * @brief A conversation's saved state, put back after another conversation ran over every layer, goes on as the run
 *        that never stopped, bit for bit; and a reply paused at its pause points is the reply never paused
 *        (Specifications/Apps/Assistant/AssistantMasterSession.md 8.2 to 8.4), on Metal. The checks are SavedStateChecks.h.
 *
 * In FP16, which Metal runs on every chip (MetalBackend.md 3.2), on the models a 16 GB Mac holds.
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
    using Mila::Deployment::DeploymentRequest;

    namespace
    {
        constexpr TensorDataType kPrecision = TensorDataType::FP16;

        using TinyLlama = LlamaTransformer<DeviceType::Metal, kPrecision>;
        using TinyGemma = GemmaTransformer<DeviceType::Metal, kPrecision,
            Quant::Weight::NoWeightQuant, GemmaModel<DeviceType::Metal, kPrecision>::GemmaSlidingKvPolicy>;
        using TinyQwen = QwenTransformer<DeviceType::Metal, kPrecision>;

        const DeviceId kDevice = Device::Metal( 0 );

        class SavedStateMetalTests : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if ( getDeviceCount( DeviceType::Metal ) == 0 )
                    GTEST_SKIP() << "Needs a Metal device";
            }
        };
    }

    TEST_F( SavedStateMetalTests, Llama_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kDevice, false );
        expectWithoutTheRestoreTheStepsDiffer<TinyLlama>( Common::tinyLlamaConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateMetalTests, GemmaRing_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, false );
        expectWithoutTheRestoreTheStepsDiffer<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateMetalTests, QwenHybrid_RestoredContinuesAsNeverParked )
    {
        expectRestoredContinuesAsNeverParked<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, false );
        expectWithoutTheRestoreTheStepsDiffer<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice );
    }

    TEST_F( SavedStateMetalTests, GemmaRing_AnotherConversationResumesAtTheSharedPrefix )
    {
        expectConversationsShareThePrefix<TinyGemma>( Common::tinyGemmaConfig( kContextLength ), kDevice, false );
    }

    TEST_F( SavedStateMetalTests, QwenHybrid_AnotherConversationResumesAtTheSharedPrefix )
    {
        expectConversationsShareThePrefix<TinyQwen>( Common::tinyQwenConfig( kContextLength ), kDevice, false );
    }

    // ====================================================================
    // Through LanguageModel, on the published models
    // ====================================================================

    TEST( SavedStateModelMetalTests, Llama32_3B )
    {
        using Llama = LlamaModel<DeviceType::Metal, kPrecision>;
        const fs::path weights = modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin";

        expectModelGoesOnAsNeverParked( "llama 3.2 3b", weights,
            [&] { return Llama::load( weights, LlamaModelConfig( 4096 ), Device::Metal( 0 ) ); } );
    }

    TEST( SavedStateModelMetalTests, Gemma4_12B_Q4_0 )
    {
        using Gemma = GemmaModel<DeviceType::Metal, kPrecision>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_q4_0.safetensors";

        const DeploymentRequest request = DeploymentRequest()
            .withWeightQuantization( WeightQuantization::Q4_0 )
            .withContextLength( 4096 );

        expectModelGoesOnAsNeverParked( "gemma 4 12b q4_0", weights, [&] { return Gemma::load( weights, request ); } );
    }

    // ====================================================================
    // Paused inside a reply (GenerationPause), through LanguageModel
    // ====================================================================

    TEST( PausedReplyModelMetalTests, Llama32_3B )
    {
        using Llama = LlamaModel<DeviceType::Metal, kPrecision>;
        const fs::path weights = modelsDirectory() / "llama" / "llama32_3b_instruct_bf16.bin";

        expectPausedReplyAsNeverPaused( "llama 3.2 3b", weights,
            [&] { return Llama::load( weights, LlamaModelConfig( 8192 ), Device::Metal( 0 ) ); } );
    }

    TEST( PausedReplyModelMetalTests, Gemma4_12B_Q4_0 )
    {
        using Gemma = GemmaModel<DeviceType::Metal, kPrecision>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_q4_0.safetensors";

        const DeploymentRequest request = DeploymentRequest()
            .withWeightQuantization( WeightQuantization::Q4_0 )
            .withContextLength( 8192 );

        expectPausedReplyAsNeverPaused( "gemma 4 12b q4_0", weights, [&] { return Gemma::load( weights, request ); } );
    }

    // Every pause point is a draft round's, on a chat prompt in prose, where a draft can be wrong.
    TEST( PausedReplyModelMetalTests, Gemma4_12B_Q4_0_WithDraftModel )
    {
        using Gemma = GemmaModel<DeviceType::Metal, kPrecision>;
        const fs::path weights = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_q4_0.safetensors";
        const fs::path drafter = modelsDirectory() / "gemma" / "gemma4_12b_it_qat_drafter_bf16.bin";
        const fs::path tokenizer = modelsDirectory() / "gemma" / "gemma_tokenizer.bin";

        if ( !fs::exists( drafter ) || !fs::exists( tokenizer ) )
            GTEST_SKIP() << "Needs " << drafter.string() << " and " << tokenizer.string();

        const DeploymentRequest request = DeploymentRequest()
            .withWeightQuantization( WeightQuantization::Q4_0 )
            .withContextLength( 8192 )
            .withSpeculativeDecode( drafter, 4 );

        expectPausedProseReplyAsNeverPaused( "gemma 4 12b q4_0 drafted", weights,
            [&] { return Gemma::load( weights, request ); }, gemmaChatPrompt( tokenizer ), { 0, 2, 5 } );
    }
}
