/**
 * @file Qwen4Model.DraftHead.Metal.cpp
 * @brief Qwen4Model with its draft head on Metal, in the formats a package stores. The checks are Qwen4DraftHeadChecks.h.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    namespace
    {
        constexpr DeviceType kDeviceType = DeviceType::Metal;
        using DeviceMemoryResource = MetalMemoryResource;

        DeviceId testDevice()
        {
            return Device::Metal( 0 );
        }

        // Decode replay is CUDA's: on Metal asking for it leaves every step called.
        constexpr bool kReplays = false;

        // Twice what the precision's logits are off HuggingFace's on this model (Qwen4TransformerTests).
        constexpr float kTieBf16 = 0.075f;

        template<TensorDataType TPrecision, KvCacheCompression TKvCache, WeightQuantization TWeights>
        struct Format
        {
            static constexpr TensorDataType kPrecision = TPrecision;
            static constexpr TensorDataType kFittedPrecision = TensorDataType::FP16;
            static constexpr WeightQuantization kWeights = TWeights;
            static constexpr KvCacheCompression kKvCache = TKvCache;
            static constexpr float kTie = kTieBf16;

            // Metal reads integer weights only as stored, so the experts' four bits come packed in the file.
            static constexpr const char* kWeightsFile = TWeights == WeightQuantization::None ? "qwen4_tiny_moe_bf16.bin"
                : TWeights == WeightQuantization::Q4_0 ? "qwen4_tiny_moe_q4_0.safetensors" : "qwen4_tiny_moe_q4_0_q8_0.safetensors";
            static constexpr const char* kHeadFile = TWeights == WeightQuantization::None ? "qwen4_tiny_moe_drafter_fitted_bf16.bin"
                : TWeights == WeightQuantization::Q4_0 ? "qwen4_tiny_moe_drafter_fitted_q4_0.safetensors"
                : "qwen4_tiny_moe_drafter_fitted_q4_0_q8_0.safetensors";

            using Network = Qwen4Transformer<DeviceType::Metal, TPrecision,
                std::conditional_t<TWeights == WeightQuantization::None, Quant::Weight::NoWeightQuant, Quant::Weight::PerGroupInt4<32>>,
                EmbeddingTableResidency::Device,
                std::conditional_t<TKvCache == KvCacheCompression::None, Quant::KvCache::NoKvCompression, Quant::KvCache::PerTokenKvFp8<>>,
                std::conditional_t<TWeights == WeightQuantization::Q4_0Q8_0, Quant::Weight::PerGroupInt8<32>, Quant::Weight::NoWeightQuant>>;
        };

        struct Fp16 : Format<TensorDataType::FP16, KvCacheCompression::None, WeightQuantization::None>
        {
            static constexpr const char* name = "MetalFp16";
        };

        struct Q4Experts : Format<TensorDataType::FP16, KvCacheCompression::None, WeightQuantization::Q4_0>
        {
            static constexpr const char* name = "MetalFp16Q4_0Experts";
        };

        struct Q4ExpertsFp8KvCache : Format<TensorDataType::FP16, KvCacheCompression::FP8, WeightQuantization::Q4_0>
        {
            static constexpr const char* name = "MetalFp16Q4_0ExpertsFp8KvCache";
        };

        struct Q4ExpertsBf16 : Format<TensorDataType::BF16, KvCacheCompression::None, WeightQuantization::Q4_0>
        {
            static constexpr const char* name = "MetalBf16Q4_0Experts";
        };

        struct Q8Dense : Format<TensorDataType::FP16, KvCacheCompression::FP8, WeightQuantization::Q4_0Q8_0>
        {
            static constexpr const char* name = "MetalFp16Q8_0DenseFp8KvCache";
        };

        using Formats = ::testing::Types<Fp16, Q4Experts, Q4ExpertsFp8KvCache, Q4ExpertsBf16, Q8Dense>;
    }
}

#include "Dnn/Models/Qwen4/Qwen4DraftHeadChecks.h"

namespace Mila::Tests::Dnn::Models::Qwen4
{
    using Qwen4ModelPlainDraftHeadMetalTests = Qwen4ModelDraftHeadTests<Q8Dense>;

    // A head whose integer weights are not stored packed cannot be loaded here, so it is refused while planning, where the
    // choice of a deployment goes on without it.
    TEST_F( Qwen4ModelPlainDraftHeadMetalTests, AHeadNotStoredPacked_LeavesTheModelWithoutOne )
    {
        const SpeculativeDecode plain{ tinyFile( "qwen4_tiny_moe_drafter_fitted_bf16.bin" ), kDrafts };
        const SpeculativeDecode packed_experts{ tinyFile( "qwen4_tiny_moe_drafter_fitted_q4_0.safetensors" ), kDrafts };
        const SpeculativeDecode packed{ tinyFile( Q8Dense::kHeadFile ), kDrafts };

        const auto planned = []( const Deployment::Request& asked )
        {
            return ModelType::planDeployment( tinyFile( Q8Dense::kWeightsFile ), asked );
        };

        const auto refusal = [&]( const SpeculativeDecode& head )
        {
            try
            {
                ( void )planned( request( std::nullopt ).withSpeculativeDecode( head.draft_model, head.draft_tokens ) );
            }
            catch ( const std::runtime_error& error )
            {
                return std::string( error.what() );
            }

            return std::string();
        };

        EXPECT_NE( refusal( plain ).find( "drafter.layer.ffn.experts.gate_up_proj" ), std::string::npos ) << refusal( plain );
        EXPECT_NE( refusal( packed_experts ).find( "drafter.layer.fc_qkv_proj.weight" ), std::string::npos ) << refusal( packed_experts );
        EXPECT_EQ( refusal( packed ), "" );

        const ChosenDeployment without = chooseDeployment( request( std::nullopt ), planned, {}, plain );

        ASSERT_TRUE( without.plan.has_value() ) << without.account;
        EXPECT_FALSE( without.plan->speculativeDecode().has_value() ) << without.account;

        const auto model = ModelType::load( tinyFile( Q8Dense::kWeightsFile ), *without.plan );
        EXPECT_EQ( std::ssize( reply( *model, prompt(), kNewTokens ) ), kNewTokens );
    }
}
