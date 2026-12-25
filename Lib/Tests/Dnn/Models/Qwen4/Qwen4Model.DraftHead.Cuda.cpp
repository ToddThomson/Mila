/**
 * @file Qwen4Model.DraftHead.Cuda.cpp
 * @brief Qwen4Model with its draft head on CUDA, and with a stored Q8_0 package. The checks every backend runs are
 *        Qwen4DraftHeadChecks.h.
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
        constexpr DeviceType kDeviceType = DeviceType::Cuda;
        using DeviceMemoryResource = CudaDeviceMemoryResource;

        DeviceId testDevice()
        {
            return Device::Cuda( 0 );
        }

        constexpr bool kReplays = true;

        struct Fp32
        {
            static constexpr const char* name = "CudaFp32";
            static constexpr TensorDataType kPrecision = TensorDataType::FP32;
            static constexpr TensorDataType kFittedPrecision = kPrecision;
            static constexpr WeightQuantization kWeights = WeightQuantization::None;
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::None;
            using Network = Qwen4Transformer<kDeviceType, TensorDataType::FP32>;
            static constexpr float kTie = 0.0f;
            static constexpr const char* kWeightsFile = "qwen4_tiny_moe_fp32.bin";
            static constexpr const char* kHeadFile = "qwen4_tiny_moe_drafter_fitted_fp32.bin";
        };

        struct Q4Experts
        {
            static constexpr const char* name = "CudaQ4_0Experts";
            static constexpr TensorDataType kPrecision = TensorDataType::BF16;
            static constexpr TensorDataType kFittedPrecision = kPrecision;
            static constexpr WeightQuantization kWeights = WeightQuantization::Q4_0;
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::None;
            using Network = Qwen4Transformer<kDeviceType, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>>;

            // Twice the 0.037 this precision's logits are off HuggingFace's on this model (Qwen4TransformerTests).
            static constexpr float kTie = 0.075f;
            static constexpr const char* kWeightsFile = "qwen4_tiny_moe_bf16.bin";
            static constexpr const char* kHeadFile = "qwen4_tiny_moe_drafter_fitted_bf16.bin";
        };

        struct Q4ExpertsFp8KvCache : Q4Experts
        {
            static constexpr const char* name = "CudaQ4_0ExpertsFp8KvCache";
            static constexpr KvCacheCompression kKvCache = KvCacheCompression::FP8;
            using Network = Qwen4Transformer<kDeviceType, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>,
                EmbeddingTableResidency::Device, Quant::KvCache::PerTokenKvFp8<>>;
        };

        using Formats = ::testing::Types<Fp32, Q4Experts, Q4ExpertsFp8KvCache>;
    }
}

#include "Dnn/Models/Qwen4/Qwen4DraftHeadChecks.h"

namespace Mila::Tests::Dnn::Models::Qwen4
{
    /// Q8_0 dense layers, made on load from the BF16 weights or already packed in the file.
    class Qwen4ModelStoredDraftHeadCudaTests : public Qwen4ModelDraftHeadTests<Q4Experts>
    {
    protected:
        /// A file that is gone when the test is.
        struct TemporaryFile
        {
            fs::path path;

            ~TemporaryFile()
            {
                std::error_code ignored;
                fs::remove( path, ignored );
            }
        };

        static std::unique_ptr<ModelType> q8_0From( const fs::path& weights, std::optional<dim_t> drafts )
        {
            return ModelType::load( weights, request( drafts ).withWeightQuantization( WeightQuantization::Q4_0Q8_0 ) );
        }
    };

    // The file holds lm_head as Q8_0, which the head's Q4_0 copy cannot be made from: the head's own file has it.
    TEST_F( Qwen4ModelStoredDraftHeadCudaTests, StoredQ8_0_DraftsAsQuantizedOnLoad )
    {
        const TemporaryFile stored{ fs::temp_directory_path() / "mila_qwen4_tiny_moe_stored_q8_0.safetensors" };
        q8_0From( tinyFile( Q4Experts::kWeightsFile ), std::nullopt )->save( stored.path );

        ASSERT_EQ( Serialization::WeightsReader( stored.path ).getTensorDataType( "lm_head.weight" ), TensorDataType::UINT8 );

        const auto prompt = this->prompt();
        const auto made = reply( *q8_0From( tinyFile( Q4Experts::kWeightsFile ), kDrafts ), prompt, kNewTokens );

        ASSERT_EQ( std::ssize( made ), kNewTokens );
        EXPECT_EQ( reply( *q8_0From( stored.path, kDrafts ), prompt, kNewTokens ), made );
    }
}
