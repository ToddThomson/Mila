/**
 * @file Qwen4.Transformer.Metal.cpp
 * @brief Qwen4Transformer on Metal, FP16 and BF16, against the tiny reference. The checks are Qwen4TransformerChecks.h.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Components::Transformers::Qwen4
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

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

        struct Fp16Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP16;
            static constexpr const char* name = "MetalFp16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "MetalBf16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        // BF16 over the FP8 KV cache, the indexer's keys at BF16 (Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
        struct Fp8KvCachePrecision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "MetalFp8KvCache";
            using KvCache = Quant::KvCache::PerTokenKvFp8<>;
        };

        using NetworkPrecisions = ::testing::Types<Fp16Precision, Bf16Precision, Fp8KvCachePrecision>;
    }
}

#include "Dnn/Components/Transformers/Qwen4/Qwen4TransformerChecks.h"
