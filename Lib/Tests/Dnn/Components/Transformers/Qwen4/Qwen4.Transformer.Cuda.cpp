/**
 * @file Qwen4.Transformer.Cuda.cpp
 * @brief Qwen4Transformer on CUDA, FP32 and BF16, against the tiny reference. The checks are Qwen4TransformerChecks.h.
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
        constexpr DeviceType kDeviceType = DeviceType::Cuda;
        using DeviceMemoryResource = CudaDeviceMemoryResource;

        DeviceId testDevice()
        {
            return Device::Cuda( 0 );
        }

        constexpr bool kReplays = true;

        struct Fp32Precision
        {
            static constexpr TensorDataType value = TensorDataType::FP32;
            static constexpr const char* name = "CudaFp32";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        struct Bf16Precision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaBf16";
            using KvCache = Quant::KvCache::NoKvCompression;
        };

        // BF16 over the FP8 KV cache, the indexer's keys at BF16 (Models/Qwen4-MoE.md 9.9).
        struct Fp8KvCachePrecision
        {
            static constexpr TensorDataType value = TensorDataType::BF16;
            static constexpr const char* name = "CudaFp8KvCache";
            using KvCache = Quant::KvCache::PerTokenKvFp8<>;
        };

        using NetworkPrecisions = ::testing::Types<Fp32Precision, Bf16Precision, Fp8KvCachePrecision>;
    }
}

#include "Dnn/Components/Transformers/Qwen4/Qwen4TransformerChecks.h"
