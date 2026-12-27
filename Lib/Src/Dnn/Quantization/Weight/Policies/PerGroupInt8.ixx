/**
 * @file PerGroupInt8.ixx
 * @brief Symmetric per-group INT8 weight quantization: signed 8-bit codes and one FP16 scale per 32 elements of a row.
 */

export module Dnn.Quantization.Weight.PerGroupInt8;

import Dnn.TensorDataType;
import Dnn.Quantization.Weight.WeightQuantPolicy;

namespace Mila::Dnn::Quant::Weight
{
    /**
     * @brief Signed 8-bit codes with one FP16 scale per group of kGroupSize input channels, 8.5 bits a weight: Q8_0.
     *
     * Dequantized value: code * scale, the code from -127 to 127. The layout and the reference rounding are normative in
     * Int8Packing.ixx. A model whose routed experts are Q4_0 can keep its dense projections this way
     * (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 2).
     */
    export template<int kGroupSize = 32>
        struct PerGroupInt8
    {
        static constexpr bool kIsQuantized = true;
        static constexpr TensorDataType kStorageDtype = TensorDataType::UINT8;
        static constexpr TensorDataType kScaleDtype = TensorDataType::FP16;
        static constexpr bool kPerChannel = false;
        static constexpr int kQuantizationGroupSize = kGroupSize;
        static constexpr bool kIsFp4E2M1 = false;
        static constexpr bool kIsInt4 = false;
        static constexpr bool kIsInt6 = false;
        static constexpr bool kIsInt8 = true;
        static constexpr int kStorageBitsPerElement = 8;
    };

    static_assert( WeightQuantPolicy<PerGroupInt8<>> );
}
