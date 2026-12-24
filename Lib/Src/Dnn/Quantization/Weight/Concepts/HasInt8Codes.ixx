/**
 * @file HasInt8Codes.ixx
 * @brief Detects a per-group weight format whose codes are signed 8-bit integers.
 */

export module Dnn.Quantization.Weight.HasInt8Codes;

import std;

namespace Mila::Dnn::Quant::Weight
{
    /**
     * @brief One two's complement byte a weight; a weight is code * its group's scale.
     *
     * Detection is structural, so a policy defined outside the core satisfies it without the core naming it.
     */
    export template<typename T>
        concept HasInt8Codes = requires
    {
        { T::kIsInt8 } -> std::convertible_to<bool>;
        { T::kQuantizationGroupSize } -> std::convertible_to<int>;
    } && T::kIsQuantized && T::kIsInt8;
}
