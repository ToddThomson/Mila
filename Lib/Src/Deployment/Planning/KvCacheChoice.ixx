/**
 * @file KvCacheChoice.ixx
 * @brief Which KV cache a model runs with when the person names none: the uncompressed one, or the FP8 one, which holds
 *        a context in half the memory. See Specifications/Deployment/Deployment.md 12.11.
 */

export module Deployment.KvCacheChoice;

import std;
import Dnn.KvCacheCompression;
import Deployment.PublishedModelFit;
export import Deployment.KvCachePrice;

namespace Mila::Deployment
{
    /**
     * @brief The cache for a model, from what the planner makes of it with each; nothing for one that fits nowhere.
     *
     * FP8 in two cases: it reaches the context agentic work is measured at and the uncompressed cache does not; or the
     * model's experts are split between the device and host memory, and FP8 holds more of them on the device at no less
     * context.
     */
    export inline Mila::Dnn::KvCacheCompression chooseKvCache(
        const std::optional<KvCachePrice>& uncompressed, const std::optional<KvCachePrice>& fp8 ) noexcept
    {
        const bool short_of_agentic = !uncompressed || uncompressed->context_length < kAgenticContextLength;
        const bool fp8_reaches = fp8 && fp8->context_length >= kAgenticContextLength;
        const bool more_experts = uncompressed && fp8 && fp8->context_length >= uncompressed->context_length
            && uncompressed->experts_on_device && fp8->experts_on_device
            && *fp8->experts_on_device > *uncompressed->experts_on_device;

        return ( short_of_agentic && fp8_reaches ) || more_experts ? Mila::Dnn::KvCacheCompression::FP8
            : Mila::Dnn::KvCacheCompression::None;
    }
}
