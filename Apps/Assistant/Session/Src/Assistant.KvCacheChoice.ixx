/**
 * @file Assistant.KvCacheChoice.ixx
 * @brief The KV cache Mila runs a model with, chosen by the harness from the planner's prices (AssistantOnboarding.md
 *        4.4, round 12).
 */

export module Assistant.KvCacheChoice;

import std;
import Mila;
import Assistant.KvCachePrice;

namespace Mila::Assistant
{
    /**
     * @brief The uncompressed cache, unless the FP8 cache takes the model to the context agentic work is measured at
     *        where the uncompressed one does not, or holds more of its experts on the device at no less context.
     *
     * The planner prices both and the caller chooses (Specifications/Deployment.md section 2). Choosing this way runs a
     * model measured agentic with the FP8 cache on the 16 GB card -- Gemma 4 26B-A4B, Qwen 3.8 27B fp4-cb3 -- as it was
     * measured. A model split between the device and host memory reads each expert the device lacks over the link, so
     * the memory the FP8 cache frees goes to experts. Every other model that reaches that context stays uncompressed.
     *
     * @param uncompressed What the uncompressed cache's best plan gives; empty when nothing fits.
     * @param fp8 The same with the FP8 cache; empty when nothing fits or the model takes no FP8 cache.
     */
    export inline Mila::Dnn::KvCacheCompression chooseKvCache( const std::optional<KvCachePrice>& uncompressed,
        const std::optional<KvCachePrice>& fp8 ) noexcept
    {
        const bool short_of_agentic = !uncompressed || uncompressed->context_length < Mila::Deployment::kAgenticContextLength;
        const bool fp8_reaches = fp8 && fp8->context_length >= Mila::Deployment::kAgenticContextLength;
        const bool more_experts = uncompressed && fp8 && fp8->context_length >= uncompressed->context_length
            && uncompressed->experts_on_device && fp8->experts_on_device
            && *fp8->experts_on_device > *uncompressed->experts_on_device;

        return ( short_of_agentic && fp8_reaches ) || more_experts ? Mila::Dnn::KvCacheCompression::FP8
            : Mila::Dnn::KvCacheCompression::None;
    }
}
