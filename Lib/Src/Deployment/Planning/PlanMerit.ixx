/**
 * @file PlanMerit.ixx
 * @brief The one order that plans are compared by. See Specifications/Deployment/Deployment.md section 5.
 */

export module Deployment.PlanMerit;

import std;
import Dnn.Component;
import Dnn.ImageWeightsPlacement;
import Dnn.KvCacheCompression;
import Dnn.TensorTypes;
import Deployment.Plan;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;

    /**
     * @brief The context Mila's agentic verdict is measured at (Specifications/Tools/ContextProfile.md): a model is an agent
     *        on this computer only when it is planned at least this long.
     */
    export inline constexpr dim_t kAgenticContextLength = 65536;

    /// Rows of a prefill chunk that come before a longer context; rows past them come after it.
    export inline constexpr dim_t kFullPrefillChunk = 1024;

    /**
     * @brief What a plan gives, its members in the order they count: the first that differs decides, and more is better.
     *
     * Whatever is chosen by it is chosen by it alone. Every plan that fits a device also fits one with more memory, so
     * the best of them is then never worse on the larger device.
     */
    export struct PlanMerit
    {
        bool reaches_agentic_depth{ false };

        /// Up to kFullPrefillChunk, and zero short of the agentic depth, where the model has too little context to give
        /// any of it for speed.
        dim_t prefill_rows{ 0 };

        dim_t context_length{ 0 };

        /// The whole chunk, a family's rungs past kFullPrefillChunk among it.
        dim_t prefill_chunk_rows{ 0 };

        bool drafts{ false };

        /// Zero for a model that holds every expert on the device, or has none.
        dim_t experts_on_device{ 0 };

        bool uncompressed_cache{ false };

        /// Last, so that the image weights are on the device only where nothing else has less for it: they save tens of
        /// milliseconds an image there. False for a plan without them.
        bool image_weights_on_device{ false };

        auto operator<=>( const PlanMerit& ) const = default;

        /// What a context and its chunk give, before the rest is decided.
        [[nodiscard]] static PlanMerit of( dim_t context_length, const PrefillChunking& prefill ) noexcept
        {
            const bool reaches_depth = context_length >= kAgenticContextLength;

            // A chunk memory did not reduce is a full one, however short the context keeps it.
            const bool full = !prefill.isMemoryConstrained() || prefill.chunk_rows >= kFullPrefillChunk;

            return PlanMerit{ .reaches_agentic_depth = reaches_depth,
                .prefill_rows = !reaches_depth ? 0 : full ? kFullPrefillChunk : prefill.chunk_rows,
                .context_length = context_length, .prefill_chunk_rows = prefill.chunk_rows };
        }

        [[nodiscard]] static PlanMerit of( const Plan& plan ) noexcept
        {
            PlanMerit merit = of( plan.contextLength(), plan.prefillChunking() );
            merit.drafts = plan.speculativeDecode().has_value();
            merit.experts_on_device = plan.expertsOnDevice().value_or( 0 );
            merit.uncompressed_cache = plan.kvCacheCompression() == KvCacheCompression::None;
            merit.image_weights_on_device =
                plan.imageWeights().has_value() && plan.imageWeightsPlacement() == ImageWeightsPlacement::Device;

            return merit;
        }
    };
}
