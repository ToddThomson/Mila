/**
 * @file Plan.ixx
 * @brief One deployment that can be loaded: the values the planner resolved, what stopped each being larger,
 *        and what it was priced for.
 *
 * A load executes a plan and never re-derives a value it holds. See Specifications/Deployment/Deployment.md sections 3.3,
 * 6 and 7.
 */

export module Deployment.Plan;

import std;
import Dnn.Component;
import Dnn.LanguageModelConfig;
import Dnn.ImageWeightsPlacement;
import Dnn.RuntimeMode;
import Dnn.TensorTypes;
import Deployment.DeviceReading;
export import Deployment.SpeculativeDecode;
import Serialization.WeightsReader;
import Compute.DeviceId;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief A deployment the planner found against one reading of its device.
     *
     * It exists only when it can be loaded, as of its reading: on a card that drives a display, free memory can
     * still move before the load, which then fails cleanly on allocation (Deployment.md section 9).
     */
    export class Plan
    {
    public:

        /// What stopped the context length being larger.
        enum class ContextLimit
        {
            /// The request fixed it.
            FixedByCaller,

            /// The model's trained maximum, or the request's ceiling.
            TrainedMaximum,

            /// A longer context would have reduced the prefill chunk (section 5).
            FullPrefillChunk,

            /// A longer context fits at no chunk.
            DeviceMemory,

            /// A longer context leaves more weights in host memory than can be pinned (Deployment.md 3.7).
            HostMemory
        };

        /// What stopped the prefill chunk being larger.
        enum class PrefillChunkLimit
        {
            /// Memory did not reduce it: it is the largest rung the context length admits.
            LargestTheContextPermits,

            /// A larger rung does not fit.
            DeviceMemory
        };

        /**
         * @brief Made by a family's planDeployment; a caller who wants particular values fixes them in the
         *        request instead, so they are checked like any other (section 7).
         */
        Plan(
            const DeviceReading& reading,
            dim_t context_length,
            ContextLimit context_limit,
            const PrefillChunking& prefill,
            const MemoryStats& footprint,
            WeightQuantization weight_quantization,
            KvCacheCompression kv_cache_compression,
            const WeightsMetadata& priced_for,
            std::string priced_stored_quantization,
            std::optional<SpeculativeDecode> speculative_decode = std::nullopt,
            std::optional<std::filesystem::path> image_weights = std::nullopt )
            : reading_( reading ), context_length_( context_length ), context_limit_( context_limit ),
              prefill_( prefill ), footprint_( footprint ), weight_quantization_( weight_quantization ),
              kv_cache_compression_( kv_cache_compression ),
              priced_for_( priced_for ), priced_stored_quantization_( std::move( priced_stored_quantization ) ),
              speculative_decode_( std::move( speculative_decode ) ),
              image_weights_( std::move( image_weights ) )
        {
        }

        [[nodiscard]] DeviceId device() const noexcept
        {
            return reading_.device;
        }

        /// The reading every value here was decided against.
        [[nodiscard]] const DeviceReading& reading() const noexcept
        {
            return reading_;
        }

        [[nodiscard]] dim_t contextLength() const noexcept
        {
            return context_length_;
        }

        [[nodiscard]] ContextLimit contextLimitedBy() const noexcept
        {
            return context_limit_;
        }

        [[nodiscard]] dim_t prefillChunkRows() const noexcept
        {
            return prefill_.chunk_rows;
        }

        [[nodiscard]] PrefillChunkLimit prefillChunkLimitedBy() const noexcept
        {
            return prefill_.isMemoryConstrained()
                ? PrefillChunkLimit::DeviceMemory
                : PrefillChunkLimit::LargestTheContextPermits;
        }

        /// Query positions a layer that prefills unfused scores at a time; zero when every layer prefills fused.
        [[nodiscard]] dim_t prefillScoreRows() const noexcept
        {
            return prefill_.score_rows;
        }

        /// The chunk, the largest rung the context admits memory aside, and the block of score rows.
        [[nodiscard]] const PrefillChunking& prefillChunking() const noexcept
        {
            return prefill_;
        }

        /// What the build allocates, category by category (Deployment.md G1).
        [[nodiscard]] const MemoryStats& footprint() const noexcept
        {
            return footprint_;
        }

        [[nodiscard]] WeightQuantization weightQuantization() const noexcept
        {
            return weight_quantization_;
        }

        [[nodiscard]] KvCacheCompression kvCacheCompression() const noexcept
        {
            return kv_cache_compression_;
        }

        /// The draft model the footprint includes, if the request selected one.
        [[nodiscard]] const std::optional<SpeculativeDecode>& speculativeDecode() const noexcept
        {
            return speculative_decode_;
        }

        /// The image weights the footprint includes, if the request selected them.
        [[nodiscard]] const std::optional<std::filesystem::path>& imageWeights() const noexcept
        {
            return image_weights_;
        }

        /// The most positions of a prompt one picture takes, so how large a picture this deployment reads. Zero where it reads none.
        [[nodiscard]] dim_t largestImageTokens() const noexcept
        {
            return largest_image_tokens_;
        }

        /// Where the image weights wait between images. Nothing where the plan has none.
        [[nodiscard]] ImageWeightsPlacement imageWeightsPlacement() const noexcept
        {
            return image_weights_placement_;
        }

        /**
         * @brief Routed experts each layer holds in device memory, the rest in pinned host memory; empty for a model
         *        that holds every expert on the device (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F step 1).
         */
        [[nodiscard]] std::optional<dim_t> expertsOnDevice() const noexcept
        {
            return experts_on_device_;
        }

        /**
         * @brief The bytes of each allocation the load pins in host memory, in the order it makes them: the weights and
         *        state held there, then the staging the weights are read through. Empty for a model that keeps no weights there.
         */
        [[nodiscard]] std::span<const std::size_t> pinnedHostBlocks() const noexcept
        {
            return pinned_host_blocks_;
        }

        /// The bytes of pinnedHostBlocks() together.
        [[nodiscard]] std::size_t pinnedHostBytes() const noexcept
        {
            return std::reduce( pinned_host_blocks_.begin(), pinned_host_blocks_.end(), std::size_t{ 0 } );
        }

        /**
         * @brief This plan, its context stopped by what a family's own planner found after the search.
         *
         * @param limit What stopped it.
         */
        [[nodiscard]] Plan withContextLimitedBy( ContextLimit limit ) const
        {
            Plan plan = *this;
            plan.context_limit_ = limit;

            return plan;
        }

        /// This plan, reading pictures of up to @p tokens positions, which its footprint was priced with.
        [[nodiscard]] Plan withLargestImageTokens( dim_t tokens ) const
        {
            Plan plan = *this;
            plan.largest_image_tokens_ = tokens;

            return plan;
        }

        /// This plan, its image weights waiting at @p placement, which its footprint was priced with.
        [[nodiscard]] Plan withImageWeightsPlacement( ImageWeightsPlacement placement ) const
        {
            Plan plan = *this;
            plan.image_weights_placement_ = placement;

            return plan;
        }

        /// This plan, its load pinning @p blocks in host memory (pinnedHostBlocks).
        [[nodiscard]] Plan withPinnedHostBlocks( std::vector<std::size_t> blocks ) const
        {
            Plan plan = *this;
            plan.pinned_host_blocks_ = std::move( blocks );

            return plan;
        }

        /**
         * @brief This plan with @p count experts a layer on the device, which its family priced at @p footprint
         *        from the memory this plan left.
         *
         * @param count              The experts a layer.
         * @param footprint          What the build then allocates.
         * @param pinned_host_blocks What its load then pins (pinnedHostBlocks).
         */
        [[nodiscard]] Plan withExpertsOnDevice( dim_t count, const MemoryStats& footprint,
            std::vector<std::size_t> pinned_host_blocks ) const
        {
            Plan plan = *this;
            plan.experts_on_device_ = count;
            plan.footprint_ = footprint;
            plan.pinned_host_blocks_ = std::move( pinned_host_blocks );

            return plan;
        }

        /// The package facts pricing read: architecture and geometry. The name is not one of them.
        [[nodiscard]] const WeightsMetadata& pricedFor() const noexcept
        {
            return priced_for_;
        }

        /// The weight format the priced package stored; empty for reference weights.
        [[nodiscard]] const std::string& pricedStoredQuantization() const noexcept
        {
            return priced_stored_quantization_;
        }

        /**
         * @brief The family's model config this plan loads with.
         */
        template<typename TConfig>
        [[nodiscard]] TConfig modelConfig() const
        {
            TConfig config( context_length_ );
            config.withWeightQuantization( weight_quantization_ )
                .withKvCacheCompression( kv_cache_compression_ );

            return config;
        }

        /**
         * @brief The build context this plan builds with: its context length, chunk, block of score rows and
         *        the granularity it was priced at.
         */
        [[nodiscard]] BuildContext buildContext() const
        {
            return BuildContext( shape_t{ 1, context_length_ }, RuntimeMode::Inference, false )
                .withAllocationGranularity( reading_.allocation_granularity )
                .withPrefillSize( prefill_.chunk_rows )
                .withPrefillScoreRows( prefill_.score_rows );
        }

        /**
         * @brief Refuse a package this plan was not priced for, naming both.
         *
         * Two packages with the same architecture, geometry and stored format price identically, so a plan
         * is valid for either; a model name is not a fact pricing read.
         */
        void requirePricedFor(
            std::string_view caller, std::string_view weights_path,
            const WeightsMetadata& metadata, std::string_view stored_quantization ) const
        {
            if ( pricingFacts( metadata ) != pricingFacts( priced_for_ )
                || stored_quantization != priced_stored_quantization_ )
            {
                throw std::invalid_argument( std::format(
                    "{}: this plan was priced for {} '{}' stored as '{}', and '{}' holds {} '{}' stored as '{}'",
                    caller,
                    priced_for_.architecture, priced_for_.model_name, storedName( priced_stored_quantization_ ),
                    weights_path,
                    metadata.architecture, metadata.model_name, storedName( stored_quantization ) ) );
            }
        }

        static std::string_view nameOf( ContextLimit limit ) noexcept
        {
            switch ( limit )
            {
                case ContextLimit::FixedByCaller: return "FixedByCaller";
                case ContextLimit::TrainedMaximum: return "TrainedMaximum";
                case ContextLimit::FullPrefillChunk: return "FullPrefillChunk";
                case ContextLimit::DeviceMemory: return "DeviceMemory";
                case ContextLimit::HostMemory: return "HostMemory";
            }

            return "Unknown";
        }

        static std::string_view nameOf( PrefillChunkLimit limit ) noexcept
        {
            switch ( limit )
            {
                case PrefillChunkLimit::LargestTheContextPermits: return "LargestTheContextPermits";
                case PrefillChunkLimit::DeviceMemory: return "DeviceMemory";
            }

            return "Unknown";
        }

    private:

        static std::string pricingFacts( WeightsMetadata metadata )
        {
            metadata.model_name.clear();

            return toMetadataJSON( metadata );
        }

        static std::string_view storedName( std::string_view stored_quantization ) noexcept
        {
            return stored_quantization.empty() ? std::string_view{ "none" } : stored_quantization;
        }

        DeviceReading reading_;
        dim_t context_length_;
        ContextLimit context_limit_;
        PrefillChunking prefill_;
        MemoryStats footprint_;
        WeightQuantization weight_quantization_;
        KvCacheCompression kv_cache_compression_;
        WeightsMetadata priced_for_;
        std::string priced_stored_quantization_;
        std::optional<SpeculativeDecode> speculative_decode_;
        std::optional<std::filesystem::path> image_weights_;
        dim_t largest_image_tokens_{ 0 };
        ImageWeightsPlacement image_weights_placement_{ ImageWeightsPlacement::Device };
        std::optional<dim_t> experts_on_device_;
        std::vector<std::size_t> pinned_host_blocks_;
    };
}
