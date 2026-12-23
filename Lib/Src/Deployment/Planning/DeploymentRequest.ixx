/**
 * @file DeploymentRequest.ixx
 * @brief What a caller asks the deployment planner for, the same on every surface.
 *
 * Each plannable value is either fixed or left to the planner. See Specifications/Deployment.md section 3.3.
 */

export module Deployment.DeploymentRequest;

import std;
export import Dnn.LanguageModelConfig;
export import Deployment.SpeculativeDecode;
export import Deployment.AllowedDevices;
export import Deployment.PinnableHostMemory;
import Dnn.TensorTypes;
import Compute.DeviceId;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    /**
     * @brief A deployment request: the context length fixed or automatic, the allowed devices, and the headroom.
     *
     * The weight format and KV-cache compression are inherited from LanguageModelConfig and are always the
     * caller's; the planner never chooses them (Deployment.md 12.1), as is a draft model. A request that names no
     * weight format takes the one the weights are stored in (12.6). The
     * context length is automatic until withContextLength() fixes it. The library default is every plannable value automatic
     * and zero headroom (12.6).
     */
    export struct DeploymentRequest : LanguageModelConfig<DeploymentRequest>
    {
        /// The grid the planner searches automatic context lengths on, and the smallest it will choose.
        static constexpr dim_t kContextStep = 1024;

        DeploymentRequest() = default;

        /**
         * @brief The same deployment a family's model config describes, with its context length fixed.
         */
        template<typename TConfig>
        static DeploymentRequest fromModelConfig( const LanguageModelConfig<TConfig>& config )
        {
            DeploymentRequest request;
            request.withWeightQuantization( config.getWeightQuantization() )
                .withKvCacheCompression( config.getKvCacheCompression() );

            if ( config.getContextLength() > 0 )
                request.withContextLength( config.getContextLength() );

            return request;
        }

        /**
         * @brief Leave the context length to the planner, between a floor and a ceiling.
         *
         * @param floor   The shortest context the caller accepts. Nothing fitting at or above it is a
         *                refusal.
         * @param ceiling The longest context worth considering; the model's trained maximum caps it
         *                anyway. Zero means that maximum.
         * @throws std::invalid_argument when the floor is below one grid step or above a nonzero ceiling.
         */
        DeploymentRequest& withAutomaticContextLength( dim_t floor = kContextStep, dim_t ceiling = 0 )
        {
            if ( floor < kContextStep || ( ceiling != 0 && floor > ceiling ) )
            {
                throw std::invalid_argument( std::format(
                    "DeploymentRequest: automatic context floor {} must be at least {} and not above the ceiling {}",
                    floor, kContextStep, ceiling ) );
            }

            context_length_ = 0;
            context_floor_ = floor;
            context_ceiling_ = ceiling;

            return *this;
        }

        /**
         * @brief Bytes to leave free on the device: what another process or a display needs, which only the
         *        caller knows.
         */
        DeploymentRequest& withHeadroom( std::size_t bytes )
        {
            headroom_bytes_ = bytes;

            return *this;
        }

        /**
         * @brief Plan against the device's whole memory rather than what is free now.
         *
         * What a listing asks: whether a model runs on this card at all, so that a model already loaded does not
         * count against the others (Deployment.md 8.1). A plan made this way says what fits an empty card, and a
         * load still plans against free memory.
         */
        DeploymentRequest& withWholeDeviceMemory()
        {
            whole_device_memory_ = true;

            return *this;
        }

        /**
         * @brief The devices the planner may choose among (Deployment.md 12.8); unset allows every device.
         *
         * One DeviceId is the set of one. The planner chooses the device; a name that matches no present device
         * is refused, never replaced.
         */
        DeploymentRequest& withAllowedDevices( AllowedDevices devices )
        {
            allowed_devices_ = std::move( devices );

            return *this;
        }

        /**
         * @brief Decode with a draft model, built beside the model and priced with it (Deployment.md 2.1).
         *
         * @param draft_model  The draft model's weights file, one made for this model.
         * @param draft_tokens Tokens it proposes a round, 1 to SpeculativeDecode::kMaximumDraftTokens. The best
         *                     number depends on the text: more where the model's next tokens are easy to guess.
         * @throws std::invalid_argument when draft_tokens is out of range.
         */
        DeploymentRequest& withSpeculativeDecode( const std::filesystem::path& draft_model, dim_t draft_tokens )
        {
            SpeculativeDecode selection{ draft_model, draft_tokens };
            selection.validate();

            speculative_decode_ = selection;

            return *this;
        }

        /**
         * @brief Host memory an earlier plan found the system to pin, so this one need not try it again.
         *
         * The reading is a trial of seconds (DeviceReading::withPinnableHostMemory). A caller pricing one model several
         * ways passes the first plan's to the next: plan.reading().pinnable_host. A plan reads for itself when what it
         * is given does not settle its need, and before it refuses. One kept from an earlier run may no longer hold:
         * a load planned on it can then fail to allocate, and the caller plans again without it.
         */
        DeploymentRequest& withPinnableHostMemory( const PinnableHostMemory& found )
        {
            pinnable_host_ = found;

            return *this;
        }

        /// Zero bytes when the caller has not read it.
        [[nodiscard]] const PinnableHostMemory& getPinnableHostMemory() const noexcept
        {
            return pinnable_host_;
        }

        /// The draft model selected, if any.
        [[nodiscard]] const std::optional<SpeculativeDecode>& getSpeculativeDecode() const noexcept
        {
            return speculative_decode_;
        }

        [[nodiscard]] bool isContextLengthAutomatic() const noexcept
        {
            return context_length_ == 0;
        }

        [[nodiscard]] dim_t getContextFloor() const noexcept
        {
            return context_floor_;
        }

        /// Zero when the model's trained maximum is the ceiling.
        [[nodiscard]] dim_t getContextCeiling() const noexcept
        {
            return context_ceiling_;
        }

        [[nodiscard]] std::size_t getHeadroom() const noexcept
        {
            return headroom_bytes_;
        }

        [[nodiscard]] bool plansAgainstWholeDeviceMemory() const noexcept
        {
            return whole_device_memory_;
        }

        /**
         * @brief This request with the weight format settled: the one it names, or the one the weights are stored in.
         *
         * A request that names no format loads the package's own (Deployment.md 12.6). A format it does name is
         * checked against the stored one by the load, which owns the quantize-on-load rules.
         *
         * @param stored_scheme The scheme the weights header records; empty for reference weights.
         * @throws std::runtime_error when the weights record a scheme this build does not know.
         */
        [[nodiscard]] DeploymentRequest resolveWeightQuantization( std::string_view stored_scheme ) const
        {
            DeploymentRequest resolved = *this;

            if ( isWeightQuantizationNamed() )
                return resolved;

            const std::optional<WeightQuantization> stored = parseWeightQuantization( stored_scheme );

            if ( !stored )
            {
                throw std::runtime_error( std::format(
                    "DeploymentRequest: the weights are stored as '{}', which this build of Mila does not read",
                    stored_scheme ) );
            }

            resolved.withWeightQuantization( *stored );

            return resolved;
        }

        [[nodiscard]] const AllowedDevices& getAllowedDevices() const noexcept
        {
            return allowed_devices_;
        }

        std::string toString() const
        {
            std::string result = "DeploymentRequest:\n";
            result += baseToString();
            result += std::format( "  context:             {}\n", isContextLengthAutomatic()
                ? std::format( "automatic, {} to {}", context_floor_,
                    context_ceiling_ == 0 ? std::string( "trained maximum" ) : std::to_string( context_ceiling_ ) )
                : std::to_string( context_length_ ) );
            result += std::format( "  allowed_devices:     {}\n", allowed_devices_.toString() );
            result += std::format( "  headroom_bytes:      {}\n", headroom_bytes_ );

            if ( speculative_decode_ )
            {
                result += std::format( "  speculative_decode:  {} tokens a round from '{}'\n",
                    speculative_decode_->draft_tokens, speculative_decode_->draft_model.string() );
            }

            return result;
        }

    private:

        dim_t context_floor_{ kContextStep };
        dim_t context_ceiling_{ 0 };
        std::size_t headroom_bytes_{ 0 };
        PinnableHostMemory pinnable_host_{};
        bool whole_device_memory_{ false };
        AllowedDevices allowed_devices_;
        std::optional<SpeculativeDecode> speculative_decode_;
    };
}
