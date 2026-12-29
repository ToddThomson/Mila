/**
 * @file ILanguageModel.ixx
 * @brief A loaded language model with its device and precision erased: what a program calls on any model.
 *
 * See Specifications/Deployment/ModelHandle.md 10.7.
 */

export module Dnn.ILanguageModel;

import std;
import Dnn.Component;
import Dnn.DecodedImage;
import Dnn.GenerateParams;
import Dnn.GenerateResult;
export import Dnn.ModelState;
export import Dnn.PreparedImage;
import Dnn.RuntimeMode;
import Dnn.TensorDataType;
import Compute.DeviceId;
import Compute.DispatchTime;
import Compute.Observation;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief The language model behind a handle, whatever its family, device and precision.
     *
     * LanguageModel<TDeviceType, TPrecision> implements it; a program that needs the typed model and its components
     * casts to that type. Each call here is one virtual call: generate runs a whole reply, so nothing here sits
     * between a token and the network.
     */
    export class ILanguageModel
    {
    public:

        virtual ~ILanguageModel() = default;

        /**
         * @brief Generate tokens from a prompt, streaming each through on_token (LanguageModel::generate).
         */
        [[nodiscard]] virtual GenerateResult generate(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params = {},
            std::stop_token stop = {} ) = 0;

        /// Whether the model reads a prompt's images (GenerateParams::images), which is decided when it is loaded.
        [[nodiscard]] virtual bool readsImages() const noexcept = 0;

        /**
         * @brief A picture as this model reads it: resized its own way and cut into its patches, one a position of the prompt.
         *
         * @throws std::logic_error On a model that reads no images.
         */
        [[nodiscard]] virtual PreparedImage prepareImage( const DecodedImage& image ) const = 0;

        /// Watch activations through matching components on matching passes; returns how many matched.
        virtual std::size_t observe(
            std::string_view pattern, ComputePassMask passes, ActivationObserver sink ) = 0;

        /// Detach every observer.
        virtual void stopObserving() = 0;

        /// Every observable component path.
        [[nodiscard]] virtual std::vector<std::string> componentPaths() const = 0;

        /// Write the live weights as a safetensors weights file that loads by the same path.
        virtual void save( const std::filesystem::path& path ) const = 0;

        /// The scheme name save records for these weights, e.g. "per_group_fp4_64".
        [[nodiscard]] virtual std::string weightQuantizationScheme() const = 0;

        /// Seed the sampler for reproducible generation: once, before a run.
        virtual void seedSampler( std::uint64_t seed ) = 0;

        /**
         * @brief Copy the conversation the model holds into `state`, so another can use the model and this one go on
         *        later as if it had never stopped (Specifications/Apps/Assistant/AssistantMasterSession.md 8.2).
         *
         * Between generations. Reuses the state's host memory where it fits; complete when it returns. The model
         * keeps its caches as they were, and keeps no saved position for a rewind: that moved into the state.
         *
         * @throws std::logic_error On a model whose family has no saved state.
         */
        virtual void saveState( ModelState& state ) = 0;

        /**
         * @brief Go on with the conversation `state` holds, as if nothing had run since it was saved.
         *
         * Between generations. The state is spent afterwards, keeping its host memory for the next save of the same
         * conversation; complete when it returns.
         *
         * @throws std::invalid_argument For a state this model did not save.
         * @throws std::logic_error      For a spent state, or one never saved.
         */
        virtual void restoreState( ModelState& state ) = 0;

        /// Replay each generated token's forward pass from one recording, or run it call by call.
        virtual void setDecodeReplay( bool enabled ) = 0;

        [[nodiscard]] virtual bool isDecodeReplayed() const noexcept = 0;

        /// Time each GPU dispatch by kernel from now; turning it on starts afresh. Slower; values unchanged.
        virtual void setDispatchProfiling( bool enabled ) = 0;

        /// Each kernel's GPU time while dispatch profiling was on, longest first; empty where the device times nothing.
        [[nodiscard]] virtual std::vector<Compute::DispatchTime> dispatchProfile() const = 0;

        /// The device the model runs on; with a split model, the one holding its input.
        [[nodiscard]] virtual DeviceId getDeviceId() const noexcept = 0;

        /// The precision its activations are computed in.
        [[nodiscard]] virtual TensorDataType getPrecision() const noexcept = 0;

        [[nodiscard]] virtual RuntimeMode getRuntimeMode() const noexcept = 0;

        /// What the model holds now, category by category.
        [[nodiscard]] virtual MemoryStats getMemoryStats() const = 0;

        /// A summary of the model's configuration, for a developer's log.
        [[nodiscard]] virtual std::string toString() const = 0;

    protected:

        ILanguageModel() = default;
        ILanguageModel( const ILanguageModel& ) = default;
        ILanguageModel& operator=( const ILanguageModel& ) = default;
        ILanguageModel( ILanguageModel&& ) = default;
        ILanguageModel& operator=( ILanguageModel&& ) = default;
    };
}
