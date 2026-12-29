/**
 * @file IExecutionContext.ixx
 * @brief Minimal type-erased execution context interface.
 */

export module Compute.IExecutionContext;

import std;
import Compute.DeviceId;
import Compute.Observation;
import Compute.IDecodeRecording;
import Compute.DispatchTime;
import Compute.RotaryPosition;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief Type-erased execution context interface.
     *
     * Provides a minimal virtual interface for execution contexts. Specializations
     * (CPU, CUDA, Metal, ROCm) inherit from this to enable polymorphic usage when
     * the device type is not known at compile time.
     *
     * For performance-critical code where the device type is known statically,
     * use the templated ExecutionContext<TDeviceType> directly or cast_context<>() to avoid
     * runtime overhead.
     */
    export class IExecutionContext
    {
    public:
        virtual ~IExecutionContext() = default;

        /**
         * @brief Get the device identifier.
         *
         * @return DeviceId Device identifier (type + index).
         */
        [[nodiscard]] virtual DeviceId getDeviceId() const noexcept = 0;

        /**
         * @brief Synchronize all pending operations.
         *
         * Blocks until all operations submitted to this context complete.
         * For CPU contexts, this is typically a no-op.
         */
        virtual void synchronize() = 0;

        /**
         * @brief Reserve the forward scratch buffer at its final size.
         *
         * A network calls this at the end of its build with the largest scratch request any
         * of its operations makes, which its footprint reports. A larger request afterwards is
         * a prediction defect, and throws instead of growing. A context that never reserves
         * grows on demand, which is what a component built on its own gets. A no-op for
         * contexts that allocate no scratch.
         */
        virtual void reserveScratch( [[maybe_unused]] std::size_t bytes )
        {
        }

        /**
         * @brief Device bytes this context holds for itself from its construction, whatever runs on it.
         *
         * A network adds these once to the memory it requires and to the memory it reports, beside its components'. The
         * forward scratch is not in them: reserveScratch() sizes it. Zero for contexts that hold none.
         *
         * @param granularity The device's allocation granularity, which rounds each allocation; zero rounds nothing.
         */
        [[nodiscard]] virtual std::size_t getHeldDeviceBytes( [[maybe_unused]] std::size_t granularity ) const noexcept
        {
            return 0;
        }

        /**
         * @brief Free the device buffer a load staged full-precision weights through.
         *
         * A load that fits full-precision weights on the device stages each tensor through
         * one buffer, which is needed only until the last tensor has landed. The model load
         * calls this when it returns, so the buffer is not held for the model's lifetime.
         * Safe to call when nothing was staged; a no-op for contexts that stage nothing.
         */
        virtual void releaseLoadStaging() noexcept
        {
        }

        /**
         * @brief Enqueue the position the next decode step runs at.
         *
         * A network calls this at the start of every decode step, before any of the step's
         * work, and a decode op reads the position from the context rather than from its own
         * arguments (DecodeGraph.md section 4.1). A no-op for contexts whose ops take the
         * position as an argument.
         */
        virtual void setDecodePosition( [[maybe_unused]] dim_t position )
        {
        }

        /**
         * @brief Set how far each row of the next prefill chunk attends.
         *
         * `bounds[i]` is the last key position row `position_offset + i` reads, so a row whose bound lies past it
         * also attends later keys of its own chunk: an image's tokens attend each other in both directions
         * (Gemma4Modality.md 5.4). A network sets them before such a chunk and clears them after it; an attention
         * op asks for the bounds of its own chunk. Empty bounds are causal attention.
         *
         * @throws std::logic_error For non-empty bounds on a context whose attention reads none.
         */
        virtual void setPrefillKeyBounds( [[maybe_unused]] dim_t position_offset, std::span<const dim_t> bounds )
        {
            if ( !bounds.empty() )
            {
                throw std::logic_error( "IExecutionContext: this context's attention reads no prefill key bounds" );
            }
        }

        /// Return the next prefill to causal attention. Safe when no bounds are set.
        virtual void clearPrefillKeyBounds() noexcept
        {
        }

        /**
         * @brief Give every cache row a rotary position of its own from here on, for prompts that hold images.
         *
         * A network that reads images calls it once in its build. Until setRotaryPositions() says otherwise each row's
         * position is the row, as without it.
         *
         * @param rows         The most rows whose positions may be set: the context length.
         * @param row_pairs    Channel pairs of a head that turn by an image's row.
         * @param column_pairs Channel pairs that turn by its column; the rest turn by time.
         * @throws std::logic_error On a context whose rotary embedding takes a row's position from the row alone.
         */
        virtual void reserveRotaryPositions( [[maybe_unused]] dim_t rows, [[maybe_unused]] dim_t row_pairs,
            [[maybe_unused]] dim_t column_pairs )
        {
            throw std::logic_error( "IExecutionContext: this context's rotary embedding takes no positions" );
        }

        /// Device bytes reserveRotaryPositions( rows, ... ) allocates; zero where it is refused.
        [[nodiscard]] virtual std::size_t rotaryPositionBytes( [[maybe_unused]] dim_t rows,
            [[maybe_unused]] std::size_t granularity ) const noexcept
        {
            return 0;
        }

        /**
         * @brief Enqueue the rotary positions every later pass reads, until they are set again.
         *
         * They belong to a conversation, not to a pass: a decode step reads them from device memory, so a recorded step
         * replays under whichever are set.
         *
         * @param positions The positions of rows [0, positions.size()): up to the end of the last image.
         * @param shift     What each later row adds to its own index: zero or less, since an image's tokens take more
         *                  rows than positions.
         * @throws std::logic_error For positions on a context that reserved none.
         */
        virtual void setRotaryPositions( std::span<const RotaryPosition> positions, dim_t shift )
        {
            if ( !positions.empty() || shift != 0 )
                throw std::logic_error( "IExecutionContext: rotary positions were set and none were reserved" );
        }

        /**
         * @brief Time each dispatch on the GPU, by kernel, from now until it is turned off; turning it on starts afresh.
         *
         * For profiling only: it is slower, and the values are unchanged. A no-op for contexts whose kernels a trace
         * already times one by one, as CUDA's are under Nsight Systems.
         */
        virtual void setDispatchProfiling( [[maybe_unused]] bool enabled )
        {
        }

        /// Each kernel's GPU time over the work finished while profiling was on, longest first; empty where nothing is timed.
        [[nodiscard]] virtual std::vector<DispatchTime> dispatchProfile() const
        {
            return {};
        }

        /**
         * @brief A recording of launches on this context, for a network to record its decode step into.
         *
         * @return Null for a context that cannot record, whose networks decode by calling every step.
         */
        [[nodiscard]] virtual std::unique_ptr<IDecodeRecording> createDecodeRecording()
        {
            return nullptr;
        }

        /**
         * @brief Install the observer components publish their activations to.
         *
         * The context is the transport because it is already shared parent to child across a
         * whole model tree, so an observer installed here reaches every component without
         * further plumbing. Pass an empty function to detach.
         *
         * ONE CONTEXT, ONE MODEL TREE. Every transformer creates its own context from a
         * DeviceId and no constructor accepts an existing one, so an observer installed here
         * sees exactly one model. A future overload that accepted a context -- a shared CUDA
         * stream across two models is a reasonable thing to want -- would make this a
         * cross-model observation leak, so the contract must hold or this must change with it.
         *
         * Not virtual and stored here rather than per backend: the behaviour is identical for
         * every device.
         */
        void setActivationObserver( ActivationObserver observer )
        {
            activation_observer_ = std::move( observer );
        }

        [[nodiscard]] const ActivationObserver& getActivationObserver() const noexcept
        {
            return activation_observer_;
        }

        [[nodiscard]] bool hasActivationObserver() const noexcept
        {
            return static_cast<bool>( activation_observer_ );
        }

    protected:
        IExecutionContext() = default;

    private:
        ActivationObserver activation_observer_{};
    };
}