/**
 * @file CausalConv1d.ixx
 * @brief Depthwise causal 1-D convolution over the sequence axis.
 *
 * One length-K filter per channel, no cross-channel mixing:
 *
 *   out[b, t, c] = bias[c] + sum(i = 0 .. K-1) weight[c, i] * x[b, t - (K-1-i) * D, c]
 *
 * for dilation D, 1 unless configured.
 * The first component in the tree that carries a convolution, and the first whose memory
 * is a rolling window rather than a growing cache. Qwen 3.8's Gated DeltaNet layers run it
 * over the 10240-wide fused q/k/v stream with K = 4 (`linear_conv_kernel_dim`).
 *
 * PREFILL AND DECODE, like the attention components -- and for the same reason. A causal
 * convolution needs the (K-1) * D positions to its left, which during decode are in the past
 * rather than in the input. `prefill` convolves a chunk; `decode` convolves one token
 * against the retained rows. Both refresh the state afterwards, so chunked prefill
 * composes: chunk N+1 sees chunk N's tail exactly as if the sequence had arrived whole.
 *
 * NO ACTIVATION. The reference fuses SiLU into its convolution kernel; this component does
 * not, because the tree already has an elementwise activation and fusing them would need a
 * second operation type for a saving that has not been measured. The block composes the
 * two, matching how AttentionOutputGate composes rather than fuses.
 *
 * Inference-only: no backward. Training the DeltaNet layers is not in scope, and a
 * backward that exists but has never been exercised is worse than one that does not.
 */

export module Dnn.Components.CausalConv1d;

import std;
export import Dnn.Components.CausalConv1dConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.MemoryResource;
import Compute.CpuMemoryResource;
import Compute.Observation;
import Serialization.ModelArchive;
import Serialization.Metadata;
import Serialization.Mode;
import Serialization.Tensor;
import Serialization.SafeTensors;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class CausalConv1d : public Component<TDeviceType, TPrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;

        explicit CausalConv1d( const std::string& name, const CausalConv1dConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "CausalConv1d: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~CausalConv1d() override = default;

        /**
         * @brief Convolve a chunk starting at @p position_offset.
         *
         * At offset 0 the sequence starts here and the left context is zero; past that the
         * retained rows supply it. Refreshes the state on the way out.
         */
        TensorType& prefill( const TensorType& input, dim_t position_offset )
        {
            // A chunk shorter than the window leaves some of its rows as they were: a new sequence's are zero.
            if ( position_offset == 0 )
            {
                resetState();
            }

            auto& output = run( input, position_offset > 0, true );

            this->publish( ComputePass::Prefill, "output", output );

            return output;
        }

        /**
         * @brief Convolve one token against the retained rows.
         *
         * @p position is unused: unlike RoPE the convolution has no absolute notion of
         * where it is, only of the retained rows behind it. It is in the signature so the call
         * site reads like every other decode step, and so a caller cannot pass the two
         * paths different notions of position.
         */
        TensorType& decode( const TensorType& input, dim_t /*position*/ )
        {
            auto& output = run( input, /*use_state*/ true, true );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /**
         * @brief Convolve several tokens that may yet be rejected (Gemma4Mtp.md 4.7): each row a decode()'s, the
         *        retained rows left as they were and the input kept for advanceState().
         *
         * @param input [1, T, C], T up to the decode tokens the component was built for.
         */
        TensorType& decodeTokens( const TensorType& input, dim_t /*position*/ )
        {
            requireKeptRows( input.shape(), "decodeTokens" );

            auto& output = run( input, /*use_state*/ true, false );

            auto kept = kept_input_->view( input.shape() );
            copy( input, kept, this->getExecutionContext() );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /// Advance the retained rows over the first @p tokens of the last decodeTokens(), the ones that stay. The
        /// caller knows how many it was given: a replayed pass leaves nothing on the host.
        void advanceState( dim_t tokens )
        {
            const shape_t kept_shape{ 1, tokens, config_.getChannels() };

            requireKeptRows( kept_shape, "advanceState" );

            operation_->updateState( kept_input_->view( kept_shape ), *state_ );
        }

        /// Drop the retained rows. The next prefill starts a fresh sequence.
        void resetState()
        {
            if ( state_ )
            {
                zero( *state_, this->getExecutionContext() );
            }

            state_primed_ = false;
        }

        /**
         * @brief Where a snapshot of the retained rows lives: host memory, FP32, [B, (K-1) * D, C].
         *
         * FP32 REGARDLESS OF TPrecision, and still exact. BF16 is not a CPU storage type
         * here, so a same-type host snapshot is not expressible; widening to FP32 is lossless
         * because BF16 is a truncated FP32, and narrowing back returns the identical value
         * because it is one the format holds. The cost is twice the bytes on a window of
         * `(kernel_width - 1) * dilation` rows, which is the small half of anything that carries one.
         * Pinned on CUDA, so a copy does not hold the caller.
         */
        using StateSnapshot = Tensor<TensorDataType::FP32, HostReadableStagingMemoryResource<TDeviceType>>;

        /// A snapshot sized for the built geometry. Allocates; hold it and reuse it.
        StateSnapshot makeStateSnapshot() const
        {
            requireBuilt( "makeStateSnapshot" );

            return StateSnapshot( this->hostReadableStagingDeviceId(), state_->shape(),
                this->getName() + ".state_snapshot" );
        }

        /**
         * @brief Copy the retained rows out, ordered on the component's stream: the host may read or free
         *        @p destination once the stream synchronizes.
         *
         * REFUSES AN UNPRIMED WINDOW, and that refusal is the whole reason the primed flag
         * does not need to appear in the snapshot. The rows are meaningless before a chunk
         * has been seen -- they are zeros standing for a left context that never existed --
         * so a snapshot taken then would restore into a component that believes it has
         * history and convolves against nothing. Rather than carry a flag alongside every
         * snapshot for a case that is always a caller error, a snapshot is only obtainable
         * when it means something, and restoring one always primes.
         */
        void snapshotState( StateSnapshot& destination ) const
        {
            requireBuilt( "snapshotState" );
            requireMatchingShape( destination, "snapshotState" );

            if ( !state_primed_ )
            {
                throw std::logic_error( std::format(
                    "CausalConv1d '{}': snapshotState before any chunk was seen -- the "
                    "retained rows stand for a left context that does not exist yet",
                    this->getName() ) );
            }

            copy( *state_, destination, this->getExecutionContext() );
        }

        /// Replace the retained rows, and with them the fact that there ARE retained rows. Ordered on the stream:
        /// @p source is the copy's until it synchronizes.
        void restoreState( const StateSnapshot& source )
        {
            requireBuilt( "restoreState" );
            requireMatchingShape( source, "restoreState" );

            copy( source, *state_, this->getExecutionContext() );

            state_primed_ = true;
        }

        std::vector<std::string> getParameterNames() const override
        {
            if ( config_.hasBias() )
            {
                return { "weight", "bias" };
            }

            return { "weight" };
        }

        std::vector<ITensor*> getParameters() const override
        {
            std::vector<ITensor*> parameters;

            if ( weight_ )
            {
                parameters.push_back( weight_.get() );
            }

            if ( bias_ )
            {
                parameters.push_back( bias_.get() );
            }

            return parameters;
        }

        std::vector<ITensor*> getGradients() const override
        {
            return {};
        }

        dim_t parameterCount() const override
        {
            dim_t count = 0;

            if ( weight_ )
            {
                count += weight_->size();
            }

            if ( bias_ )
            {
                count += bias_->size();
            }

            return count;
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( name == "weight" )
            {
                this->loadParameterFromBlob( "weight", blob, *weight_, weight_->shape() );
            }
            else if ( name == "bias" )
            {
                if ( !config_.hasBias() )
                {
                    throw std::runtime_error(
                        std::format( "Component '{}' was configured without bias", this->getName() ) );
                }

                this->loadParameterFromBlob( "bias", blob, *bias_, bias_->shape() );
            }
            else
            {
                ComponentBase::loadParameter( name, blob );
            }
        }

        void saveFlatTensors(
            Serialization::SafeTensorsWriter& writer,
            const std::string& prefix,
            Serialization::TensorSavePass pass ) const override
        {
            if ( weight_ )
            {
                this->saveParameterToWriter( writer, prefix + ".weight", *weight_, pass );
            }

            if ( bias_ )
            {
                this->saveParameterToWriter( writer, prefix + ".bias", *bias_, pass );
            }
        }

        void save_( ModelArchive& archive, SerializationMode /*mode*/ ) const override
        {
            SerializationMetadata meta;
            meta.set( "type", "CausalConv1d" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() )
                .set( "channels", static_cast<std::int64_t>( config_.getChannels() ) )
                .set( "kernel_width", static_cast<std::int64_t>( config_.getKernelWidth() ) )
                .set( "dilation", static_cast<std::int64_t>( config_.getDilation() ) )
                .set( "has_bias", config_.hasBias() );

            archive.writeMetadata( "meta.json", meta );

            for ( const auto& parameter_name : getParameterNames() )
            {
                if ( parameter_name == "weight" && weight_ )
                {
                    this->saveParameterToArchive( archive, parameter_name, *weight_ );
                }
                else if ( parameter_name == "bias" && bias_ )
                {
                    this->saveParameterToArchive( archive, parameter_name, *bias_ );
                }
            }
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        /**
         * @brief Install a shared output slot (activation pooling). Before build().
         */
        void installSharedOutput( std::shared_ptr<TensorType> output )
        {
            if ( this->isBuilt() )
                throw std::logic_error( std::format(
                    "CausalConv1d '{}': installSharedOutput must be called before build()",
                    this->getName() ) );

            output_ = std::move( output );
            output_installed_ = true;
        }

        const ComponentType getType() const override
        {
            return ComponentType::CausalConv1d;
        }

        std::vector<const ITensor*> getOutputs() const override
        {
            if ( output_ == nullptr )
            {
                return {};
            }

            return { output_.get() };
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            if ( weight_ )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_ );
            }

            if ( bias_ )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *bias_ );
            }

            if ( state_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *state_ );
            }

            if ( kept_input_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *kept_input_ );
            }

            if ( output_ && !output_installed_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *output_ );
            }

            return stats;
        }

        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            MemoryStats stats;

            const std::size_t granularity = context.getAllocationGranularity();

            if ( !weight_ )
            {
                stats.device_parameter_bytes += context.occupiedParameterBytes(
                    storageBytes<TPrecision>( config_.getChannels() * config_.getKernelWidth() ) );

                if ( config_.hasBias() )
                {
                    stats.device_parameter_bytes +=
                        context.occupiedParameterBytes( storageBytes<TPrecision>( config_.getChannels() ) );
                }
            }

            // The rolling window: batch * (K-1) * D * channels, independent of context length.
            // That independence is the whole point of the recurrence it serves.
            if ( !state_ )
            {
                stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>(
                    input_shape[ 0 ] * config_.getStateRows() * config_.getChannels() ), granularity );
            }

            if ( context.getDecodeTokens() > 1 )
            {
                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TPrecision>( context.getDecodeTokens() * config_.getChannels() ), granularity );
            }

            if ( !output_installed_ && !context.hasInstalledOutput() )
            {
                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TPrecision>( elementCount( input_shape ) ), granularity );
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "CausalConv1d: " << this->getName() << std::endl;
            oss << "Device: " << deviceTypeToString( this->getDeviceType() ) << std::endl;
            oss << "Channels: " << config_.getChannels() << std::endl;
            oss << "Kernel width: " << config_.getKernelWidth()
                << ", dilation " << config_.getDilation()
                << " (retains " << config_.getStateRows() << " rows)" << std::endl;
            oss << "Has Bias: " << (config_.hasBias() ? "Yes" : "No") << std::endl;
            oss << "Parameter count: " << parameterCount() << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );

            if ( !operation_ )
            {
                throw std::runtime_error( "Failed to create CausalConv1d compute backend operation." );
            }
        }

        void onBuilding( const BuildContext& build_context ) override
        {
            const auto& input_shape = build_context.inputShape();

            validateInputShape( input_shape );

            auto device = this->getExecutionContext()->getDeviceId();
            const dim_t channels = config_.getChannels();
            const dim_t kernel_width = config_.getKernelWidth();

            if ( !weight_ )
            {
                weight_ = this->template makeParameter<TensorType>(
                    build_context, shape_t{ channels, kernel_width }, this->getName() + ".weight" );

                if ( config_.hasBias() )
                {
                    bias_ = this->template makeParameter<TensorType>(
                        build_context, shape_t{ channels }, this->getName() + ".bias" );
                }
            }

            if ( build_context.shouldInitializeParameters() )
            {
                // PyTorch's Conv1d default, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weight and bias alike. Each
                // channel is its own filter, so fan_in is the kernel width. A zero weight would make the layer
                // output nothing, and a built-but-unloaded network one whose convolutions are dead.
                const float bound = 1.0f / std::sqrt( static_cast<float>( kernel_width ) );

                fill_uniform( *weight_, -bound, bound, this->getExecutionContext() );

                if ( bias_ )
                {
                    fill_uniform( *bias_, -bound, bound, this->getExecutionContext() );
                }
            }

            operation_->setParameters( weight_.get(), bias_.get() );
            operation_->build( build_context );

            batch_ = input_shape[ 0 ];

            state_ = std::make_shared<TensorType>(
                device, shape_t{ batch_, config_.getStateRows(), channels }, this->getName() + ".state" );
            zero( *state_, this->getExecutionContext() );
            state_primed_ = false;

            kept_input_.reset();

            if ( build_context.getDecodeTokens() > 1 )
            {
                kept_input_ = std::make_shared<TensorType>(
                    device, shape_t{ 1, build_context.getDecodeTokens(), channels }, this->getName() + ".kept_input" );
            }

            if ( output_installed_ )
            {
                if ( !output_ || output_->size() < elementCount( input_shape ) )
                    throw std::invalid_argument( std::format(
                        "CausalConv1d '{}': installed shared output slot is smaller than the "
                        "build shape requires", this->getName() ) );
            }
            else
            {
                output_ = std::make_shared<TensorType>(
                    device, input_shape, this->getName() + ".output" );
            }

            output_view_.emplace( output_->view( input_shape ) );
        }

        void onTrainingModeChanging( TrainingMode /*training_mode*/ ) override
        {
            // Inference-only: no gradients to clear and no operation-side training state.
        }

    private:
        using OpType = typename OperationTraits<OperationType::CausalConv1dOp, TDeviceType, TPrecision>::type;

        CausalConv1dConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<TensorType> weight_{ nullptr };
        std::shared_ptr<TensorType> bias_{ nullptr };

        // The rolling window of the last (K-1) * D input rows, [B, (K-1) * D, C].
        std::shared_ptr<TensorType> state_{ nullptr };
        bool state_primed_{ false };
        dim_t batch_{ 0 };

        // The last decodeTokens()'s input, [1, decode tokens, C]; null where one token is decoded at a time.
        std::shared_ptr<TensorType> kept_input_{ nullptr };

        std::shared_ptr<TensorType> output_{ nullptr };
        bool output_installed_{ false };
        std::optional<TensorType> output_view_;

        void requireBuilt( const std::string& operation ) const
        {
            if ( !state_ )
            {
                throw std::runtime_error( std::format(
                    "CausalConv1d '{}': {} requires a built component -- there are no "
                    "retained rows until the geometry is known", this->getName(), operation ) );
            }
        }

        void requireMatchingShape( const StateSnapshot& snapshot,
            const std::string& operation ) const
        {
            if ( snapshot.shape() != state_->shape() )
            {
                throw std::invalid_argument( std::format(
                    "CausalConv1d '{}': {} was given a snapshot shaped for a different "
                    "geometry -- take it from makeStateSnapshot() on this component",
                    this->getName(), operation ) );
            }
        }

        void requireKeptRows( const shape_t& input_shape, const char* caller ) const
        {
            validateInputShape( input_shape );

            const dim_t capacity = kept_input_ ? kept_input_->shape()[ 1 ] : 0;

            if ( input_shape[ 0 ] != 1 || input_shape[ 1 ] < 1 || input_shape[ 1 ] > capacity )
            {
                throw std::invalid_argument( std::format(
                    "CausalConv1d '{}': {} of [{}, {}] tokens; one sequence of up to {}, the decode tokens it was built for",
                    this->getName(), caller, input_shape[ 0 ], input_shape[ 1 ], capacity ) );
            }
        }

        TensorType& run( const TensorType& input, bool use_state, bool advance_state )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "CausalConv1d::run: must be built before use." );
            }

            const auto& input_shape = input.shape();

            validateInputShape( input_shape );

            if ( input_shape[ 0 ] != batch_ )
            {
                throw std::invalid_argument( std::format(
                    "CausalConv1d '{}': batch {} does not match the built batch {}",
                    this->getName(), input_shape[ 0 ], batch_ ) );
            }

            if ( output_view_->shape() != input_shape )
            {
                output_view_.emplace( output_->view( input_shape ) );
            }

            // A caller asking for left context before any has been retained is asking for
            // the previous chunk of a sequence that never had one. Zeros would answer it
            // silently and wrongly, so refuse instead.
            if ( use_state && !state_primed_ )
            {
                throw std::logic_error( std::format(
                    "CausalConv1d '{}': continuation requested before any chunk was seen -- "
                    "call prefill() at position 0 first, or resetState() to start over",
                    this->getName() ) );
            }

            operation_->forward( input, use_state ? state_.get() : nullptr, *output_view_ );

            if ( advance_state )
            {
                operation_->updateState( input, *state_ );
                state_primed_ = true;
            }

            return *output_view_;
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.size() != 3 )
            {
                throw std::invalid_argument( std::format(
                    "CausalConv1d '{}': input must be rank 3 [B, T, C], got rank {}",
                    this->getName(), input_shape.size() ) );
            }

            if ( input_shape[ 2 ] != config_.getChannels() )
            {
                throw std::invalid_argument( std::format(
                    "CausalConv1d '{}': channel mismatch -- expected {}, got {}",
                    this->getName(), config_.getChannels(), input_shape[ 2 ] ) );
            }
        }
    };
}
