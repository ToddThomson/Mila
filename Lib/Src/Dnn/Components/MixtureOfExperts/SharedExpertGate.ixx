/**
 * @file SharedExpertGate.ixx
 * @brief The shared expert's gate: the routed output plus the shared expert's, scaled by a learned per-token gate.
 *
 * Qwen 4's sparse feed-forward (Specifications/Dnn/Models/Qwen4/Qwen4.md section 3.5): y = routed + sigmoid( x . w ) * shared( x ).
 */

export module Dnn.Components.SharedExpertGate;

import std;
export import Dnn.Components.SharedExpertGateConfig;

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
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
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

    /**
     * @brief output = routed + sigmoid( input . weight ) * shared, one gate per token.
     *
     * Owns one parameter, `weight` [1, hidden_size], the checkpoint's `shared_expert_gate.weight`. The gate is a
     * component of its own, not a `Linear` beside a multiply: its output is one value per token, which no elementwise
     * operation broadcasts over a row, and the one operation computes the dot product, the sigmoid and the sum in a
     * single launch. Inference only.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class SharedExpertGate : public Component<TDeviceType, TPrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;

        explicit SharedExpertGate( const std::string& name, const SharedExpertGateConfig& config,
            std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "SharedExpertGate: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~SharedExpertGate() override = default;

        /**
         * @param input  [..., hidden_size], the token the feed-forward read.
         * @param routed [..., hidden_size], the routed experts' combined output.
         * @param shared [..., hidden_size], the shared expert's output.
         * @return [..., hidden_size], this component's output view.
         */
        TensorType& forward( const TensorType& input, const TensorType& routed, const TensorType& shared )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "SharedExpertGate::forward: must be built before use." );
            }

            const auto& input_shape = input.shape();

            if ( routed.shape() != input_shape || shared.shape() != input_shape )
            {
                throw std::invalid_argument( std::format(
                    "SharedExpertGate '{}': input, routed and shared must have the same shape", this->getName() ) );
            }

            if ( output_view_->shape() != input_shape )
            {
                output_view_.emplace( output_->view( input_shape ) );
            }

            operation_->forward( input, routed, shared, *output_view_ );

            this->publish( ComputePass::Forward, "output", *output_view_ );

            return *output_view_;
        }

        /**
         * @brief Install a shared output slot (activation pooling).
         *
         * Must be called before build(). The slot is owned and memory-accounted by the installer.
         */
        void installSharedOutput( std::shared_ptr<TensorType> output )
        {
            if ( this->isBuilt() )
            {
                throw std::logic_error( std::format(
                    "SharedExpertGate '{}': installSharedOutput must be called before build()", this->getName() ) );
            }

            output_ = std::move( output );
            output_installed_ = true;
        }

        const SharedExpertGateConfig& getConfig() const noexcept
        {
            return config_;
        }

        std::vector<std::string> getParameterNames() const override
        {
            return { "weight" };
        }

        dim_t parameterCount() const override
        {
            return config_.getHiddenSize();
        }

        std::vector<ITensor*> getParameters() const override
        {
            if ( !weight_ )
            {
                return {};
            }

            return { weight_.get() };
        }

        std::vector<ITensor*> getGradients() const override
        {
            return {};
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( name != "weight" )
            {
                throw std::invalid_argument( std::format(
                    "SharedExpertGate '{}': no parameter named '{}'", this->getName(), name ) );
            }

            if ( !weight_ )
            {
                throw std::logic_error( std::format(
                    "SharedExpertGate '{}': loadParameter before build()", this->getName() ) );
            }

            this->loadParameterFromBlob( "weight", blob, *weight_, weight_->shape() );
        }

        void saveFlatTensors( SafeTensorsWriter& writer, const std::string& prefix, TensorSavePass pass ) const override
        {
            if ( weight_ )
            {
                this->saveParameterToWriter( writer, prefix + ".weight", *weight_, pass );
            }
        }

        void save_( ModelArchive& archive, SerializationMode mode ) const override
        {
            (void)mode;

            SerializationMetadata meta;
            meta.set( "type", "SharedExpertGate" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() )
                .set( "hidden_size", static_cast<std::int64_t>( config_.getHiddenSize() ) );

            archive.writeMetadata( "meta.json", meta );

            if ( weight_ )
            {
                this->saveParameterToArchive( archive, "weight", *weight_ );
            }
        }

        const ComponentType getType() const override
        {
            return ComponentType::SharedExpertGate;
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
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
            return { { "output", ComputePassMask{ ComputePass::Forward } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            if ( weight_ )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_ );
            }

            // An installed shared output slot is owned and counted by the installer.
            if ( output_ != nullptr && !output_installed_ )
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

            if ( !weight_ )
            {
                stats.device_parameter_bytes += context.occupiedParameterBytes( storageBytes<TPrecision>( config_.getHiddenSize() ) );
            }

            if ( !output_installed_ && !context.hasInstalledOutput() )
            {
                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TPrecision>( elementCount( input_shape ) ), context.getAllocationGranularity() );
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "SharedExpertGate: " << this->getName() << std::endl;
            oss << "Device: " << deviceTypeToString( this->getDeviceType() ) << std::endl;
            oss << config_.toString() << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );
        }

        void onBuilding( const BuildContext& context ) override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            if ( context.isTrainingMode() )
            {
                throw std::invalid_argument( std::format(
                    "SharedExpertGate '{}': inference only; there is no backward pass", this->getName() ) );
            }

            if ( !weight_ )
            {
                weight_ = this->template makeParameter<TensorType>(
                    context, shape_t{ 1, config_.getHiddenSize() }, this->getName() + ".weight" );
            }

            if ( context.shouldInitializeParameters() )
            {
                zero( *weight_, this->getExecutionContext() );
            }

            operation_->setParameters( weight_.get(), nullptr );
            operation_->build( context );

            if ( output_installed_ )
            {
                if ( !output_ || output_->size() < elementCount( input_shape ) )
                {
                    throw std::invalid_argument( std::format(
                        "SharedExpertGate '{}': installed shared output slot is smaller than the build shape requires",
                        this->getName() ) );
                }
            }
            else
            {
                output_ = std::make_shared<TensorType>(
                    this->getExecutionContext()->getDeviceId(), input_shape, this->getName() + ".output" );
            }

            output_view_.emplace( output_->view( input_shape ) );
        }

    private:
        using OpType = typename OperationTraits<OperationType::SharedExpertGateOp, TDeviceType, TPrecision>::type;

        SharedExpertGateConfig config_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<TensorType> weight_{ nullptr };

        // Self-allocated at build, or an installed shared slot (installSharedOutput) this component views a prefix of.
        std::shared_ptr<TensorType> output_{ nullptr };
        bool output_installed_{ false };
        std::optional<TensorType> output_view_;

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.size() == 0 || input_shape.back() != config_.getHiddenSize() )
            {
                throw std::invalid_argument( std::format(
                    "SharedExpertGate '{}': the input's last axis must be hidden_size {}",
                    this->getName(), config_.getHiddenSize() ) );
            }
        }
    };
}
