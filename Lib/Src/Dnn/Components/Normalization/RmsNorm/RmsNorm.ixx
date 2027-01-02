/**
 * @file RmsNorm.ixx
 * @brief RMS Normalization component.
 *
 * Normalizes inputs using root-mean-square across the normalized dimensions and
 * applies a learned affine transform (weight and optional bias). Follows the
 * lifecycle and API patterns used by LayerNorm.
 */

export module Dnn.Components.RmsNorm;

import std;
export import Dnn.Components.RmsNormConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorPartitioning;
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

    /**
     * @brief Device-templated RMS Normalization component.
     *
     * Delegates heavy compute to its device's operation.
     * Parameters (weight/bias) and parameter gradients are owned by the component.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class RmsNorm : public Component<TDeviceType, TPrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;

        explicit RmsNorm( const std::string& name, const RmsNormConfig& config, std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "RmsNorm: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );

                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~RmsNorm() override = default;

        /**
         * @brief Run forward pass and return a reference to the component-owned output tensor.
         *
         * Dispatches to the operation via a cached output view. The view is pre-initialized
         * at build time and rebuilt only when the input shape changes (e.g. prefill vs decode).
         * Zero heap allocation in steady-state.
         *
         * @param input Input tensor bound to the component device.
         * @return Reference to the cached output view.
         */
        TensorType& forward( const TensorType& input )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "RmsNorm::forward: must be built." );
            }

            const auto& input_shape = input.shape();

            if ( output_view_->shape() != input_shape )
            {
                output_view_.emplace( output_->view( input_shape ) );
            }

            operation_->forward( input, *output_view_ );

            this->publish( ComputePass::Forward, "output", *output_view_ );

            return *output_view_;
        }

        /**
         * @brief Run backward pass and return a reference to the component-owned input-gradient tensor.
         *
         * @param input       Original forward input tensor.
         * @param output_grad Gradient with respect to the component output.
         * @return Reference to the component-owned input-gradient tensor.
         */
        TensorType& backward( const TensorType& input, const TensorType& output_grad )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "RmsNorm: must be built before calling backward." );
            }

            if ( !this->isTrainingMode() )
            {
                throw std::runtime_error( "RmsNorm: must be in training mode to call backward." );
            }

            if ( !operation_ )
            {
                throw std::runtime_error( "RmsNorm: operation backend not initialized." );
            }

            if ( !input_grad_ )
            {
                throw std::runtime_error( "RmsNorm: input-grad buffer not allocated." );
            }

            // Zero input gradient buffer before backward pass to avoid gradient accumulation.
            zero( *input_grad_ );

            operation_->backward( input, output_grad, *input_grad_ );

            return *input_grad_;
        }

        void zeroGradients() override
        {
            if ( weight_grad_ )
            {
                zero( *weight_grad_ );
            }

            if ( config_.hasBias() && bias_grad_ )
            {
                zero( *bias_grad_ );
            }
        }

        std::vector<std::string> getParameterNames() const override
        {
            if ( config_.hasBias() )
            {
                return { "weight", "bias" };
            }

            return { "weight" };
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

        void save_( ModelArchive& archive, SerializationMode mode ) const override
        {
            (void)mode;

            SerializationMetadata meta;
            meta.set( "type", "RmsNorm" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() )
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

        std::vector<ITensor*> getParameters() const override
        {
            std::vector<ITensor*> params;

            if ( weight_ )
            {
                params.push_back( weight_.get() );
            }

            if ( bias_ )
            {
                params.push_back( bias_.get() );
            }

            return params;
        }

        std::vector<ITensor*> getGradients() const override
        {
            std::vector<ITensor*> grads;

            if ( weight_grad_ )
            {
                grads.push_back( weight_grad_.get() );
            }

            if ( bias_grad_ )
            {
                grads.push_back( bias_grad_.get() );
            }

            return grads;
        }

        dim_t parameterCount() const override
        {
            dim_t count = 0;

            if ( weight_ )
            {
                count += weight_->size();
            }

            if ( config_.hasBias() && bias_ )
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

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        /**
         * @brief Install a shared output slot (activation pooling).
         *
         * Must be called before build(): onBuilding then skips output self-allocation
         * after validating the slot's storage covers the build shape. forward()
         * already always returns a shape-adjusted view, so a wider slot never leaks
         * its geometry to callers. Mirrors Linear::installSharedWeight; self-allocation
         * remains the default. The slot is owned and memory-accounted by the installer.
         */
        void installSharedOutput( std::shared_ptr<TensorType> output )
        {
            if ( this->isBuilt() )
                throw std::logic_error(
                    "RmsNorm '" + this->getName() + "': installSharedOutput must be called before build()" );

            output_ = std::move( output );
            output_installed_ = true;
        }

        const ComponentType getType() const override
        {
            return ComponentType::RmsNorm;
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

            if ( weight_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_ );
            }

            if ( bias_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *bias_ );
            }

            // An installed shared output slot is owned and counted by the installer.
            if ( output_ != nullptr && !output_installed_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *output_ );
            }

            if ( operation_ != nullptr )
            {
                stats.device_state_bytes += operation_->getStateMemorySize();
            }

            if ( input_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *input_grad_ );
            }

            if ( weight_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *weight_grad_ );
            }

            if ( bias_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *bias_grad_ );
            }

            return stats;
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Mirrors allocateParameters() and onBuilding(), sharing the channel derivation
         * through resolveNormalizedPartition(). See Specifications/Dnn/Core/Components/MemoryFootprint.md.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const auto& input_shape = context.inputShape();

            validateInputShape( input_shape );

            MemoryStats stats;

            const std::size_t granularity = context.getAllocationGranularity();

            // A weight already present is not reallocated -- allocateParameters() returns
            // early -- so it costs this build nothing.
            if ( !weight_ )
            {
                const NormalizedPartition partition = resolveNormalizedPartition( &input_shape );

                stats.device_parameter_bytes +=
                    context.occupiedParameterBytes( storageBytes<TPrecision>( partition.channels ) );

                if ( config_.hasBias() )
                {
                    stats.device_parameter_bytes +=
                        context.occupiedParameterBytes( storageBytes<TPrecision>( partition.channels ) );
                }
            }

            // An installed shared output slot is owned and counted by the installer.
            if ( !output_installed_ && !context.hasInstalledOutput() )
            {
                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TPrecision>( elementCount( input_shape ) ), granularity );
            }

            if ( operation_ )
            {
                stats.device_state_bytes += operation_->getRequiredStateMemorySize( context );
            }

            if ( context.isTrainingMode() )
            {
                const NormalizedPartition partition = resolveNormalizedPartition( &input_shape );

                stats.device_gradient_bytes +=
                    occupiedDeviceBytes( storageBytes<TPrecision>( elementCount( input_shape ) ), granularity );

                stats.device_gradient_bytes +=
                    occupiedDeviceBytes( storageBytes<TPrecision>( partition.channels ), granularity );

                if ( config_.hasBias() )
                {
                    stats.device_gradient_bytes +=
                        occupiedDeviceBytes( storageBytes<TPrecision>( partition.channels ), granularity );
                }
            }

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "RmsNorm: " << this->getName() << std::endl;
            oss << "Device: " << deviceTypeToString( this->getDeviceType() ) << std::endl;
            oss << "Epsilon: " << config_.getEpsilon() << std::endl;
            oss << "Has Bias: " << (config_.hasBias() ? "Yes" : "No") << std::endl;
            oss << "Parameter count: " << parameterCount() << std::endl;

            return oss.str();
        }

    protected:

        void onExecutionContextSet() override
        {
            createOperation();
        }

        void onBuilding( const BuildContext& build_context ) override
        {
            const auto& input_shape = build_context.inputShape();

            validateInputShape( input_shape );
            allocateParameters( build_context, &input_shape );

            if ( build_context.shouldInitializeParameters() )
            {
                fill( *weight_, 1.0f, this->getExecutionContext() );

                if ( bias_ )
                {
                    zero( *bias_, this->getExecutionContext() );
                }
            }

            operation_->setParameters( weight_.get(), bias_.get() );
            operation_->build( build_context );

            auto device = this->getExecutionContext()->getDeviceId();

            if ( output_installed_ )
            {
                dim_t needed = 1;
                for ( auto d : input_shape )
                    needed *= d;

                if ( !output_ || output_->size() < needed )
                    throw std::invalid_argument(
                        "RmsNorm '" + this->getName() + "': installed shared output slot is smaller than the build shape requires" );
            }
            else
            {
                output_ = std::make_shared<TensorType>( device, input_shape, this->getName() + ".output" );
            }

            output_view_.emplace( output_->view( input_shape ) );

            if ( build_context.isTrainingMode() )
            {
                initializeGradients();
                operation_->setGradients( weight_grad_.get(), bias_grad_.get() );

                input_grad_ = std::make_unique<TensorType>( device, input_shape, this->getName() + ".input_grad" );
                zero( *input_grad_ );
            }
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            operation_->setTrainingMode( training_mode );

            auto is_training = (training_mode == TrainingMode::Normal);

            if ( !is_training )
            {
                operation_->clearGradients();

                if ( weight_grad_ )
                {
                    zero( *weight_grad_, this->getExecutionContext() );
                }

                if ( bias_grad_ )
                {
                    zero( *bias_grad_, this->getExecutionContext() );
                }
            }
        }

    private:
        using OpType = typename OperationTraits<OperationType::RmsNormOp, TDeviceType, TPrecision>::type;

        RmsNormConfig config_;
        shape_t outer_shape_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        std::shared_ptr<TensorType> weight_{ nullptr };
        std::shared_ptr<TensorType> bias_{ nullptr };

        std::shared_ptr<TensorType> weight_grad_{ nullptr };
        std::shared_ptr<TensorType> bias_grad_{ nullptr };

        // Self-allocated at build, or an installed shared slot (installSharedOutput)
        // that the component views a prefix of.
        std::shared_ptr<TensorType> output_{ nullptr };
        bool output_installed_{ false };
        std::unique_ptr<TensorType> input_grad_{ nullptr };
        std::optional<TensorType> output_view_;

        void validateInputShape( const shape_t& input_shape ) const
        {
            const auto& norm_shape = config_.getNormalizedShape();

            if ( input_shape.size() < norm_shape.size() )
            {
                throw std::invalid_argument( "Input rank must be >= normalized_shape rank" );
            }

            std::size_t offset = input_shape.size() - norm_shape.size();

            for ( std::size_t i = 0; i < norm_shape.size(); ++i )
            {
                if ( input_shape[ offset + i ] != norm_shape[ i ] )
                {
                    throw std::invalid_argument( "Input trailing dimensions don't match normalized_shape" );
                }
            }
        }

        /**
         * @brief The parameter channel count and outer shape the config implies.
         *
         * Extracted from allocateParameters() so that it and getRequiredMemory() cannot
         * disagree about geometry. A second derivation would be invisible until a
         * reported footprint was wrong -- see Specifications/Dnn/Core/Components/MemoryFootprint.md.
         */
        struct NormalizedPartition
        {
            dim_t channels{ 1 };
            shape_t outer_shape{};
        };

        NormalizedPartition resolveNormalizedPartition( const shape_t* input_shape ) const
        {
            NormalizedPartition partition;

            if ( config_.getAxis().has_value() )
            {
                const dim_t axis = config_.getAxis().value();
                AxisPartition ap = computeAxisPartition( *input_shape, axis, "RmsNorm" );

                partition.channels = ap.axis_size;

                std::uint8_t out_ndim = 0;

                for ( std::uint8_t i = 0; i < input_shape->ndim; ++i )
                {
                    if ( static_cast<std::int64_t>( i ) != ap.normalized_axis )
                    {
                        partition.outer_shape.dims[ out_ndim++ ] = (*input_shape)[ i ];
                    }
                }

                partition.outer_shape.ndim = out_ndim;

                return partition;
            }

            const auto& normalized_shape = config_.getNormalizedShape();

            if ( normalized_shape.empty() )
            {
                throw std::invalid_argument( "RmsNorm: cannot allocate parameters without normalized_shape or axis" );
            }

            if ( input_shape )
            {
                MultiAxisPartition mp = computeNormalizedShapePartition( *input_shape, normalized_shape, "RmsNorm" );

                partition.channels = mp.normalized_size;
                partition.outer_shape = shape_t{ mp.outer_shape.data(), mp.outer_shape.data() + mp.outer_shape.size() };

                return partition;
            }

            for ( const auto& dim : normalized_shape )
            {
                partition.channels *= dim;
            }

            return partition;
        }

        void allocateParameters( const BuildContext& context, const shape_t* input_shape )
        {
            if ( weight_ )
            {
                return;
            }

            const NormalizedPartition partition = resolveNormalizedPartition( input_shape );

            outer_shape_ = partition.outer_shape;

            weight_ = this->template makeParameter<TensorType>(
                context, shape_t{ partition.channels }, this->getName() + ".weight" );

            if ( config_.hasBias() )
            {
                bias_ = this->template makeParameter<TensorType>(
                    context, shape_t{ partition.channels }, this->getName() + ".bias" );
            }
        }

        void initializeGradients()
        {
            auto device_id = this->getExecutionContext()->getDeviceId();

            if ( !weight_grad_ && weight_ )
            {
                weight_grad_ = std::make_shared<TensorType>( device_id, weight_->shape(), this->getName() + ".weight.grad" );
                zero( *weight_grad_, this->getExecutionContext() );
            }

            if ( config_.hasBias() && !bias_grad_ && bias_ )
            {
                bias_grad_ = std::make_shared<TensorType>( device_id, bias_->shape(), this->getName() + ".bias.grad" );
                zero( *bias_grad_, this->getExecutionContext() );
            }
        }

        void createOperation()
        {
            operation_ = std::make_shared<OpType>( this->getExecutionContext(), config_ );

            if ( !operation_ )
            {
                throw std::runtime_error( "Failed to create RmsNorm compute backend operation." );
            }
        }
    };
}