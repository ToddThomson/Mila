/**
 * @file Gemma.VisionPooler.ixx
 * @brief The end of Gemma 4's vision tower: the patches of a soft token averaged, then standardized.
 */

export module Dnn.Components.GemmaVisionPooler;

import std;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Components.GemmaVisionTowerConfig;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.OperationTraits;
import Compute.OperationType;
import Serialization.ModelArchive;
import Serialization.Mode;
import Serialization.SafeTensors;
import Serialization.Tensor;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief y = ( mean( x ) * sqrt( width ) - bias ) * scale, the mean over the consecutive patches of each soft token.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaVisionPooler : public Component<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using ComponentBase = Component<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        GemmaVisionPooler( const std::string& name, const GemmaVisionTowerConfig& config )
            : ComponentBase( name ), config_( config )
        {
        }

        /**
         * @param input [1, tokens * patches per token, width], a token's patches in consecutive rows.
         * @return [1, tokens, width], owned by this component until the next call.
         */
        TensorType& forward( const TensorType& input )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaVisionPooler::forward: must be built before forward()." );

            output_view_.emplace( output_->view(
                shape_t{ 1, input.shape()[ 1 ] / config_.getPatchesPerToken(), config_.getEmbeddingDim() } ) );
            operation_->forward( input, *bias_, *scale_, *output_view_ );

            return *output_view_;
        }

        std::vector<std::string> getParameterNames() const override
        {
            return { "bias", "scale" };
        }

        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( name != "bias" && name != "scale" )
            {
                throw std::invalid_argument( std::format(
                    "GemmaVisionPooler '{}': has no parameter '{}'", this->getName(), name ) );
            }

            TensorType& target = name == "bias" ? *bias_ : *scale_;
            this->loadParameterFromBlob( name, blob, target, target.shape() );
        }

        std::vector<ITensor*> getParameters() const override
        {
            if ( bias_ == nullptr )
                return {};

            return { bias_.get(), scale_.get() };
        }

        dim_t parameterCount() const override
        {
            return 2 * config_.getEmbeddingDim();
        }

        std::vector<ITensor*> getGradients() const override
        {
            return {};
        }

        void saveFlatTensors( Serialization::SafeTensorsWriter& writer, const std::string& prefix,
            Serialization::TensorSavePass pass ) const override
        {
            this->saveParameterToWriter( writer, prefix + ".bias", *bias_, pass );
            this->saveParameterToWriter( writer, prefix + ".scale", *scale_, pass );
        }

        void save_( ModelArchive& archive, SerializationMode ) const override
        {
            this->saveParameterToArchive( archive, "bias", *bias_ );
            this->saveParameterToArchive( archive, "scale", *scale_ );
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        std::string toString() const override
        {
            return std::format( "GemmaVisionPooler '{}': {} patches to a token, width {}\n",
                this->getName(), config_.getPatchesPerToken(), config_.getEmbeddingDim() );
        }

        const ComponentType getType() const override
        {
            return ComponentType::VisionPooler;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const ITensor* parameter : getParameters() )
                stats.device_parameter_bytes += occupiedTensorBytes( static_cast<const TensorType&>( *parameter ) );

            if ( output_ != nullptr )
                stats.device_state_bytes += occupiedTensorBytes( *output_ );

            return stats;
        }

        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            MemoryStats stats;
            stats.device_parameter_bytes = 2 * context.occupiedParameterBytes( storageBytes<TPrecision>( config_.getEmbeddingDim() ) );
            stats.device_state_bytes = occupiedDeviceBytes(
                storageBytes<TPrecision>( elementCount( outputShape( context ) ) ), context.getAllocationGranularity() );

            return stats;
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            const shape_t extent{ config_.getEmbeddingDim() };
            bias_ = this->template makeParameter<TensorType>( context, extent, this->getName() + ".bias" );
            scale_ = this->template makeParameter<TensorType>( context, extent, this->getName() + ".scale" );

            if ( context.shouldInitializeParameters() )
            {
                zero( *bias_, this->getExecutionContext() );
                fill( *scale_, 1.0f, this->getExecutionContext() );
            }

            output_ = std::make_unique<TensorType>(
                this->getExecutionContext()->getDeviceId(), outputShape( context ), this->getName() + ".output" );
            operation_ = std::make_unique<PoolingOperation>( this->getExecutionContext(), config_.getEmbeddingDim(),
                config_.getPatchesPerToken(), std::sqrt( static_cast<float>( config_.getEmbeddingDim() ) ) );
        }

    private:
        using PoolingOperation = typename OperationTraits<OperationType::VisionPoolingOp, TDeviceType, TPrecision>::type;

        GemmaVisionTowerConfig config_;
        std::unique_ptr<PoolingOperation> operation_{ nullptr };
        std::shared_ptr<TensorType> bias_{ nullptr };
        std::shared_ptr<TensorType> scale_{ nullptr };
        std::unique_ptr<TensorType> output_{ nullptr };
        std::optional<TensorType> output_view_;

        shape_t outputShape( const BuildContext& context ) const
        {
            return shape_t{ 1, context.inputShape()[ 1 ] / config_.getPatchesPerToken(), config_.getEmbeddingDim() };
        }
    };
}
