/**
 * @file Gemma.MultimodalEmbedder.ixx
 * @brief The projection every Gemma 4 input besides text ends in: an RMSNorm without a scale, then a Linear.
 */

export module Dnn.Components.GemmaMultimodalEmbedder;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Components.Linear;
import Dnn.Components.RmsNorm;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Projects embedded patches or audio frames into the decoder's width, as soft tokens.
     *
     * HuggingFace's Gemma4UnifiedMultimodalEmbedder. Its norm has no scale; the weights file carries ones for it, as it
     * does for the decoder's value norm.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaMultimodalEmbedder : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;

        /**
         * @param name       The component's name.
         * @param input_dim  The width of what is projected.
         * @param model_dim  The decoder's width.
         * @param epsilon    The norm's epsilon.
         */
        GemmaMultimodalEmbedder( const std::string& name, dim_t input_dim, dim_t model_dim, float epsilon )
            : CompositeComponentBase( name ), input_dim_( input_dim )
        {
            this->addComponent( std::make_shared<RmsNormType>( name + ".norm",
                RmsNormConfig( shape_t{ input_dim } ).withEpsilon( epsilon ).withBias( false ) ) );
            this->addComponent( std::make_shared<LinearType>( name + ".proj",
                LinearConfig( input_dim, model_dim ).withBias( false ) ) );
        }

        /// Write into these tensors in place of ones of its own: before build().
        void installSharedOutputs( std::shared_ptr<TensorType> normed, std::shared_ptr<TensorType> soft_tokens )
        {
            this->template getComponentAs<RmsNormType>( this->getName() + ".norm" )->installSharedOutput( std::move( normed ) );
            this->template getComponentAs<LinearType>( this->getName() + ".proj" )->installSharedOutput( std::move( soft_tokens ) );
        }

        /**
         * @param input [1, n, input_dim].
         * @return Soft tokens [1, n, model_dim], in the output tensor until the next call.
         */
        TensorType& forward( const TensorType& input )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaMultimodalEmbedder::forward: must be built before forward()." );

            return projection_->forward( norm_->forward( input ) );
        }

        const ComponentType getType() const override
        {
            return ComponentType::MultimodalEmbedder;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            return stats;
        }

        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getRequiredMemory( context );

            return stats;
        }

        std::string toString() const override
        {
            return std::format( "GemmaMultimodalEmbedder '{}': input width {}\n", this->getName(), input_dim_ );
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            norm_ = this->template getComponentAs<RmsNormType>( this->getName() + ".norm" );
            norm_->build( context );

            projection_ = this->template getComponentAs<LinearType>( this->getName() + ".proj" );
            projection_->build( context );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        dim_t input_dim_;

        std::shared_ptr<RmsNormType> norm_{ nullptr };
        std::shared_ptr<LinearType> projection_{ nullptr };

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 || s[ 0 ] != 1 || s.back() != input_dim_ )
                throw std::invalid_argument( std::format(
                    "GemmaMultimodalEmbedder '{}': build shape must be [1, n, {}]", this->getName(), input_dim_ ) );
        }
    };
}
