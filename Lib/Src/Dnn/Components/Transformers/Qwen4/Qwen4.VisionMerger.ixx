/**
 * @file Qwen4.VisionMerger.ixx
 * @brief The end of Qwen 4's vision tower: each square of patches joined and projected into one token of the decoder's width.
 */

export module Dnn.Components.Qwen4VisionMerger;

import std;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Components.Activation;
import Dnn.Components.LayerNorm;
import Dnn.Components.Linear;
import Dnn.Components.Qwen4VisionTowerConfig;
import Dnn.Components.Qwen4VisionTowerWorkspace;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief fc_out( gelu( fc_in( join( norm( x ) ) ) ) ), where join lays a token's patches end to end (Qwen4-MoE.md 2.1).
     *
     * A token's patches are adjacent in the stream, so joining them moves nothing. This GELU is the exact one, where the
     * layers' is the tanh approximation. It computes in the tower's workspace, which is installed before build(), and
     * allocates its weights and its output.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Qwen4VisionMerger : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using NormType = LayerNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using ActivationComponent = Activation<TDeviceType, TPrecision, ActivationType::GeluExact>;
        using WorkspaceType = Qwen4VisionTowerWorkspace<TDeviceType, TPrecision>;

        /// The weights it loads: a norm and two projections, each with a bias.
        static constexpr dim_t kTensors = 6;

        Qwen4VisionMerger( const std::string& name, const Qwen4VisionTowerConfig& config )
            : CompositeComponentBase( name ), config_( config )
        {
            const dim_t joined = joinedDim();

            this->addComponent( std::make_shared<NormType>( name + ".norm",
                LayerNormConfig( shape_t{ config_.getEmbeddingDim() } ).withEpsilon( config_.getNormEpsilon() ) ) );
            this->addComponent( std::make_shared<LinearType>( name + ".fc_in", LinearConfig( joined, joined ).withBias( true ) ) );
            this->addComponent( std::make_shared<ActivationComponent>( name + ".activation", ActivationConfig( ActivationType::GeluExact ) ) );
            this->addComponent( std::make_shared<LinearType>( name + ".fc_out",
                LinearConfig( joined, config_.getModelDim() ).withBias( true ) ) );
        }

        /// Compute in these slots; before build().
        void installWorkspace( const WorkspaceType& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "Qwen4VisionMerger::installWorkspace: must be called before build()" );

            norm()->installSharedOutput( workspace.first );
            linear( "fc_in" )->installSharedOutput( workspace.merged );
            activation()->installSharedOutput( workspace.merged );
            linear( "fc_out" )->installSharedOutput( workspace.soft_tokens );
            installed_ = true;
        }

        /**
         * @param stream [1, patches, width], each token's patches adjacent.
         * @return Soft tokens [1, tokens, model_dim], in the workspace.
         */
        TensorType& forward( const TensorType& stream )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4VisionMerger::forward: must be built before forward()." );

            const dim_t tokens = stream.shape()[ 1 ] / config_.getPatchesPerToken();
            const auto joined = norm_->forward( stream ).view( shape_t{ 1, tokens, joinedDim() } );

            return fc_out_->forward( activation_->forward( fc_in_->forward( joined ) ) );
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

        /// What onBuilding() would allocate for [1, patches, width]: the weights, the workspace being the tower's.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const BuildContext joined = joinedContext( context );

            MemoryStats stats;
            stats += norm()->getRequiredMemory( context.withInstalledOutput( true ) );
            stats += linear( "fc_in" )->getRequiredMemory( joined.withInstalledOutput( true ) );
            stats += activation()->getRequiredMemory( joined.withInstalledOutput( true ) );
            stats += linear( "fc_out" )->getRequiredMemory( joined.withInstalledOutput( true ) );

            return stats;
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            if ( !installed_ )
                throw std::logic_error( std::format( "Qwen4VisionMerger '{}': install a workspace before build()", this->getName() ) );

            const BuildContext joined = joinedContext( context );

            norm_ = norm();
            norm_->build( context );

            fc_in_ = linear( "fc_in" );
            fc_in_->build( joined );

            activation_ = activation();
            activation_->build( joined );

            fc_out_ = linear( "fc_out" );
            fc_out_->build( joined );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        Qwen4VisionTowerConfig config_;

        std::shared_ptr<NormType> norm_{ nullptr };
        std::shared_ptr<LinearType> fc_in_{ nullptr };
        std::shared_ptr<ActivationComponent> activation_{ nullptr };
        std::shared_ptr<LinearType> fc_out_{ nullptr };

        bool installed_{ false };

        /// Values of one token's patches laid end to end.
        dim_t joinedDim() const noexcept
        {
            return config_.getEmbeddingDim() * config_.getPatchesPerToken();
        }

        BuildContext joinedContext( const BuildContext& context ) const
        {
            return context.withShape( shape_t{ 1, context.inputShape()[ 1 ] / config_.getPatchesPerToken(), joinedDim() } );
        }

        std::shared_ptr<NormType> norm() const
        {
            return this->template getComponentAs<NormType>( this->getName() + ".norm" );
        }

        std::shared_ptr<LinearType> linear( const std::string& suffix ) const
        {
            return this->template getComponentAs<LinearType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<ActivationComponent> activation() const
        {
            return this->template getComponentAs<ActivationComponent>( this->getName() + ".activation" );
        }
    };
}
