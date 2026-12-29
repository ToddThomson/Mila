/**
 * @file Qwen4.VisionLayer.ixx
 * @brief One layer of Qwen 4's vision tower: attention between all of an image's patches, then a feed-forward.
 */

export module Dnn.Components.Qwen4VisionLayer;

import std;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Components.Activation;
import Dnn.Components.LayerNorm;
import Dnn.Components.Linear;
import Dnn.Components.Qwen4VisionTowerConfig;
import Dnn.Components.Qwen4VisionTowerWorkspace;
import Dnn.Components.VisionAttentionConfig;
import Dnn.Components.VisionRotaryLayout;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.OperationTraits;
import Compute.OperationType;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief An encoder layer over one image's patches (Qwen4-MoE.md 2.1).
     *
     *   x += o_proj( attention( q_proj( h ), k_proj( h ), v_proj( h ) ) ), h = attn_norm( x )
     *   x += fc_down( gelu( fc_up( ffn_norm( x ) ) ) ), half of the build's patches at a time
     *
     * It computes in the tower's workspace, which is installed before build(), and allocates its weights alone.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Qwen4VisionLayer : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexType = Tensor<TensorDataType::INT32, MR>;
        using NormType = LayerNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using ActivationComponent = Activation<TDeviceType, TPrecision, ActivationType::Gelu>;
        using WorkspaceType = Qwen4VisionTowerWorkspace<TDeviceType, TPrecision>;

        /// The weights a layer loads: two norms and six projections, each with a bias.
        static constexpr dim_t kTensors = 16;

        Qwen4VisionLayer( const std::string& name, const Qwen4VisionTowerConfig& config )
            : CompositeComponentBase( name ), config_( config )
        {
            createGraph();
        }

        /// Compute in these slots; before build().
        void installWorkspace( const WorkspaceType& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "Qwen4VisionLayer::installWorkspace: must be called before build()" );

            norm( "attn_norm" )->installSharedOutput( workspace.first );
            linear( "q_proj" )->installSharedOutput( workspace.second );
            linear( "k_proj" )->installSharedOutput( workspace.third );
            linear( "v_proj" )->installSharedOutput( workspace.fourth );
            attended_ = workspace.first;
            linear( "o_proj" )->installSharedOutput( workspace.second );
            norm( "ffn_norm" )->installSharedOutput( workspace.first );
            linear( "fc_up" )->installSharedOutput( workspace.hidden );
            activation()->installSharedOutput( workspace.hidden );
            linear( "fc_down" )->installSharedOutput( workspace.first );
        }

        /**
         * @brief Run the layer over one image, in place.
         *
         * @param stream    [1, patches, width], the workspace's stream or a view of it.
         * @param positions [patches, 2], each patch's row and column.
         */
        void forward( TensorType& stream, const IndexType& positions )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4VisionLayer::forward: must be built before forward()." );

            const dim_t patches = stream.shape()[ 1 ];
            const dim_t width = config_.getEmbeddingDim();
            auto* context = this->getExecutionContext();

            // The three projections read the slot that attention then writes.
            auto& normed = attn_norm_->forward( stream );
            auto& query = q_proj_->forward( normed );
            auto& key = k_proj_->forward( normed );
            auto& value = v_proj_->forward( normed );

            auto attended = attended_->view( stream.shape() );
            attention_->forward( query, key, value, positions, attended );
            add( stream, o_proj_->forward( attended ), stream, context );

            for ( dim_t first = 0; first < patches; first += feed_forward_patches_ )
            {
                auto part = stream.view( shape_t{ 1, std::min( feed_forward_patches_, patches - first ), width }, first * width );
                add( part, fc_down_->forward( activation_->forward( fc_up_->forward( ffn_norm_->forward( part ) ) ) ), part, context );
            }
        }

        const ComponentType getType() const override
        {
            return ComponentType::Transformer;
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
            const BuildContext installed = context.withInstalledOutput( true );
            const BuildContext part = feedForwardContext( context ).withInstalledOutput( true );

            MemoryStats stats;
            stats += norm( "attn_norm" )->getRequiredMemory( installed );

            for ( const char* name : { "q_proj", "k_proj", "v_proj", "o_proj" } )
                stats += linear( name )->getRequiredMemory( installed );

            stats += norm( "ffn_norm" )->getRequiredMemory( part );
            stats += linear( "fc_up" )->getRequiredMemory( part );
            stats += activation()->getRequiredMemory( hiddenContext( context ).withInstalledOutput( true ) );
            stats += linear( "fc_down" )->getRequiredMemory( hiddenContext( context ).withInstalledOutput( true ) );

            return stats;
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            if ( attended_ == nullptr )
                throw std::logic_error( std::format( "Qwen4VisionLayer '{}': install a workspace before build()", this->getName() ) );

            const auto build = [&]( auto& member, auto child, const BuildContext& child_context )
                {
                    member = std::move( child );
                    member->build( child_context );
                };

            const BuildContext part = feedForwardContext( context );
            const BuildContext hidden = hiddenContext( context );
            feed_forward_patches_ = part.inputShape()[ 1 ];

            build( attn_norm_, norm( "attn_norm" ), context );
            build( q_proj_, linear( "q_proj" ), context );
            build( k_proj_, linear( "k_proj" ), context );
            build( v_proj_, linear( "v_proj" ), context );
            build( o_proj_, linear( "o_proj" ), context );
            build( ffn_norm_, norm( "ffn_norm" ), part );
            build( fc_up_, linear( "fc_up" ), part );
            build( activation_, activation(), hidden );
            build( fc_down_, linear( "fc_down" ), hidden );

            attention_ = std::make_unique<AttentionType>( this->getExecutionContext(),
                VisionAttentionConfig( config_.getEmbeddingDim(), config_.getNumHeads() )
                    .withRotation( VisionRotaryLayout::WholeHead, config_.getRoPETheta() ) );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        using AttentionType = typename OperationTraits<OperationType::VisionAttentionOp, TDeviceType, TPrecision>::type;

        Qwen4VisionTowerConfig config_;

        std::shared_ptr<NormType> attn_norm_{ nullptr };
        std::shared_ptr<LinearType> q_proj_{ nullptr };
        std::shared_ptr<LinearType> k_proj_{ nullptr };
        std::shared_ptr<LinearType> v_proj_{ nullptr };
        std::unique_ptr<AttentionType> attention_{ nullptr };
        std::shared_ptr<LinearType> o_proj_{ nullptr };
        std::shared_ptr<NormType> ffn_norm_{ nullptr };
        std::shared_ptr<LinearType> fc_up_{ nullptr };
        std::shared_ptr<ActivationComponent> activation_{ nullptr };
        std::shared_ptr<LinearType> fc_down_{ nullptr };

        // The most patches the feed-forward takes at once, as built.
        dim_t feed_forward_patches_{ 0 };

        // The workspace's slot for what attention gives.
        std::shared_ptr<TensorType> attended_{ nullptr };

        std::shared_ptr<NormType> norm( const std::string& suffix ) const
        {
            return this->template getComponentAs<NormType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<LinearType> linear( const std::string& suffix ) const
        {
            return this->template getComponentAs<LinearType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<ActivationComponent> activation() const
        {
            return this->template getComponentAs<ActivationComponent>( this->getName() + ".activation" );
        }

        BuildContext feedForwardContext( const BuildContext& context ) const
        {
            return context.withShape(
                shape_t{ 1, WorkspaceType::feedForwardPatches( context.inputShape()[ 1 ] ), config_.getEmbeddingDim() } );
        }

        BuildContext hiddenContext( const BuildContext& context ) const
        {
            return context.withShape(
                shape_t{ 1, WorkspaceType::feedForwardPatches( context.inputShape()[ 1 ] ), config_.getHiddenDimension() } );
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t width = config_.getEmbeddingDim();
            const dim_t hidden = config_.getHiddenDimension();

            for ( const char* name : { "attn_norm", "ffn_norm" } )
            {
                this->addComponent( std::make_shared<NormType>( n + "." + name,
                    LayerNormConfig( shape_t{ width } ).withEpsilon( config_.getNormEpsilon() ) ) );
            }

            for ( const char* name : { "q_proj", "k_proj", "v_proj", "o_proj" } )
                this->addComponent( std::make_shared<LinearType>( n + "." + name, LinearConfig( width, width ).withBias( true ) ) );

            this->addComponent( std::make_shared<LinearType>( n + ".fc_up", LinearConfig( width, hidden ).withBias( true ) ) );
            this->addComponent( std::make_shared<ActivationComponent>( n + ".activation", ActivationConfig( ActivationType::Gelu ) ) );
            this->addComponent( std::make_shared<LinearType>( n + ".fc_down", LinearConfig( hidden, width ).withBias( true ) ) );
        }
    };
}
