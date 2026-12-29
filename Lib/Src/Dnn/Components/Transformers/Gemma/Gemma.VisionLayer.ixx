/**
 * @file Gemma.VisionLayer.ixx
 * @brief One layer of Gemma 4's vision tower: attention between all of an image's patches, then a gated feed-forward.
 */

export module Dnn.Components.GemmaVisionLayer;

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
import Dnn.Components.GatedMLP;
import Dnn.Components.GemmaVisionTowerConfig;
import Dnn.Components.GemmaVisionTowerWorkspace;
import Dnn.Components.Linear;
import Dnn.Components.RmsNorm;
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
     * @brief An encoder layer over one image's patches (Gemma4Modality.md 4).
     *
     *   x += post_attn_norm( o_proj( attention( q_norm( q_proj( h ) ), k_norm( k_proj( h ) ), v_norm( v_proj( h ) ) ) ) ),
     *        h = input_norm( x )
     *   x += post_ffn_norm( mlp( pre_ffn_norm( x ) ) ), a quarter of the build's patches at a time
     *
     * It computes in the tower's workspace, which is installed before build(), and allocates its weights alone.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaVisionLayer : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexType = Tensor<TensorDataType::INT32, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using MlpType = GatedMLP<TDeviceType, TPrecision, ActivationType::Gelu>;
        using WorkspaceType = GemmaVisionTowerWorkspace<TDeviceType, TPrecision>;

        /// The weights a layer loads.
        static constexpr dim_t kTensors = 13;

        GemmaVisionLayer( const std::string& name, const GemmaVisionTowerConfig& config )
            : CompositeComponentBase( name ), config_( config )
        {
            createGraph();
        }

        /// Compute in these slots; before build().
        void installWorkspace( const WorkspaceType& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "GemmaVisionLayer::installWorkspace: must be called before build()" );

            norm( "input_norm" )->installSharedOutput( workspace.first );
            linear( "q_proj" )->installSharedOutput( workspace.second );
            linear( "k_proj" )->installSharedOutput( workspace.third );
            linear( "v_proj" )->installSharedOutput( workspace.fourth );
            norm( "q_norm" )->installSharedOutput( workspace.first );
            norm( "k_norm" )->installSharedOutput( workspace.second );
            norm( "v_norm" )->installSharedOutput( workspace.third );
            attended_ = workspace.fourth;
            linear( "o_proj" )->installSharedOutput( workspace.first );
            norm( "post_attn_norm" )->installSharedOutput( workspace.second );
            norm( "pre_ffn_norm" )->installSharedOutput( workspace.first );
            mlp()->installSharedOutputs( workspace.gate_up, workspace.gated, workspace.first );
            norm( "post_ffn_norm" )->installSharedOutput( workspace.second );
        }

        /**
         * @brief Run the layer over one image, in place.
         *
         * @param stream    [1, patches, width], the workspace's stream or a view of it.
         * @param positions [patches, 2], each patch's column and row.
         */
        void forward( TensorType& stream, const IndexType& positions )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaVisionLayer::forward: must be built before forward()." );

            const dim_t patches = stream.shape()[ 1 ];
            const shape_t heads{ 1, patches * config_.getNumHeads(), config_.getHeadDim() };
            auto* context = this->getExecutionContext();

            // The three projections first: they read the slot the normed queries then take, and each norm frees the next's.
            auto& normed = input_norm_->forward( stream );
            const auto raw_query = q_proj_->forward( normed ).view( heads );
            const auto raw_key = k_proj_->forward( normed ).view( heads );
            const auto raw_value = v_proj_->forward( normed ).view( heads );

            auto& query = q_norm_->forward( raw_query );
            auto& key = k_norm_->forward( raw_key );
            auto& value = v_norm_->forward( raw_value );

            auto attended = attended_->view( stream.shape() );
            attention_->forward( query, key, value, positions, attended );

            add( stream, post_attn_norm_->forward( o_proj_->forward( attended ) ), stream, context );

            const dim_t width = config_.getEmbeddingDim();

            for ( dim_t first = 0; first < patches; first += feed_forward_patches_ )
            {
                auto part = stream.view( shape_t{ 1, std::min( feed_forward_patches_, patches - first ), width }, first * width );
                add( part, post_ffn_norm_->forward( mlp_->decode( pre_ffn_norm_->forward( part ) ) ), part, context );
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
            MemoryStats stats;

            for ( const char* name : { "input_norm", "post_attn_norm" } )
                stats += norm( name )->getRequiredMemory( context.withInstalledOutput( true ) );

            for ( const char* name : { "pre_ffn_norm", "post_ffn_norm" } )
                stats += norm( name )->getRequiredMemory( feedForwardContext( context ).withInstalledOutput( true ) );

            for ( const char* name : { "q_norm", "k_norm", "v_norm" } )
                stats += norm( name )->getRequiredMemory( headContext( context ).withInstalledOutput( true ) );

            for ( const char* name : { "q_proj", "k_proj", "v_proj", "o_proj" } )
                stats += linear( name )->getRequiredMemory( context.withInstalledOutput( true ) );

            stats += mlp()->getRequiredMemory( feedForwardContext( context ).withInstalledOutput( true ) );

            return stats;
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            if ( attended_ == nullptr )
                throw std::logic_error( std::format( "GemmaVisionLayer '{}': install a workspace before build()", this->getName() ) );

            const auto build = [&]( auto& member, auto child, const BuildContext& child_context )
                {
                    member = std::move( child );
                    member->build( child_context );
                };

            const BuildContext heads = headContext( context );
            const BuildContext part = feedForwardContext( context );
            feed_forward_patches_ = part.inputShape()[ 1 ];

            build( input_norm_, norm( "input_norm" ), context );
            build( q_proj_, linear( "q_proj" ), context );
            build( k_proj_, linear( "k_proj" ), context );
            build( v_proj_, linear( "v_proj" ), context );
            build( q_norm_, norm( "q_norm" ), heads );
            build( k_norm_, norm( "k_norm" ), heads );
            build( v_norm_, norm( "v_norm" ), heads );
            build( o_proj_, linear( "o_proj" ), context );
            build( post_attn_norm_, norm( "post_attn_norm" ), context );
            build( pre_ffn_norm_, norm( "pre_ffn_norm" ), part );
            build( mlp_, mlp(), part );
            build( post_ffn_norm_, norm( "post_ffn_norm" ), part );

            // Queries and keys are normalized, so the scores are not scaled.
            attention_ = std::make_unique<AttentionType>( this->getExecutionContext(),
                VisionAttentionConfig( config_.getEmbeddingDim(), config_.getNumHeads() )
                    .withRotation( VisionRotaryLayout::EachHalf, config_.getRoPETheta() ).withAttentionScale( 1.0f ) );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        using AttentionType = typename OperationTraits<OperationType::VisionAttentionOp, TDeviceType, TPrecision>::type;

        GemmaVisionTowerConfig config_;

        std::shared_ptr<RmsNormType> input_norm_{ nullptr };
        std::shared_ptr<LinearType> q_proj_{ nullptr };
        std::shared_ptr<LinearType> k_proj_{ nullptr };
        std::shared_ptr<LinearType> v_proj_{ nullptr };
        std::shared_ptr<RmsNormType> q_norm_{ nullptr };
        std::shared_ptr<RmsNormType> k_norm_{ nullptr };
        std::shared_ptr<RmsNormType> v_norm_{ nullptr };
        std::unique_ptr<AttentionType> attention_{ nullptr };
        std::shared_ptr<LinearType> o_proj_{ nullptr };
        std::shared_ptr<RmsNormType> post_attn_norm_{ nullptr };
        std::shared_ptr<RmsNormType> pre_ffn_norm_{ nullptr };
        std::shared_ptr<MlpType> mlp_{ nullptr };
        std::shared_ptr<RmsNormType> post_ffn_norm_{ nullptr };

        // The most patches the feed-forward takes at once, as built.
        dim_t feed_forward_patches_{ 0 };

        // The workspace's slot for what attention gives.
        std::shared_ptr<TensorType> attended_{ nullptr };

        std::shared_ptr<RmsNormType> norm( const std::string& suffix ) const
        {
            return this->template getComponentAs<RmsNormType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<LinearType> linear( const std::string& suffix ) const
        {
            return this->template getComponentAs<LinearType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<MlpType> mlp() const
        {
            return this->template getComponentAs<MlpType>( this->getName() + ".mlp" );
        }

        BuildContext headContext( const BuildContext& context ) const
        {
            return context.withShape( shape_t{ 1, context.inputShape()[ 1 ] * config_.getNumHeads(), config_.getHeadDim() } );
        }

        BuildContext feedForwardContext( const BuildContext& context ) const
        {
            return context.withShape(
                shape_t{ 1, WorkspaceType::feedForwardPatches( context.inputShape()[ 1 ] ), config_.getEmbeddingDim() } );
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t width = config_.getEmbeddingDim();
            const auto norm_config = [&]( dim_t extent )
                {
                    return RmsNormConfig( shape_t{ extent } ).withEpsilon( config_.getRMSNormEpsilon() ).withBias( false );
                };

            for ( const char* name : { "input_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm" } )
                this->addComponent( std::make_shared<RmsNormType>( n + "." + name, norm_config( width ) ) );

            for ( const char* name : { "q_norm", "k_norm", "v_norm" } )
                this->addComponent( std::make_shared<RmsNormType>( n + "." + name, norm_config( config_.getHeadDim() ) ) );

            for ( const char* name : { "q_proj", "k_proj", "v_proj", "o_proj" } )
                this->addComponent( std::make_shared<LinearType>( n + "." + name, LinearConfig( width, width ).withBias( false ) ) );

            this->addComponent( std::make_shared<MlpType>( n + ".mlp",
                GatedMLPConfig( width, config_.getHiddenDimension() ).withGateActivation( ActivationType::Gelu ) ) );
        }
    };
}
