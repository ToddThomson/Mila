/**
 * @file Qwen4.AttentionBlock.ixx
 * @brief Qwen 4 full-attention decoder block over the n-stream residual state (inference: prefill + decode).
 */

export module Dnn.Components.Qwen4AttentionBlock;

import std;
export import Dnn.Components.Qwen4Config;
export import Dnn.Components.ITransformerBlock;

import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.GqaState;
import Compute.Observation;
import Dnn.Components.RmsNorm;
import Dnn.Components.Rope;
import Dnn.Components.Gqa;
import Dnn.Components.Linear;
import Dnn.Components.AttentionOutputGate;
import Dnn.Components.GatedResidual;
import Dnn.Components.PerLayerEmbedding;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.Qwen4FeedForward;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief One Qwen 4 full-attention layer: two gated residuals around the gated GQA mixer and the MoE feed-forward.
     *
     * The block reads and writes the n * H residual state (Specifications/Qwen4.md 3.1):
     *
     *   x = attn_residual.read( S );  S = attn_residual.inject( S, o_proj( sigmoid( gate ) * attention( x ) ) )
     *   x = mlp_residual.read( S );   S = mlp_residual.inject( S, ffn( x ) )
     *
     * The gated residual's norm is the input norm, so the mixer has none of its own. The mixer is Qwen 3.8's,
     * unchanged: the projection fused as [query | gate | key | value], per-head unit-offset q and k norms, partial
     * rotary over the leading rotary_dim channels, and a sigmoid output gate. Attention is dense; it equals Qwen's sparse
     * attention while a query sees at most budget + compress_ratio - 1 tokens (Qwen4.md 3.3), and the indexer that
     * makes it sparse is phase D's (Models/Qwen4-MoE.md 8).
     *
     * Children carry the converter's names: fc_qkv_proj, q_norm, k_norm, fc_o_proj, attn_residual, mlp_residual, ffn,
     * and ple on a layer with a per-layer embedding. The block builds and counts its per-layer embedding but does not run
     * it: the embedding reads the token ids, which the network holds, so the network runs it before the block's step.
     *
     * @tparam TExpertQuantization The routed bank's weight policy. Every other projection holds the activation
     *         precision (Models/Qwen4-MoE.md 9.2, the first plan measured).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4AttentionBlock : public CompositeComponent<TDeviceType, TPrecision>, public ITransformerBlock<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using RopeType = Rope<TDeviceType, TPrecision>;
        using AttentionType = GroupedQueryAttention<TDeviceType, TPrecision, NoKvCompression>;
        using LinearType = Linear<TDeviceType, TPrecision>;
        using OutputGateType = AttentionOutputGate<TDeviceType, TPrecision, ActivationType::Sigmoid>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using FeedForwardType = Qwen4FeedForward<TDeviceType, TPrecision, TExpertQuantization>;
        using PerLayerEmbeddingType = PerLayerEmbedding<TDeviceType, TPrecision>;

        /**
         * @param name The block's name; its children are named under it as the converter names them.
         * @param config The network's geometry.
         * @param layer The block's index in the network, which decides whether it holds a per-layer embedding.
         * @param device_id The device to build on, or none to take the parent's.
         */
        explicit Qwen4AttentionBlock( const std::string& name, const Qwen4Config& config, dim_t layer,
            std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config ), layer_( layer )
        {
            config_.validate();

            if ( !config_.hasAttentionOutputGate() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4AttentionBlock '{}': requires the attention output gate, which every Qwen 4 sets", name ) );
            }

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "Qwen4AttentionBlock: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~Qwen4AttentionBlock() override = default;

        // ====================================================================
        // ITransformerBlock -- inference path
        // ====================================================================

        /// @param input [B, T, n * H], the residual state.
        /// @param position_offset Position of the first row; the rows before it are in the KV cache.
        TensorType& prefill( const TensorType& input, dim_t position_offset ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4AttentionBlock::prefill: must be built before prefill()." );

            auto& output = run( input, input.shape()[ 0 ], input.shape()[ 1 ], position_offset, false );

            this->publish( ComputePass::Prefill, "output", output );

            return output;
        }

        TensorType& decode( const TensorType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4AttentionBlock::decode: must be built before decode()." );

            auto& output = run( input, input.shape()[ 0 ], 1, position, true );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        void setState( const GqaState& state ) override
        {
            if ( attn_ )
                attn_->setState( state );
        }

        /// Route the GQA op through the fused prefill kernel; the network couples it to its score-buffer width.
        void setUseFlashPrefill( bool enabled )
        {
            if ( attn_ )
                attn_->setUseFlashPrefill( enabled );
        }

        void setUseFlashDecode( bool enabled )
        {
            if ( attn_ )
                attn_->setUseFlashDecode( enabled );
        }

        bool supportsKvCache() const noexcept override
        {
            return attn_ && attn_->supportsKvCache();
        }

        void resetKvCache() override
        {
            if ( attn_ )
                attn_->resetKvCache();
        }

        bool rewindKvCache( dim_t position, dim_t cached_length ) override
        {
            return attn_ && attn_->rewindKvCache( position, cached_length );
        }

        /// The cache's rows: the gated residuals and the feed-forward carry nothing between steps.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const override
        {
            return requireAttention().kvCacheStateBytes( cached_length );
        }

        void copyStateOut( dim_t cached_length, std::span<std::byte> destination ) override
        {
            requireAttention().copyKvCacheOut( cached_length, destination );
        }

        void copyStateIn( dim_t cached_length, std::span<const std::byte> source ) override
        {
            requireAttention().copyKvCacheIn( cached_length, source );
        }

        // ====================================================================
        // Component interface
        // ====================================================================

        const ComponentType getType() const override
        {
            return ComponentType::Transformer;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            for ( auto* t : { query_gate_.get(), q_.get(), gate_.get(), k_.get(), v_.get() } )
            {
                if ( t )
                    stats.device_state_bytes += occupiedTensorBytes( *t );
            }

            return stats;
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Children are named rather than walked: each is built with its own context.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( context );
            const std::string n = this->getName();

            MemoryStats stats;

            if ( config_.hasPerLayerEmbedding( layer_ ) )
                stats += perLayerEmbedding()->getRequiredMemory( contexts.stream );

            stats += residual( "attn_residual" )->getRequiredMemory( contexts.stream );
            stats += this->template getComponentAs<LinearType>( n + ".fc_qkv_proj" )->getRequiredMemory( contexts.hidden );
            stats += norm( "q_norm" )->getRequiredMemory( contexts.query_norm );
            stats += norm( "k_norm" )->getRequiredMemory( contexts.key_norm );
            stats += this->template getComponentAs<RopeType>( n + ".rope" )->getRequiredMemory( contexts.rope );
            stats += this->template getComponentAs<AttentionType>( n + ".gqa" )->getRequiredMemory( contexts.qkv );
            stats += this->template getComponentAs<OutputGateType>( n + ".output_gate" )->getRequiredMemory( contexts.query );
            stats += this->template getComponentAs<LinearType>( n + ".fc_o_proj" )->getRequiredMemory( contexts.query );
            stats += residual( "mlp_residual" )->getRequiredMemory( contexts.stream );
            stats += feedForward()->getRequiredMemory( contexts.hidden );

            const std::size_t granularity = context.getAllocationGranularity();
            const dim_t q_elements = contexts.batch * contexts.chunk * config_.getQProjectionWidth();
            const dim_t kv_elements = contexts.batch * contexts.chunk * config_.getKVProjectionWidth();

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( 2 * q_elements ), granularity );
            stats.device_state_bytes += 2 * occupiedDeviceBytes( storageBytes<TPrecision>( q_elements ), granularity );
            stats.device_state_bytes += 2 * occupiedDeviceBytes( storageBytes<TPrecision>( kv_elements ), granularity );

            return stats;
        }

        std::shared_ptr<FeedForwardType> feedForward() const
        {
            return this->template getComponentAs<FeedForwardType>( this->getName() + ".ffn" );
        }

        /// The per-layer embedding the network runs before this block, or null on a layer without one.
        std::shared_ptr<PerLayerEmbeddingType> perLayerEmbedding() const
        {
            if ( !config_.hasPerLayerEmbedding( layer_ ) )
                return nullptr;

            return this->template getComponentAs<PerLayerEmbeddingType>( this->getName() + ".ple" );
        }

        std::string toString() const override
        {
            return std::format( "Qwen4AttentionBlock: {}, heads {} q / {} kv x {}, streams {} x {}\n", this->getName(),
                config_.getNumHeads(), config_.getNumKVHeads(), config_.getHeadDim(), config_.getStreams(), config_.getModelDim() );
        }

    protected:

        /**
         * @brief Each child's build context. The residuals see the n * H state and everything else H or the mixer's
         *        widths; attention and RoPE are built at the context length, which sizes the KV cache and bounds the
         *        positions, while the rest is built at the prefill chunk.
         */
        struct BlockContexts
        {
            BuildContext stream;
            BuildContext hidden;
            BuildContext query;
            BuildContext query_norm;
            BuildContext key_norm;
            BuildContext qkv;
            BuildContext rope;

            dim_t batch{ 0 };
            dim_t chunk{ 0 };
        };

        BlockContexts resolveBlockContexts( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            BlockContexts contexts;
            contexts.batch = input_shape[ 0 ];
            contexts.chunk = context.getPrefillSize();

            const dim_t B = contexts.batch;
            const dim_t chunk = contexts.chunk;
            const dim_t context_length = input_shape[ 1 ];

            contexts.stream = context.withShape( shape_t{ B, chunk, config_.getStreamWidth() } );
            contexts.hidden = context.withShape( shape_t{ B, chunk, config_.getModelDim() } );
            contexts.query = context.withShape( shape_t{ B, chunk, config_.getQProjectionWidth() } );
            contexts.query_norm = context.withShape( shape_t{ B, chunk * config_.getNumHeads(), config_.getHeadDim() } );
            contexts.key_norm = context.withShape( shape_t{ B, chunk * config_.getNumKVHeads(), config_.getHeadDim() } );
            contexts.qkv = context.withShape( shape_t{ B, context_length, config_.getAttentionPackedQKVWidth() } );
            contexts.rope = context.withShape( shape_t{ B, context_length, config_.getQProjectionWidth() } );

            return contexts;
        }

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( context );
            const std::string n = this->getName();

            if ( auto embedding = perLayerEmbedding() )
                embedding->build( contexts.stream );

            attn_residual_ = residual( "attn_residual" );
            attn_residual_->build( contexts.stream );

            qkv_proj_ = this->template getComponentAs<LinearType>( n + ".fc_qkv_proj" );
            qkv_proj_->build( contexts.hidden );

            q_norm_ = norm( "q_norm" );
            q_norm_->build( contexts.query_norm );

            k_norm_ = norm( "k_norm" );
            k_norm_->build( contexts.key_norm );

            rope_ = this->template getComponentAs<RopeType>( n + ".rope" );
            rope_->build( contexts.rope );

            attn_ = this->template getComponentAs<AttentionType>( n + ".gqa" );
            attn_->build( contexts.qkv );

            output_gate_ = this->template getComponentAs<OutputGateType>( n + ".output_gate" );
            output_gate_->build( contexts.query );

            o_proj_ = this->template getComponentAs<LinearType>( n + ".fc_o_proj" );
            o_proj_->build( contexts.query );

            mlp_residual_ = residual( "mlp_residual" );
            mlp_residual_->build( contexts.stream );

            ffn_ = feedForward();
            ffn_->build( contexts.hidden );

            auto device = this->getExecutionContext()->getDeviceId();
            const shape_t q_shape{ contexts.batch, contexts.chunk, config_.getQProjectionWidth() };
            const shape_t kv_shape{ contexts.batch, contexts.chunk, config_.getKVProjectionWidth() };

            query_gate_ = std::make_shared<TensorType>(
                device, shape_t{ contexts.batch, contexts.chunk, 2 * config_.getQProjectionWidth() }, n + ".query_gate" );
            q_ = std::make_shared<TensorType>( device, q_shape, n + ".q" );
            gate_ = std::make_shared<TensorType>( device, q_shape, n + ".gate" );
            k_ = std::make_shared<TensorType>( device, kv_shape, n + ".k" );
            v_ = std::make_shared<TensorType>( device, kv_shape, n + ".v" );
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        Qwen4Config config_;
        dim_t layer_;
        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };

        std::shared_ptr<ResidualType> attn_residual_{ nullptr };
        std::shared_ptr<LinearType> qkv_proj_{ nullptr };
        std::shared_ptr<RmsNormType> q_norm_{ nullptr };
        std::shared_ptr<RmsNormType> k_norm_{ nullptr };
        std::shared_ptr<RopeType> rope_{ nullptr };
        std::shared_ptr<AttentionType> attn_{ nullptr };
        std::shared_ptr<OutputGateType> output_gate_{ nullptr };
        std::shared_ptr<LinearType> o_proj_{ nullptr };
        std::shared_ptr<ResidualType> mlp_residual_{ nullptr };
        std::shared_ptr<FeedForwardType> ffn_{ nullptr };

        // The splits of the fused projection, sized at the prefill chunk; decode views a one-token prefix.
        std::shared_ptr<TensorType> query_gate_{ nullptr };
        std::shared_ptr<TensorType> q_{ nullptr };
        std::shared_ptr<TensorType> gate_{ nullptr };
        std::shared_ptr<TensorType> k_{ nullptr };
        std::shared_ptr<TensorType> v_{ nullptr };

        AttentionType& requireAttention() const
        {
            if ( !attn_ )
                throw std::logic_error( std::format( "Qwen4AttentionBlock '{}': no KV cache before build", this->getName() ) );

            return *attn_;
        }

        std::shared_ptr<RmsNormType> norm( const char* suffix ) const
        {
            return this->template getComponentAs<RmsNormType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<ResidualType> residual( const char* suffix ) const
        {
            return this->template getComponentAs<ResidualType>( this->getName() + "." + suffix );
        }

        TensorType& run( const TensorType& input, dim_t B, dim_t T, dim_t position, bool is_decode )
        {
            const dim_t heads = config_.getNumHeads();
            const dim_t kv_heads = config_.getNumKVHeads();
            const dim_t head_dim = config_.getHeadDim();

            // --- Attention sublayer -------------------------------------------
            auto& x = attn_residual_->read( input );
            auto& qkv = qkv_proj_->forward( x );

            // [query | gate | key | value]: a row of query_gate is [query row | gate row], so the halves are split
            // apart rather than viewed.
            auto query_gate = query_gate_->view( shape_t{ B, T, 2 * heads * head_dim }, 0 );
            auto k = k_->view( shape_t{ B, T, kv_heads * head_dim }, 0 );
            auto v = v_->view( shape_t{ B, T, kv_heads * head_dim }, 0 );

            split( qkv, query_gate, k, v, this->getExecutionContext() );

            auto q = q_->view( shape_t{ B, T, heads * head_dim }, 0 );
            auto gate = gate_->view( shape_t{ B, T, heads * head_dim }, 0 );

            split( query_gate, q, gate, this->getExecutionContext() );

            auto& q_normed = q_norm_->forward( q.view( shape_t{ B, T * heads, head_dim }, 0 ) );
            auto& k_normed = k_norm_->forward( k.view( shape_t{ B, T * kv_heads, head_dim }, 0 ) );

            auto q_roped = q_normed.view( shape_t{ B, T, heads * head_dim }, 0 );
            auto k_roped = k_normed.view( shape_t{ B, T, kv_heads * head_dim }, 0 );

            if ( is_decode )
                rope_->decode( q_roped, k_roped, position );
            else
                rope_->prefill( q_roped, k_roped, position );

            auto& attended = is_decode
                ? attn_->decode( q_roped, k_roped, v, position )
                : attn_->prefill( q_roped, k_roped, v, position );

            auto& gated = output_gate_->forward( gate, attended );
            auto& mixed = o_proj_->forward( gated );
            auto& after_attention = attn_residual_->inject( input, mixed );

            // --- Feed-forward sublayer ----------------------------------------
            auto& ffn_input = mlp_residual_->read( after_attention );
            auto& ffn_output = ffn_->forward( ffn_input );

            return mlp_residual_->inject( after_attention, ffn_output );
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t model_dim = config_.getModelDim();

            // Unit offset: Qwen's norms scale by (1 + weight).
            const auto head_norm = RmsNormConfig( shape_t{ config_.getHeadDim() } )
                .withEpsilon( config_.getRMSNormEpsilon() ).withBias( false ).withUnitOffset( 1.0f );

            if ( config_.hasPerLayerEmbedding( layer_ ) )
                this->addComponent( std::make_shared<PerLayerEmbeddingType>( n + ".ple", config_.getPerLayerEmbeddingConfig( layer_ ) ) );

            this->addComponent( std::make_shared<ResidualType>( n + ".attn_residual", config_.getResidualConfig() ) );

            this->addComponent( std::make_shared<LinearType>(
                n + ".fc_qkv_proj", LinearConfig( model_dim, config_.getPackedQKVWidth() ).withBias( false ) ) );

            this->addComponent( std::make_shared<RmsNormType>( n + ".q_norm", head_norm ) );
            this->addComponent( std::make_shared<RmsNormType>( n + ".k_norm", head_norm ) );

            // Qwen confines the rotation to the leading rotary_dim channels, pairs inside that slice, and spreads the
            // frequencies over rotary_dim, as Qwen 3.8 does.
            auto rope_config = RopeConfig( config_.getQProjectionWidth(), config_.getNumHeads(), config_.getNumKVHeads(),
                    config_.getMaxSequenceLength() )
                .withBase( config_.getRoPETheta() )
                .withRotaryDim( config_.getRotaryDim() )
                .withRotaryLayout( RotaryLayout::RotaryPrefix );
            this->addComponent( std::make_shared<RopeType>( n + ".rope", rope_config ) );

            auto gqa_config = GqaConfig( config_.getQProjectionWidth(), config_.getNumHeads(), config_.getNumKVHeads() )
                .withWindow( dim_t{ 0 } );
            this->addComponent( std::make_shared<AttentionType>( n + ".gqa", gqa_config ) );

            this->addComponent( std::make_shared<OutputGateType>( n + ".output_gate", AttentionOutputGateConfig() ) );

            this->addComponent( std::make_shared<LinearType>(
                n + ".fc_o_proj", LinearConfig( config_.getQProjectionWidth(), model_dim ).withBias( false ) ) );

            this->addComponent( std::make_shared<ResidualType>( n + ".mlp_residual", config_.getResidualConfig() ) );

            this->addComponent( std::make_shared<FeedForwardType>( n + ".ffn", config_ ) );
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 )
                throw std::invalid_argument( std::format(
                    "Qwen4AttentionBlock: input must be rank 3 [B, T, streams * H], got rank {}", s.size() ) );

            if ( s.back() != config_.getStreamWidth() )
                throw std::invalid_argument( std::format(
                    "Qwen4AttentionBlock: the residual state is {} wide, got {}", config_.getStreamWidth(), s.back() ) );
        }
    };
}
