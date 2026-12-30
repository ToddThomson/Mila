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
import Dnn.Components.QsaIndexer;
import Dnn.Components.Linear;
import Dnn.Components.AttentionOutputGate;
import Dnn.Components.GatedResidual;
import Dnn.Components.PerLayerEmbedding;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.Qwen4FeedForward;
import Dnn.Components.Qwen4BlockWorkspace;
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
     * The block reads and writes the n * H residual state (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.1):
     *
     *   x = attn_residual.read( S );  S = attn_residual.inject( S, o_proj( sigmoid( gate ) * attention( x ) ) )
     *   x = mlp_residual.read( S );   S = mlp_residual.inject( S, ffn( x ) )
     *
     * The gated residual's norm is the input norm, so the mixer has none of its own. The mixer is Qwen 3.8's: the
     * projection fused as [query | gate | key | value], per-head unit-offset q and k norms, partial rotary over the
     * leading rotary_dim channels, and a sigmoid output gate. With an indexer (Qwen4.md 3.3) each query attends only the
     * keys the indexer selects from the same input: the selected decode, and the selected prefill once a chunk's queries
     * see more than budget + compress_ratio - 1 tokens, below which the selection is every key and prefill is dense.
     *
     * Children carry the converter's names: fc_qkv_proj, q_norm, k_norm, fc_o_proj, attn_residual, mlp_residual, ffn,
     * indexer with a sparse attention, and ple on a layer with a per-layer embedding. The block builds and counts its
     * per-layer embedding but does not run it: the embedding reads the token ids, which the network holds, so the
     * network runs it before the block's step.
     *
     * @tparam TExpertQuantization The routed bank's weight policy.
     * @tparam TTableResidency     Where the per-layer embedding's n-gram table is held (NgramEmbedding).
     * @tparam TKvCachePolicy      How the attention cache holds its keys and values. The indexer's keys stay at the
     *         activation precision under every policy: 3% of the cache's bytes (Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
     * @tparam TDenseQuantization  The weight policy of the layer's other projections; the gated residuals, the router, the
     *         indexer and the gates hold the activation precision (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 2).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device, KvCachePolicy TKvCachePolicy = NoKvCompression,
        WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4AttentionBlock : public CompositeComponent<TDeviceType, TPrecision>, public ITransformerBlock<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using RopeType = Rope<TDeviceType, TPrecision>;
        using AttentionType = GroupedQueryAttention<TDeviceType, TPrecision, TKvCachePolicy>;
        using IndexerType = QsaIndexer<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision, TDenseQuantization>;
        using OutputGateType = AttentionOutputGate<TDeviceType, TPrecision, ActivationType::Sigmoid>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using FeedForwardType = Qwen4FeedForward<TDeviceType, TPrecision, TExpertQuantization, TDenseQuantization>;
        using PerLayerEmbeddingType = PerLayerEmbedding<TDeviceType, TPrecision, TTableResidency>;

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

            this->placeParametersInOneAllocation();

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

        /// decode() for T tokens in a row from @p position (Gemma4Mtp.md 4.7), T up to 8: every projection through
        /// Linear::decode, RoPE, the selection and attention at each token's own position. More than one may yet be
        /// rejected, so they leave the indexer's open block as it was until advanceState().
        TensorType& decodeTokens( const TensorType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4AttentionBlock::decodeTokens: must be built before decodeTokens()." );

            const dim_t tokens = input.shape()[ 1 ];
            auto& output = run( input, input.shape()[ 0 ], tokens, position, true, tokens == 1 );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /**
         * @brief Put a run of tokens in the KV cache and the indexer as prefill() does, and stop there: tokens later ones
         *        attend and whose own output nothing reads, as a draft model's are once the target has decided them.
         *
         * @param input    [B, T, n * H], the residual state.
         * @param position Position of the first row.
         */
        void takeIntoCache( const TensorType& input, dim_t position )
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4AttentionBlock::takeIntoCache: must be built before takeIntoCache()." );

            const MixerInput mixer = mixerInput( input, input.shape()[ 0 ], input.shape()[ 1 ], position, false );

            if ( indexer_ )
                indexer_->takeKeys( *mixer.x, position );

            attn_->writeKeysValues( mixer.key, mixer.value, position );
        }

        /// Take the first @p tokens of the last decodeTokens() of several, from @p position, into the indexer's open
        /// block. The cache needs nothing: its rows are positional.
        void advanceState( dim_t tokens, dim_t position )
        {
            if ( indexer_ )
                indexer_->advanceState( tokens, position );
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

        /// The attention cache's rows for other data to use until a pass writes them (GroupedQueryAttention::lendCacheRows).
        [[nodiscard]] std::vector<LentCacheRows> lendCacheRows() const
            requires ( TDeviceType == DeviceType::Cuda )
        {
            return requireAttention().lendCacheRows();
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
            if ( indexer_ && !indexer_->canRewind( position, cached_length ) )
                return false;

            return attn_ && attn_->rewindKvCache( position, cached_length );
        }

        /// What a return to a saved position needs of this block: the indexer's open block, where it has an indexer.
        /// The cache is positional and keeps every row below the position.
        struct StateSnapshot
        {
            std::optional<typename IndexerType::OpenBlockSnapshot> open_block;
        };

        /// A snapshot sized for the built geometry. Allocates; hold it and reuse it.
        StateSnapshot makeStateSnapshot() const
        {
            return StateSnapshot{ indexer_ ? std::optional( indexer_->makeOpenBlockSnapshot() ) : std::nullopt };
        }

        /// Ordered on the stream: the host may read or free @p destination once it synchronizes.
        void snapshotState( StateSnapshot& destination ) const
        {
            if ( indexer_ )
                indexer_->snapshotOpenBlock( requireOpenBlock( destination ) );
        }

        /// Put a snapshot back where every row the cache has gained since is to be written again. Ordered on the stream.
        void restoreState( const StateSnapshot& source )
        {
            if ( indexer_ )
                indexer_->restoreOpenBlock( requireOpenBlock( source ) );
        }

        /// Whether the cache accepts a rewind to @p position, the position @p source was taken at. Changes nothing.
        [[nodiscard]] bool canRewindTo( dim_t position, dim_t cached_length ) const
        {
            return attn_ && position >= 0 && position <= cached_length;
        }

        /**
         * @brief Return to @p position, where @p source was taken: the cache cut back, the indexer's open block put
         *        back. Any position the snapshot was taken at, block-aligned or not. Ordered on the stream: @p source
         *        is the copy's until it synchronizes.
         */
        bool rewindToSnapshot( dim_t position, dim_t cached_length, const StateSnapshot& source )
        {
            if ( !canRewindTo( position, cached_length ) || !attn_->rewindKvCache( position, cached_length ) )
                return false;

            restoreState( source );

            return true;
        }

        /// The cache's rows, then the indexer's compressed keys and open block, then the per-layer embedding's history
        /// and window: the gated residuals and the feed-forward carry nothing between steps.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const override
        {
            return requireAttention().kvCacheStateBytes( cached_length ) + indexerStateBytes( cached_length )
                + embeddingStateBytes( cached_length );
        }

        void copyStateOut( dim_t cached_length, std::span<std::byte> destination ) override
        {
            const std::size_t cache_bytes = requireAttention().kvCacheStateBytes( cached_length );
            const std::size_t indexer_bytes = indexerStateBytes( cached_length );

            requireStateBytes( destination.size(), stateBytes( cached_length ) );
            requireAttention().copyKvCacheOut( cached_length, destination.first( cache_bytes ) );

            if ( indexer_ )
                indexer_->copyStateOut( cached_length, destination.subspan( cache_bytes, indexer_bytes ) );

            if ( auto embedding = perLayerEmbedding() )
                embedding->copyStateOut( cached_length, destination.subspan( cache_bytes + indexer_bytes ) );
        }

        void copyStateIn( dim_t cached_length, std::span<const std::byte> source ) override
        {
            const std::size_t cache_bytes = requireAttention().kvCacheStateBytes( cached_length );
            const std::size_t indexer_bytes = indexerStateBytes( cached_length );

            requireStateBytes( source.size(), stateBytes( cached_length ) );
            requireAttention().copyKvCacheIn( cached_length, source.first( cache_bytes ) );

            if ( indexer_ )
                indexer_->copyStateIn( cached_length, source.subspan( cache_bytes, indexer_bytes ) );

            if ( auto embedding = perLayerEmbedding() )
                embedding->copyStateIn( cached_length, source.subspan( cache_bytes + indexer_bytes ) );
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

        /**
         * @brief Take every activation but the per-layer embedding's output from the transformer's workspace (pooling); before
         *        build(). A block without one allocates its own, as a harness that builds blocks itself does.
         */
        void installSharedWorkspace( const Qwen4BlockWorkspace<TDeviceType, TPrecision>& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "Qwen4AttentionBlock::installSharedWorkspace: must be called before build()" );

            workspace_ = workspace;
            workspace_installed_ = true;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            // An installed workspace is counted once, by the transformer.
            if ( !workspace_installed_ )
            {
                for ( auto* t : { query_gate_.get(), q_.get(), gate_.get(), k_.get(), v_.get() } )
                {
                    if ( t )
                        stats.device_state_bytes += occupiedTensorBytes( *t );
                }
            }

            return this->foldBuiltParameterArena( stats );
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Children are named rather than walked: each is built with its own context. The transformer states that it
         * will install a workspace through the context, since it installs it only between this and the build.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( this->parameterArenaPricing( context ) );
            const std::string n = this->getName();
            const bool pooled = workspace_installed_ || context.hasInstalledOutput();

            auto required = [&]( const auto& component, const BuildContext& child_context )
            {
                return component->getRequiredMemory( child_context.withInstalledOutput( pooled ) );
            };

            MemoryStats stats;

            if ( config_.hasPerLayerEmbedding( layer_ ) )
                stats += required( perLayerEmbedding(), contexts.stream );

            stats += required( residual( "attn_residual" ), contexts.stream );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_qkv_proj" ), contexts.hidden );
            stats += required( norm( "q_norm" ), contexts.query_norm );
            stats += required( norm( "k_norm" ), contexts.key_norm );
            stats += required( this->template getComponentAs<RopeType>( n + ".rope" ), contexts.rope );
            stats += required( this->template getComponentAs<AttentionType>( n + ".gqa" ), contexts.qkv );

            if ( config_.hasIndexer() )
                stats += required( indexer(), contexts.indexer );

            stats += required( this->template getComponentAs<OutputGateType>( n + ".output_gate" ), contexts.query );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_o_proj" ), contexts.query );
            stats += required( residual( "mlp_residual" ), contexts.stream );
            stats += required( feedForward(), contexts.hidden );

            stats = this->foldParameterArena( stats, context );

            if ( pooled )
                return stats;

            const std::size_t granularity = context.getAllocationGranularity();
            const dim_t q_elements = contexts.batch * contexts.chunk * config_.getQProjectionWidth();
            const dim_t kv_elements = contexts.batch * contexts.chunk * config_.getKVProjectionWidth();

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( 2 * q_elements ), granularity );
            stats.device_state_bytes += 2 * occupiedDeviceBytes( storageBytes<TPrecision>( q_elements ), granularity );
            stats.device_state_bytes += 2 * occupiedDeviceBytes( storageBytes<TPrecision>( kv_elements ), granularity );

            return stats;
        }

        /// The key selection, or null when the configuration has no indexer.
        std::shared_ptr<IndexerType> indexer() const
        {
            if ( !config_.hasIndexer() )
                return nullptr;

            return this->template getComponentAs<IndexerType>( this->getName() + ".indexer" );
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
         *        widths; attention, its indexer and RoPE are built at the context length, which sizes the KV cache and the
         *        compressed keys and bounds the positions, while the rest is built at the prefill chunk.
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
            BuildContext indexer;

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
            contexts.indexer = context.withShape( shape_t{ B, context_length, config_.getModelDim() } );

            return contexts;
        }

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( context );
            const std::string n = this->getName();
            const auto& w = workspace_;

            // With a workspace installed, each child takes its slot before its build and allocates no output.
            auto install = [&]( auto& component, const auto& slot )
            {
                if ( workspace_installed_ )
                    component->installSharedOutput( slot );
            };

            if ( auto embedding = perLayerEmbedding() )
            {
                if ( workspace_installed_ )
                {
                    embedding->installSharedOutputs( w.embedding_key, w.embedding_value, w.embedding_key_normed, w.embedding_query_normed,
                        w.embedding_gated, w.embedding_gated_normed, w.embedding_convolved );
                }

                embedding->build( contexts.stream );
            }

            attn_residual_ = residual( "attn_residual" );
            installResidual( attn_residual_, w.after_mixer );
            attn_residual_->build( contexts.stream );

            qkv_proj_ = this->template getComponentAs<LinearType>( n + ".fc_qkv_proj" );
            install( qkv_proj_, w.qkv );
            qkv_proj_->build( contexts.hidden );

            q_norm_ = norm( "q_norm" );
            install( q_norm_, w.query_normed );
            q_norm_->build( contexts.query_norm );

            k_norm_ = norm( "k_norm" );
            install( k_norm_, w.key_normed );
            k_norm_->build( contexts.key_norm );

            rope_ = this->template getComponentAs<RopeType>( n + ".rope" );
            rope_->build( contexts.rope );

            attn_ = this->template getComponentAs<AttentionType>( n + ".gqa" );
            install( attn_, w.attended );
            attn_->build( contexts.qkv );

            if ( config_.hasIndexer() )
            {
                indexer_ = indexer();

                if ( workspace_installed_ )
                {
                    indexer_->installSharedOutputs( w.indexer_projected, w.indexer_query_normed, w.indexer_query, w.indexer_keys,
                        w.indexer_scores, w.indexer_selected );
                }

                indexer_->build( contexts.indexer );
            }

            output_gate_ = this->template getComponentAs<OutputGateType>( n + ".output_gate" );
            install( output_gate_, w.attention_gated );
            output_gate_->build( contexts.query );

            o_proj_ = this->template getComponentAs<LinearType>( n + ".fc_o_proj" );
            install( o_proj_, w.mixer_output );
            o_proj_->build( contexts.query );

            mlp_residual_ = residual( "mlp_residual" );
            installResidual( mlp_residual_, w.stream );
            mlp_residual_->build( contexts.stream );

            ffn_ = feedForward();

            if ( workspace_installed_ )
                ffn_->installSharedWorkspace( w );

            ffn_->build( contexts.hidden );

            if ( workspace_installed_ )
            {
                query_gate_ = w.query_gate;
                q_ = w.query;
                gate_ = w.gate;
                k_ = w.key;
                v_ = w.value;

                return;
            }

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
        std::shared_ptr<IndexerType> indexer_{ nullptr };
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

        Qwen4BlockWorkspace<TDeviceType, TPrecision> workspace_{};
        bool workspace_installed_{ false };

        // Both residuals share the workspace's slots but their outputs.
        void installResidual( const std::shared_ptr<ResidualType>& residual, const std::shared_ptr<TensorType>& output ) const
        {
            if ( !workspace_installed_ )
                return;

            const auto& w = workspace_;

            residual->installSharedOutputs( w.residual_normed, w.residual_down, w.residual_activated, w.residual_up,
                w.sublayer_input, w.residual_raw_weights, w.residual_weights, output );
        }

        AttentionType& requireAttention() const
        {
            if ( !attn_ )
                throw std::logic_error( std::format( "Qwen4AttentionBlock '{}': no KV cache before build", this->getName() ) );

            return *attn_;
        }

        std::size_t indexerStateBytes( dim_t cached_length ) const
        {
            return indexer_ ? indexer_->stateBytes( cached_length ) : 0;
        }

        std::size_t embeddingStateBytes( dim_t cached_length ) const
        {
            const auto embedding = perLayerEmbedding();

            return embedding ? embedding->stateBytes( cached_length ) : 0;
        }

        template<typename TSnapshot>
        auto& requireOpenBlock( TSnapshot& snapshot ) const
        {
            if ( !snapshot.open_block )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4AttentionBlock '{}': a snapshot taken without an indexer -- take it from makeStateSnapshot() "
                    "on this block", this->getName() ) );
            }

            return *snapshot.open_block;
        }

        void requireStateBytes( std::size_t given, std::size_t expected ) const
        {
            if ( given != expected )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4AttentionBlock '{}': {} bytes given for a state that takes {}", this->getName(), given, expected ) );
            }
        }

        std::shared_ptr<RmsNormType> norm( const char* suffix ) const
        {
            return this->template getComponentAs<RmsNormType>( this->getName() + "." + suffix );
        }

        std::shared_ptr<ResidualType> residual( const char* suffix ) const
        {
            return this->template getComponentAs<ResidualType>( this->getName() + "." + suffix );
        }

        // A decode of several tokens runs each projection at one token's arithmetic, where forward() would run a prefill's.
        static TensorType& project( LinearType& projection, const TensorType& input, bool is_decode )
        {
            return is_decode ? projection.decode( input ) : projection.forward( input );
        }

        static TensorType& read( ResidualType& residual, const TensorType& stream, bool is_decode )
        {
            return is_decode ? residual.decodeTokens( stream ) : residual.read( stream );
        }

        /// What the attention of a run of tokens reads: the sublayer's input, and its split projection, the query and key
        /// normed and rotated. Views of the block's slots, valid until its next pass.
        struct MixerInput
        {
            const TensorType* x;
            TensorType query;
            TensorType gate;
            TensorType key;
            TensorType value;
        };

        MixerInput mixerInput( const TensorType& input, dim_t B, dim_t T, dim_t position, bool is_decode )
        {
            const dim_t heads = config_.getNumHeads();
            const dim_t kv_heads = config_.getNumKVHeads();
            const dim_t head_dim = config_.getHeadDim();

            auto& x = read( *attn_residual_, input, is_decode );
            auto& qkv = project( *qkv_proj_, x, is_decode );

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

            return MixerInput{ &x, std::move( q_roped ), std::move( gate ), std::move( k_roped ), std::move( v ) };
        }

        TensorType& run( const TensorType& input, dim_t B, dim_t T, dim_t position, bool is_decode, bool advance_state = true )
        {
            // --- Attention sublayer -------------------------------------------
            const MixerInput mixer = mixerInput( input, B, T, position, is_decode );
            const TensorType& x = *mixer.x;

            TensorType* attended = nullptr;

            if ( indexer_ )
            {
                const auto& selected = !advance_state ? indexer_->decodeTokens( x, position )
                    : is_decode ? indexer_->decode( x, position )
                    : indexer_->prefill( x, position );

                attended = is_decode
                    ? &attn_->decode( mixer.query, mixer.key, mixer.value, position, selected )
                    : &attn_->prefill( mixer.query, mixer.key, mixer.value, position, selected );
            }
            else
            {
                attended = is_decode
                    ? &attn_->decode( mixer.query, mixer.key, mixer.value, position )
                    : &attn_->prefill( mixer.query, mixer.key, mixer.value, position );
            }

            auto& gated = output_gate_->forward( mixer.gate, *attended );
            auto& mixed = project( *o_proj_, gated, is_decode );
            auto& after_attention = attn_residual_->inject( input, mixed );

            // --- Feed-forward sublayer ----------------------------------------
            auto& ffn_input = read( *mlp_residual_, after_attention, is_decode );
            auto& ffn_output = is_decode ? ffn_->decodeTokens( ffn_input ) : ffn_->forward( ffn_input );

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
                .withWindow( dim_t{ 0 } )
                .withSelectedKeys( config_.getSelectedKeys() );
            this->addComponent( std::make_shared<AttentionType>( n + ".gqa", gqa_config ) );

            if ( config_.hasIndexer() )
                this->addComponent( std::make_shared<IndexerType>( n + ".indexer", config_.getIndexerConfig() ) );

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
