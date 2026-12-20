/**
 * @file Qwen4.ixx
 * @brief Qwen 4 decoder-only transformer network over the n-stream residual state (inference: prefill + decode).
 *
 * See Specifications/Qwen4.md 3 and Specifications/Models/Qwen4-MoE.md 8, phase C step 6.
 */

export module Dnn.Components.Qwen4Transformer;

import std;
import Dnn.Components.Qwen4Config;
import Dnn.Components.Qwen4AttentionBlock;
import Dnn.Components.Qwen4DeltaNetBlock;
import Dnn.Components.ITransformerBlock;

import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.LanguageModelNetwork;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.RuntimeMode;
import Dnn.Components.TokenEmbedding;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.Components.PerLayerEmbedding;
import Dnn.Components.GatedResidual;
import Dnn.Components.Linear;
import Dnn.Quantization.Weight.Policies;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceId;
import Compute.DeviceTypeTraits;
import Compute.GqaState;
import Compute.GqaWorkspace;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Serialization.ModelArchive;
import Serialization.Mode;
import Serialization.Metadata;
import Serialization.WeightsReader;
import Serialization.Tensor;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;

    /**
     * @brief Qwen 4 transformer (decoder-only) for autoregressive inference.
     *
     * Graph: TokenEmbedding, repeated into the n streams -> per layer, its per-layer embedding where it has one, then
     * [Qwen4AttentionBlock | Qwen4DeltaNetBlock] -> the read-only final mixer -> Linear (lm_head). The final mixer's
     * norm is the only norm before the head; Qwen 4 has no separate final norm.
     *
     * A layer's per-layer embedding is its block's child `ple`, as the converter names it, and the network runs it
     * before the block's step because it reads the token ids. Its n-gram table is on the device: a table in its file
     * needs host work before each decode step, outside the recorded step, which LanguageModelNetwork does not give a
     * family yet (Models/Qwen4-MoE.md 8, step 7).
     *
     * Attention is dense (the indexer is phase D's). A prefill starts at position 0: rewinding and returning to a saved
     * position over the per-layer embedding's state are Qwen4.md's phase 5.
     *
     * @tparam TExpertQuantization The routed banks' weight policy. Every other weight, the tables and the head included,
     *         holds the activation precision (Models/Qwen4-MoE.md 9.2, the first plan measured).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4Transformer : public LanguageModelNetwork<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using NetworkBase = LanguageModelNetwork<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        // Host-resident where the device's memory is separate from the host's, as Qwen 3.8's: a gather, never a multiply.
        static constexpr EmbeddingTableResidency kEmbeddingTableResidency =
            DeviceTypeTraits<TDeviceType>::memory_separate_from_host
            ? EmbeddingTableResidency::Host : EmbeddingTableResidency::Device;

        using TokenEmbeddingType = TokenEmbedding<TDeviceType, dtype_t::INT32, TPrecision, NoWeightQuant, kEmbeddingTableResidency>;
        using LmHeadLinearType = Linear<TDeviceType, TPrecision>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using AttentionBlockType = Qwen4AttentionBlock<TDeviceType, TPrecision, TExpertQuantization>;
        using DeltaNetBlockType = Qwen4DeltaNetBlock<TDeviceType, TPrecision, TExpertQuantization>;
        using PerLayerEmbeddingType = PerLayerEmbedding<TDeviceType, TPrecision>;
        using TransformerBlockType = ITransformerBlock<TDeviceType, TPrecision>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;
        using ComponentPtr = typename NetworkBase::ComponentPtr;

        explicit Qwen4Transformer( const std::string& name, const Qwen4Config& config, DeviceId device_id )
            : NetworkBase( name ), config_( config ), exec_context_( createExecutionContext( device_id ) )
        {
            config_.validate();

            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format( "Qwen4Transformer: device type mismatch: expected {}, got {}",
                    deviceTypeToString( TDeviceType ), deviceTypeToString( device_id.type ) ) );
            }

            createGraph();

            this->setExecutionContext( exec_context_.get() );
        }

        ~Qwen4Transformer() override = default;

        // ====================================================================
        // Compute interface (inference-only)
        // ====================================================================

        TensorType& forward( const TokenIndexType& /*input*/ ) override
        {
            throw std::runtime_error( "Qwen4Transformer is inference-only; use prefill()/decode() for autoregressive generation." );
        }

        TokenIndexType& backward( const TokenIndexType& /*input*/, const TensorType& /*output_grad*/ ) override
        {
            throw std::runtime_error( "Qwen4Transformer is inference-only; backward() is not implemented." );
        }

        /**
         * @brief Prefill a prompt from position 0, a chunk at a time.
         *
         * @param input Token ids [B, T].
         * @return Logits [B, 1, vocab] for the last position.
         */
        TensorType& prefill( const TokenIndexType& input ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4Transformer must be built before calling prefill()." );

            const dim_t B = input.shape()[ 0 ];
            const dim_t T_prompt = input.shape()[ 1 ];

            if ( T_prompt < 1 )
                throw std::invalid_argument( "Qwen4Transformer::prefill: the prompt is empty" );

            TensorType* last_stream = nullptr;
            dim_t T_last = 0;

            for ( dim_t offset = 0; offset < T_prompt; offset += T_last )
            {
                T_last = std::min<dim_t>( prefill_chunk_size_, T_prompt - offset );

                const auto chunk_input = input.view( shape_t{ B, T_last }, offset );
                TensorType* stream = &embedStreams( chunk_input, B, T_last );

                for ( std::size_t i = 0; i < blocks_.size(); ++i )
                {
                    if ( embeddings_[ i ] )
                        stream = &embeddings_[ i ]->prefill( *stream, chunk_input, offset );

                    stream = &blocks_[ i ]->prefill( *stream, offset );
                }

                last_stream = stream;
            }

            // The head reads the last position only: a whole chunk of logit rows is the vocabulary times the chunk.
            const auto last_row = last_stream->view( shape_t{ B, 1, config_.getStreamWidth() }, ( T_last - 1 ) * config_.getStreamWidth() );

            logits_ptr_ = &lm_head_->forward( final_mixer_->read( last_row ) );

            this->setCachedLength( T_prompt );

            return *logits_ptr_;
        }

    protected:

        TensorType& onDecode( const TokenIndexType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4Transformer must be built before calling decode()." );

            const dim_t B = input.shape()[ 0 ];
            TensorType* stream = &embedStreams( input, B, 1 );

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                if ( embeddings_[ i ] )
                    stream = &embeddings_[ i ]->decode( *stream, input, position );

                stream = &blocks_[ i ]->decode( *stream, position );
            }

            logits_ptr_ = &lm_head_->forward( final_mixer_->read( *stream ) );

            return *logits_ptr_;
        }

        /// Copy every state a decode step advances in place: the DeltaNet layers' and the per-layer embeddings'.
        void holdDecodeState() override
        {
            if ( held_deltanet_state_.empty() && held_embedding_state_.empty() )
            {
                for ( auto& block : deltanet_blocks_ )
                    held_deltanet_state_.push_back( block->makeStateSnapshot() );

                for ( auto* embedding : embeddings_ )
                {
                    if ( embedding )
                        held_embedding_state_.push_back( embedding->makeStateSnapshot() );
                }
            }

            for ( std::size_t i = 0; i < deltanet_blocks_.size(); ++i )
                deltanet_blocks_[ i ]->snapshotState( held_deltanet_state_[ i ] );

            std::size_t held = 0;

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->snapshotState( held_embedding_state_[ held++ ] );
            }
        }

        void restoreDecodeState() override
        {
            for ( std::size_t i = 0; i < deltanet_blocks_.size(); ++i )
                deltanet_blocks_[ i ]->restoreState( held_deltanet_state_.at( i ) );

            std::size_t held = 0;

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->restoreState( held_embedding_state_.at( held++ ) );
            }
        }

        void releaseDecodeState() override
        {
            held_deltanet_state_.clear();
            held_deltanet_state_.shrink_to_fit();
            held_embedding_state_.clear();
            held_embedding_state_.shrink_to_fit();
        }

    public:

        // ====================================================================
        // KV-cache and carried state
        // ====================================================================

        /// Start a new sequence: the KV caches, the recurrent states and the per-layer embeddings' history.
        void resetKvCache()
        {
            for ( auto* block : blocks_ )
                block->resetKvCache();

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->resetState();
            }

            this->setCachedLength( 0 );
            this->discardDecodeRecordings();
        }

        // ====================================================================
        // Accessors / Diagnostics
        // ====================================================================

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            if ( streams_ )
                stats.device_state_bytes += occupiedTensorBytes( *streams_ );

            stats.device_state_bytes += gqa_workspace_.deviceStorageBytes();

            return stats;
        }

        /**
         * @brief What build( context ) would allocate for the whole model, without allocating.
         *
         * Reads nothing from the device this network is bound to, so one graph prices any device (Deployment.md 4).
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();
            const dim_t B = input_shape[ 0 ];
            const dim_t T = input_shape[ 1 ];
            const dim_t chunk = context.getResolvedPrefillSize();
            const std::string n = this->getName();

            MemoryStats stats;

            stats += this->template getComponentAs<TokenEmbeddingType>( n + ".temb" )->getRequiredMemory( embeddingContext( context, chunk ) );

            const BuildContext block_context = blockContext( context, chunk );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    stats += this->template getComponentAs<AttentionBlockType>( blockName( i ) )->getRequiredMemory( block_context );
                else
                    stats += this->template getComponentAs<DeltaNetBlockType>( blockName( i ) )->getRequiredMemory( block_context );
            }

            const BuildContext final_context = finalContext( context );

            stats += this->template getComponentAs<ResidualType>( n + ".final_mixer" )->getRequiredMemory( final_context.withShape(
                shape_t{ B, 1, config_.getStreamWidth() } ) );
            stats += this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" )->getRequiredMemory( final_context );

            const std::size_t granularity = context.getAllocationGranularity();

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( B * chunk * config_.getStreamWidth() ), granularity );
            stats.device_state_bytes += gqaWorkspaceDeviceBytes<TDeviceType, TPrecision>( granularity, B, config_.getNumHeads(),
                config_.getHeadDim(), T, chunk, chunk, prefillScoreWidth( T ) );

            return stats;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << std::endl;
            oss << "Qwen 4 Network: " << this->getName() << std::endl;
            oss << "Device: " << this->getDeviceId().toString() << std::endl;
            oss << config_.toString();

            if ( this->isBuilt() )
            {
                oss << "  Parameters: " << this->parameterCount() << std::endl;
                oss << "  Prefill chunk: " << prefill_chunk_size_ << std::endl;
            }

            return oss.str();
        }

        /**
         * @brief Every tensor of the converter's file, by name: the names under `tf_layer_N.ple` reach the block's per-layer
         * embedding. The attention layers' `indexer` tensors are read past: attention is dense until the indexer is built
         * (Models/Qwen4-MoE.md 8, phase D). Any other name the network does not hold refuses.
         */
        void loadParameters( WeightsReader& reader )
        {
            const int device_index = this->getExecutionContext()->getDeviceId().index;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                if ( full_name.find( ".indexer." ) != std::string::npos )
                    return;

                const auto last_dot = full_name.rfind( '.' );

                if ( last_dot == std::string::npos )
                    throw std::runtime_error( std::format( "Qwen4Transformer: invalid parameter path: {}", full_name ) );

                this->findComponent( full_name.substr( 0, last_dot ) )->loadParameter( full_name.substr( last_dot + 1 ), blob );

                // The reader reuses its staging slot as soon as this returns.
                this->getExecutionContext()->synchronize();
            };

            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>( consume, device_index );

            this->getExecutionContext()->synchronize();
            this->getExecutionContext()->releaseLoadStaging();
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();
            const dim_t B = input_shape[ 0 ];
            const dim_t T = input_shape[ 1 ];
            const std::string n = this->getName();

            // The chunk the caller resolved; the build never chooses one (Deployment.md 7).
            prefill_chunk_size_ = context.getResolvedPrefillSize();

            token_embedding_ = this->template getComponentAs<TokenEmbeddingType>( n + ".temb" );
            token_embedding_->build( embeddingContext( context, prefill_chunk_size_ ) );

            const BuildContext block_context = blockContext( context, prefill_chunk_size_ );

            blocks_.clear();
            embeddings_.clear();
            deltanet_blocks_.clear();

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                {
                    auto block = this->template getComponentAs<AttentionBlockType>( blockName( i ) );
                    block->build( block_context );

                    // MUST agree with prefillScoreWidth(), which sizes the score buffer.
                    if ( context.isInferenceMode() )
                        block->setUseFlashPrefill( usesFlashPrefill() );

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                    embeddings_.push_back( block->perLayerEmbedding().get() );
                }
                else
                {
                    auto block = this->template getComponentAs<DeltaNetBlockType>( blockName( i ) );
                    block->build( block_context );

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                    embeddings_.push_back( block->perLayerEmbedding().get() );
                    deltanet_blocks_.push_back( block.get() );
                }
            }

            const BuildContext final_context = finalContext( context );

            final_mixer_ = this->template getComponentAs<ResidualType>( n + ".final_mixer" );
            final_mixer_->build( final_context.withShape( shape_t{ B, 1, config_.getStreamWidth() } ) );

            lm_head_ = this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" );
            lm_head_->build( final_context );

            streams_ = std::make_shared<TensorType>( exec_context_->getDeviceId(),
                shape_t{ B, prefill_chunk_size_, config_.getStreamWidth() }, n + ".streams" );

            if ( context.isInferenceMode() )
            {
                // score_width MUST match the flash decision set on each attention block above.
                gqa_workspace_ = makeGqaWorkspace<TDeviceType, TPrecision>( exec_context_->getDeviceId(), B, config_.getNumHeads(),
                    config_.getHeadDim(), T, prefill_chunk_size_, prefill_chunk_size_, prefillScoreWidth( T ), n + ".gqa_ws." );

                const GqaState gqa_state = gqa_workspace_.state();

                for ( auto* block : blocks_ )
                    block->setState( gqa_state );
            }

            // Every operation shares the context's one scratch buffer; reserving it at the largest request puts it in the
            // footprint.
            this->getExecutionContext()->reserveScratch( this->getMemoryStats().device_scratch_bytes );

            logits_ptr_ = nullptr;
        }

        void save_( ModelArchive& archive, SerializationMode /*mode*/ ) const override
        {
            SerializationMetadata meta = config_.toMetadata();
            meta.set( "type", "Qwen4Transformer" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() );

            archive.writeMetadata( "transformer_meta.json", meta );
        }

    private:

        Qwen4Config config_;

        // The prefill chunk the caller resolved, taken from the BuildContext in onBuilding.
        dim_t prefill_chunk_size_{ 0 };

        std::shared_ptr<TokenEmbeddingType> token_embedding_{ nullptr };
        std::shared_ptr<ResidualType> final_mixer_{ nullptr };
        std::shared_ptr<LmHeadLinearType> lm_head_{ nullptr };

        // Non-owning views of the layer list, valid after build; the component tree owns the blocks. embeddings_ holds
        // each layer's per-layer embedding, null where it has none.
        std::vector<TransformerBlockType*> blocks_;
        std::vector<PerLayerEmbeddingType*> embeddings_;
        std::vector<DeltaNetBlockType*> deltanet_blocks_;

        // The embedding repeated into the streams, [B, chunk, n * H]; a pass views its rows.
        std::shared_ptr<TensorType> streams_{ nullptr };

        // Host copies the decode self-check takes (holdDecodeState), kept between checks.
        std::vector<typename DeltaNetBlockType::StateSnapshot> held_deltanet_state_;
        std::vector<typename PerLayerEmbeddingType::StateSnapshot> held_embedding_state_;

        // Shared by every attention block; one layer is live at a time.
        GqaWorkspace<TDeviceType, TPrecision> gqa_workspace_{};

        TensorType* logits_ptr_{ nullptr };

        // Declared last so it is destroyed first: the stream synchronizes before any tensor above is freed.
        std::unique_ptr<IExecutionContext> exec_context_{ nullptr };

        std::string blockName( dim_t layer ) const
        {
            return this->getName() + ".tf_layer_" + std::to_string( layer );
        }

        /// The token embedding of @p tokens, repeated into the n streams: S_0 = [e, e, ..., e] (Qwen4.md 3.1).
        TensorType& embedStreams( const TokenIndexType& tokens, dim_t B, dim_t T )
        {
            auto& embedded = token_embedding_->forward( tokens );

            streams_view_.emplace( streams_->view( shape_t{ B, T, config_.getStreamWidth() } ) );
            repeat( embedded, *streams_view_, this->getExecutionContext() );

            return *streams_view_;
        }

        std::optional<TensorType> streams_view_;

        void createGraph()
        {
            const std::string n = this->getName();

            TokenEmbeddingConfig embedding_config;
            embedding_config.withVocabSize( config_.getVocabSize() )
                .withEmbeddingDim( static_cast<std::size_t>( config_.getModelDim() ) );

            this->addComponent( std::make_shared<TokenEmbeddingType>( n + ".temb", embedding_config ) );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    this->addComponent( std::make_shared<AttentionBlockType>( blockName( i ), config_, i, std::nullopt ) );
                else
                    this->addComponent( std::make_shared<DeltaNetBlockType>( blockName( i ), config_, i, std::nullopt ) );
            }

            this->addComponent( std::make_shared<ResidualType>( n + ".final_mixer", config_.getFinalMixerConfig() ) );

            // The tables are untied: the head is its own weight.
            this->addComponent( std::make_shared<LmHeadLinearType>( n + ".lm_head",
                LinearConfig( config_.getModelDim(), config_.getVocabSize() ).withBias( false ) ) );
        }

        /// Every block is built at the context length, which sizes the KV caches, and the chunk it prefills at.
        BuildContext blockContext( const BuildContext& context, dim_t chunk ) const
        {
            const auto& input_shape = context.inputShape();

            return context.forChild( shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getStreamWidth() } )
                .withPrefillSize( chunk )
                .withFusedDecode( context.isInferenceMode() );
        }

        /// The final mixer and the head read one position, the last.
        BuildContext finalContext( const BuildContext& context ) const
        {
            return context.forChild( shape_t{ context.inputShape()[ 0 ], 1, config_.getModelDim() } );
        }

        /// One prefill chunk wide in inference: every pass embeds at most a chunk at a time.
        static BuildContext embeddingContext( const BuildContext& context, dim_t chunk )
        {
            const auto& input_shape = context.inputShape();

            return context.forChild( shape_t{ input_shape[ 0 ], std::min<dim_t>( input_shape[ 1 ], chunk ) } );
        }

        /// Whether the attention layers prefill through the fused kernel: wherever the operation has one at this head size.
        bool usesFlashPrefill() const
        {
            return AttentionBlockType::AttentionType::supportsFlashPrefill( config_.getHeadDim() );
        }

        /// With flash prefill nothing reads the score buffer, so it has no width.
        dim_t prefillScoreWidth( dim_t T_ctx ) const
        {
            return usesFlashPrefill() ? dim_t{ 0 } : T_ctx;
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            if ( input_shape.size() != 2 )
            {
                throw std::invalid_argument( std::format( "Qwen4Transformer: input must be rank 2 [B, T], got rank {}", input_shape.size() ) );
            }

            if ( input_shape[ 0 ] < 1 || input_shape[ 1 ] < 1 )
            {
                throw std::invalid_argument( std::format( "Qwen4Transformer: B and T must be >= 1, got [{}, {}]", input_shape[ 0 ], input_shape[ 1 ] ) );
            }

            if ( !context.isInferenceMode() )
            {
                throw std::invalid_argument( "Qwen4Transformer: inference only" );
            }
        }
    };
}
