/**
 * @file Qwen4.DraftHead.ixx
 * @brief Qwen 4's multi-token prediction head: the draft model the checkpoint carries beside its layers.
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7.
 */

export module Dnn.Components.Qwen4DraftHead;

import std;
import Dnn.Components.Qwen4Config;
import Dnn.Components.Qwen4AttentionBlock;
import Dnn.Components.Qwen4BlockWorkspace;

import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.Components.GatedResidual;
import Dnn.Components.Linear;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.RmsNorm;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;
import Dnn.Samplers.SamplingConfig;
import Dnn.SamplingParams;
import Compute.CpuMemoryResource;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.GqaState;
import Compute.LentCacheRows;
import Compute.OperationTraits;
import Compute.OperationType;
import Serialization.Tensor;
import Serialization.WeightsReader;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief One full-attention layer that guesses the token after the next from the target's residual streams.
     *
     *   row t:  x = fc_hidden( norm_hidden( S_t ) ), a stream at a time, + fc_embedding( norm_embedding( e( token t+1 ) ) )
     *           O = layer( x )                                      over the head's own KV cache, at position t
     *           guess at token t+2 = argmax lm_head( final_mixer( O ) )
     *
     * S_t is the target's residual state after its last layer, e the target's embedding and lm_head the target's, held
     * here a second time as Q4_0 at BF16 and FP16. A further draft reads O and the guess in place of S and the token, one
     * position on.
     *
     * Row t needs token t+1, so the head's cache runs one row behind the target's: at a target position p it holds rows
     * 0 to p - 2, and keeps S_{p-1} for the row the next token completes. Rows whose guess is not wanted go into the cache
     * alone (Qwen4AttentionBlock::takeIntoCache), their experts not run.
     *
     * While a conversation keeps to the vocabulary's first ids (Qwen4Config::withDraftVocabulary) a guess is the likeliest of
     * those, by the first rows of lm_head alone: the whole of it is half of what a draft step reads.
     *
     * A draft's own rows are overwritten: the cache is positional, and endDraft() puts the indexer's open block back, so
     * a draft leaves the head as it found it whatever becomes of its tokens.
     *
     * Its weights are a file of their own, every tensor under `drafter.` (Tools/Converters/Qwen4/convert_drafter.py), the
     * copy of lm_head among them: the target's own may be stored in a format this one cannot be made from.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device, KvCachePolicy TKvCachePolicy = NoKvCompression,
        WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4DraftHead : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<TensorDataType::INT32, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision, TDenseQuantization>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using LayerType = Qwen4AttentionBlock<TDeviceType, TPrecision, TExpertQuantization, TTableResidency, TKvCachePolicy, TDenseQuantization>;
        using ExpertBankType = typename LayerType::FeedForwardType::ExpertsType;
        using WorkspaceType = Qwen4BlockWorkspace<TDeviceType, TPrecision>;

        /// The output head's format: a draft step reads all of it for one row, and a guess tolerates the rounding.
        using LmHeadType = Linear<TDeviceType, TPrecision,
            std::conditional_t<TPrecision != TensorDataType::FP32, PerGroupInt4<32>, NoWeightQuant>>;

        /// The name every tensor in the head's weights file is under.
        static constexpr std::string_view kWeightsPrefix = "drafter.";

        /**
         * @param name   The component's name, under the network's.
         * @param config The target's configuration, whose geometry the head's layer shares; its decode tokens are the
         *               most the target takes in one pass, and so the most rows keepDecoded() is given.
         */
        Qwen4DraftHead( const std::string& name, const Qwen4Config& config )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();

            createGraph();
        }

        // ====================================================================
        // The rows the target has decided
        // ====================================================================

        /**
         * @brief Take in a prefill chunk of the target's.
         *
         * @param stream   [1, T, n * H], the target's residual state after its last layer.
         * @param embedded [1, T, H], the chunk's token embeddings.
         * @param position Position of the chunk's first token; 0 starts a sequence.
         */
        void prefill( const TensorType& stream, const TensorType& embedded, dim_t position )
        {
            requireBuilt( "prefill" );

            const dim_t tokens = stream.shape()[ 1 ];
            const dim_t width = config_.getStreamWidth();

            if ( position > 0 )
            {
                // The chunk's states one row on, behind the state the last one left.
                auto shifted = workspace_.after_mixer->view( shape_t{ 1, tokens, width } );
                auto first = shifted.view( shape_t{ 1, 1, width } );
                copy( keptStream( 0 ), first, this->getExecutionContext() );

                if ( tokens > 1 )
                {
                    auto rest = shifted.view( shape_t{ 1, tokens - 1, width }, width );
                    copy( stream.view( shape_t{ 1, tokens - 1, width } ), rest, this->getExecutionContext() );
                }

                takeRows( shifted, embedded, position - 1 );
            }
            else if ( tokens > 1 )
            {
                // The first token has no state before it, so the sequence's first row is the second token's.
                takeRows( stream.view( shape_t{ 1, tokens - 1, width } ),
                    embedded.view( shape_t{ 1, tokens - 1, config_.getModelDim() }, config_.getModelDim() ), 0 );
            }

            auto last = keptStream( 0 );
            copy( stream.view( shape_t{ 1, 1, width }, ( tokens - 1 ) * width ), last, this->getExecutionContext() );
        }

        /**
         * @brief Keep what a decode pass of the target's leaves, for takeDecoded(). The pass's own last launches: it writes
         *        only what the pass before it no longer needs, so a pass run twice keeps the same.
         *
         * @param stream   [1, T, n * H], T up to the configuration's decode tokens.
         * @param embedded [1, T, H], the tokens' embeddings.
         */
        void keepDecoded( const TensorType& stream, const TensorType& embedded )
        {
            requireBuilt( "keepDecoded" );

            const dim_t tokens = stream.shape()[ 1 ];

            auto streams = kept_streams_->view( stream.shape(), config_.getStreamWidth() );
            copy( stream, streams, this->getExecutionContext() );

            auto embeddings = kept_embeddings_->view( shape_t{ 1, tokens, config_.getModelDim() } );
            copy( embedded.view( embeddings.shape() ), embeddings, this->getExecutionContext() );
        }

        /// Take in the first @p tokens of the last decode pass, the ones that stay; @p position is the first one's.
        void takeDecoded( dim_t tokens, dim_t position )
        {
            requireBuilt( "takeDecoded" );

            if ( tokens < 1 || tokens > config_.getDecodeTokens() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4DraftHead::takeDecoded: {} tokens; a pass decodes 1 to {}", tokens, config_.getDecodeTokens() ) );
            }

            // As in prefill(): a sequence's first token completes no row.
            const dim_t first = position == 0 ? 1 : 0;

            if ( const dim_t rows = tokens - first; rows > 0 )
            {
                takeRows( kept_streams_->view( shape_t{ 1, rows, config_.getStreamWidth() }, first * config_.getStreamWidth() ),
                    kept_embeddings_->view( shape_t{ 1, rows, config_.getModelDim() }, first * config_.getModelDim() ),
                    position - 1 + first );
            }

            auto kept = keptStream( 0 );
            copy( keptStream( tokens ), kept, this->getExecutionContext() );
        }

        // ====================================================================
        // Drafting
        // ====================================================================

        /// The token a draft step continues from, [1, 1]: what the network embeds for decode().
        const TokenIndexType& draftToken() const
        {
            requireBuilt( "draftToken" );

            return *draft_token_;
        }

        /**
         * @brief Begin a draft after the target's chosen token at the position the head's kept state is before.
         *
         * @param token        That token, [1, 1].
         * @param conversation The tokens up to and including it, or the last of them; none drafts from the whole vocabulary.
         */
        void startDraft( const TokenIndexType& token, std::span<const std::int32_t> conversation = {} )
        {
            requireBuilt( "startDraft" );

            // Made at the first draft, as the model's own sampler is at its first token: its vocabulary-wide scratch is
            // outside the build's footprint.
            if ( !sampler_ )
            {
                sampler_ = std::make_unique<SamplerType>( this->getExecutionContext(),
                    SamplingConfig{}.withVocabularySize( config_.getVocabSize() ) );

                if ( config_.getDraftVocabulary() < config_.getVocabSize() )
                {
                    first_sampler_ = std::make_unique<SamplerType>( this->getExecutionContext(),
                        SamplingConfig{}.withVocabularySize( config_.getDraftVocabulary() ) );
                }

                log_probability_ = std::make_unique<LogProbabilityType>( this->getExecutionContext(), 0.0f );
                log_probability_->begin( 1 );
                drafted_on_host_.emplace( this->hostReadableStagingDeviceId(), shape_t{ 1, 1 }, this->getName() + ".drafted_token" );
            }

            draft_candidates_ = keepsToFirstTokens( conversation ) ? config_.getDraftVocabulary() : config_.getVocabSize();

            if ( indexer_ )
                indexer_->snapshotOpenBlock( *open_block_before_draft_ );

            copy( token, *draft_token_, this->getExecutionContext() );
            copy( keptStream( 0 ), *draft_stream_, this->getExecutionContext() );
        }

        /// How many of the vocabulary's first tokens the draft under way chooses among.
        [[nodiscard]] dim_t draftCandidates() const noexcept
        {
            return draft_candidates_;
        }

        /**
         * @brief One draft step at the context's decode position @p position: the head's likeliest token there and, in
         *        host memory, its probability.
         *
         * Reads nothing it writes, so a recording of it replays: acceptDraft() moves its output to where the next reads.
         *
         * @param embedded The target's embedding of draftToken(), [1, 1, H].
         * @param position The row's position: one before that token's.
         * @return The token, [1, 1].
         */
        TokenIndexType& decode( const TensorType& embedded, dim_t position )
        {
            requireBuilt( "decode" );

            auto& output = layer_->decode( combine( *draft_stream_, embedded, true ), position );
            auto& logits = lm_head_->decodeFirst( final_mixer_->decodeTokens( output ), draft_candidates_ );
            auto& sampler = draft_candidates_ < config_.getVocabSize() ? *first_sampler_ : *sampler_;

            sampler.enqueueForwardOnDevice( logits, *drafted_token_, SamplingParams{ 0.0f, 1, 1.0f }, 0.0f );
            log_probability_->forward( logits, *draft_tokens_, 0, 1 );

            return *drafted_token_;
        }

        /// Copy the last decode()'s token to host memory, for draftedToken(); after every run of it, called or replayed.
        void readDraftedToken()
        {
            copy( *drafted_token_, *drafted_on_host_, this->getExecutionContext() );
        }

        /// The token readDraftedToken() copied. Valid once the context's stream is synchronized.
        [[nodiscard]] std::int32_t draftedToken() const
        {
            return *static_cast<const std::int32_t*>( drafted_on_host_->rawData() );
        }

        /// The probability the head gave its last decode()'s token, among those it chose from. Valid once the context's stream is synchronized.
        [[nodiscard]] float draftProbability() const
        {
            return std::exp( log_probability_->logProbabilities( 1 ).front() );
        }

        /// Keep the last decode()'s token: into @p slot, [1, 1], and as what the next decode() continues from.
        void acceptDraft( TokenIndexType& slot )
        {
            copy( *drafted_token_, slot, this->getExecutionContext() );
            copy( *drafted_token_, *draft_token_, this->getExecutionContext() );
            copy( workspace_.stream->view( draft_stream_->shape() ), *draft_stream_, this->getExecutionContext() );
        }

        /// Put back the one thing a draft writes that the rows after it do not write over.
        void endDraft()
        {
            requireBuilt( "endDraft" );

            if ( indexer_ )
                indexer_->restoreOpenBlock( *open_block_before_draft_ );
        }

        // ====================================================================
        // State
        // ====================================================================

        /// Start a new sequence.
        void resetKvCache()
        {
            layer_->resetKvCache();
        }

        /// What a return to a saved position needs of the head: its layer's, and the state kept for the next row.
        struct StateSnapshot
        {
            using StreamSnapshot = Tensor<TensorDataType::FP32, HostReadableStagingMemoryResource<TDeviceType>>;

            typename LayerType::StateSnapshot layer;
            StreamSnapshot stream;
        };

        /// A snapshot sized for the built geometry. Allocates; hold it and reuse it.
        StateSnapshot makeStateSnapshot() const
        {
            requireBuilt( "makeStateSnapshot" );

            return StateSnapshot{ layer_->makeStateSnapshot(), typename StateSnapshot::StreamSnapshot(
                this->hostReadableStagingDeviceId(), draft_stream_->shape(), this->getName() + ".stream_snapshot" ) };
        }

        /// Ordered on the stream: the host may read or free @p destination once it synchronizes.
        void snapshotState( StateSnapshot& destination ) const
        {
            layer_->snapshotState( destination.layer );
            copy( keptStream( 0 ), destination.stream, this->getExecutionContext() );
        }

        /// Return to a position at which @p source was taken. The cache is positional and keeps every row below it.
        void restoreState( const StateSnapshot& source )
        {
            layer_->restoreState( source.layer );

            auto kept = keptStream( 0 );
            copy( source.stream, kept, this->getExecutionContext() );
        }

        /// The kept state in FP32, then the layer's rows, one fewer than the @p cached_length the target holds.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const
        {
            return cached_length == 0 ? 0 : streamBytes() + layer_->stateBytes( cached_length - 1 );
        }

        /// Copy the state to host memory; the layer's rows are complete once the context's stream synchronizes.
        void copyStateOut( dim_t cached_length, std::span<std::byte> destination )
        {
            requireStateBytes( destination.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            auto& transfer = transferStream();
            copy( keptStream( 0 ), transfer, this->getExecutionContext() );
            this->getExecutionContext()->synchronize();
            std::memcpy( destination.data(), transfer.rawData(), streamBytes() );

            layer_->copyStateOut( cached_length - 1, destination.subspan( streamBytes() ) );
        }

        /// Put back a state copyStateOut took.
        void copyStateIn( dim_t cached_length, std::span<const std::byte> source )
        {
            requireStateBytes( source.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            auto& transfer = transferStream();
            std::memcpy( transfer.rawData(), source.data(), streamBytes() );

            // Waited for, since the next conversation's state is staged through the same memory.
            auto kept = keptStream( 0 );
            copy( transfer, kept, this->getExecutionContext() );
            this->getExecutionContext()->synchronize();

            layer_->copyStateIn( cached_length - 1, source.subspan( streamBytes() ) );
        }

        // ====================================================================
        // Weights
        // ====================================================================

        /**
         * @brief Refuse a draft head's weights file that has no copy of lm_head, which nothing else would load.
         *
         * @throws std::runtime_error naming @p path and the tensor.
         */
        static void requireLmHead( const WeightsReader& reader, std::string_view path )
        {
            const std::string name = std::string( kWeightsPrefix ) + "lm_head.weight";

            if ( !reader.hasTensor( name ) )
            {
                throw std::runtime_error( std::format(
                    "Qwen4DraftHead: '{}' has no '{}'; it was written for an earlier Mila and has to be made again",
                    path, name ) );
            }
        }

        /**
         * @brief Refuse a draft head's weights file this device cannot load: Metal reads integer weights only as stored, so a head
         *        whose experts or dense layers run packed has to hold them packed. Asked when a plan is priced, so that a model is
         *        opened without such a head and does not fail to load with it.
         *
         * @throws std::runtime_error naming @p path and the tensor.
         */
        static void requireLoadable( const WeightsReader& reader, std::string_view path )
        {
            requireLmHead( reader, path );

            if constexpr ( TDeviceType == DeviceType::Metal )
            {
                const auto requirePacked = [&]( std::string_view tensor )
                {
                    const std::string name = std::string( kWeightsPrefix ) + std::string( tensor );

                    if ( !reader.hasTensor( name + "_scale" ) )
                    {
                        throw std::runtime_error( std::format(
                            "Qwen4DraftHead: '{}' holds '{}' at full precision, and Metal loads integer weights only as stored in that format",
                            path, name ) );
                    }
                };

                if constexpr ( !std::is_same_v<TExpertQuantization, NoWeightQuant> )
                    requirePacked( "layer.ffn.experts.gate_up_proj" );

                if constexpr ( !std::is_same_v<TDenseQuantization, NoWeightQuant> )
                    requirePacked( "layer.fc_qkv_proj.weight" );
            }
        }

        /// Load the head's own weights file, whatever this component is named: the file names every tensor under `drafter`.
        void loadParameters( WeightsReader& reader )
        {
            requireLoadable( reader, this->getName() );

            const int device_index = this->getExecutionContext()->getDeviceId().index;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                const auto last_dot = full_name.rfind( '.' );

                if ( !full_name.starts_with( kWeightsPrefix ) || last_dot < kWeightsPrefix.size() )
                {
                    throw std::runtime_error( std::format(
                        "Qwen4DraftHead '{}': tensor '{}' is not under '{}'; not a draft head's weights file",
                        this->getName(), full_name, kWeightsPrefix ) );
                }

                this->findComponent( full_name.substr( kWeightsPrefix.size(), last_dot - kWeightsPrefix.size() ) )
                    ->loadParameter( full_name.substr( last_dot + 1 ), blob );

                // The reader reuses its staging slot when this returns.
                this->getExecutionContext()->synchronize();
            };

            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>( consume, device_index );

            this->getExecutionContext()->synchronize();
            this->getExecutionContext()->releaseLoadStaging();
        }

        // ====================================================================
        // Component interface
        // ====================================================================

        /**
         * @brief The slots the head runs in, before build(): the target's block workspace, one layer live at a time, and
         *        the buffer the target's embedding fills for its first layer, free once that layer has run.
         */
        void installSharedWorkspace( const WorkspaceType& workspace, std::shared_ptr<TensorType> streams )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "Qwen4DraftHead::installSharedWorkspace: must be called before build()" );

            workspace_ = workspace;
            streams_ = std::move( streams );
        }

        void setState( const GqaState& state )
        {
            layer_->setState( state );
        }

        void setUseFlashPrefill( bool enabled )
        {
            layer_->setUseFlashPrefill( enabled );
        }

        /// The rows of the head's own cache for other data to use until a pass writes them.
        [[nodiscard]] std::vector<LentCacheRows> lendCacheRows() const
            requires ( TDeviceType == DeviceType::Cuda )
        {
            requireBuilt( "lendCacheRows" );

            return layer_->lendCacheRows();
        }

        /// The head's own routed experts, held on the device and in host memory as the target's layers' are.
        std::shared_ptr<ExpertBankType> experts() const
        {
            return this->template getComponentAs<LayerType>( this->getName() + ".layer" )->feedForward()->experts();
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

            for ( const ITensor* tensor : { static_cast<const ITensor*>( kept_streams_.get() ), static_cast<const ITensor*>( kept_embeddings_.get() ),
                                            static_cast<const ITensor*>( draft_stream_.get() ), static_cast<const ITensor*>( draft_tokens_.get() ) } )
            {
                if ( tensor )
                    stats.device_state_bytes += occupiedTensorBytes( *tensor );
            }

            if ( open_block_before_draft_ )
                stats.device_state_bytes += occupiedTensorBytes( *open_block_before_draft_ );

            return stats;
        }

        /// What onBuilding() would allocate for [1, context length, n * H] at the target's prefill chunk.
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            const Contexts contexts = resolveContexts( context );
            const std::string n = this->getName();

            MemoryStats stats;
            stats += this->template getComponentAs<RmsNormType>( n + ".norm_hidden" )->getRequiredMemory( contexts.stream );
            stats += this->template getComponentAs<LinearType>( n + ".fc_hidden" )->getRequiredMemory( contexts.streams_apart );
            stats += this->template getComponentAs<RmsNormType>( n + ".norm_embedding" )->getRequiredMemory( contexts.hidden );
            stats += this->template getComponentAs<LinearType>( n + ".fc_embedding" )->getRequiredMemory( contexts.hidden );
            stats += this->template getComponentAs<LayerType>( n + ".layer" )->getRequiredMemory( contexts.layer );
            stats += this->template getComponentAs<ResidualType>( n + ".final_mixer" )->getRequiredMemory( contexts.last_stream );
            stats += this->template getComponentAs<LmHeadType>( n + ".lm_head" )->getRequiredMemory( contexts.last_hidden );

            const std::size_t granularity = context.getAllocationGranularity();

            for ( const dim_t elements : { ( config_.getDecodeTokens() + 1 ) * config_.getStreamWidth(),
                                           config_.getDecodeTokens() * config_.getModelDim(), config_.getStreamWidth() } )
            {
                stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( elements ), granularity );
            }

            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( 2 ), granularity );

            if ( const auto indexer = this->template getComponentAs<LayerType>( n + ".layer" )->indexer() )
            {
                const auto& geometry = indexer->getConfig();
                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TPrecision>( geometry.getCompressRatio() * geometry.getHeadDim() ), granularity );
            }

            return stats;
        }

        std::string toString() const override
        {
            return std::format( "Qwen4DraftHead: {}, one full-attention layer over streams {} x {}\n", this->getName(),
                config_.getStreams(), config_.getModelDim() );
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            if ( !streams_ )
                throw std::logic_error( "Qwen4DraftHead: installSharedWorkspace() comes before build()" );

            const Contexts contexts = resolveContexts( context );
            const std::string n = this->getName();
            const auto& w = workspace_;

            norm_hidden_ = this->template getComponentAs<RmsNormType>( n + ".norm_hidden" );
            norm_hidden_->installSharedOutput( w.residual_normed );
            norm_hidden_->build( contexts.stream );

            fc_hidden_ = this->template getComponentAs<LinearType>( n + ".fc_hidden" );
            fc_hidden_->installSharedOutput( streams_ );
            fc_hidden_->build( contexts.streams_apart );

            norm_embedding_ = this->template getComponentAs<RmsNormType>( n + ".norm_embedding" );
            norm_embedding_->installSharedOutput( w.sublayer_input );
            norm_embedding_->build( contexts.hidden );

            fc_embedding_ = this->template getComponentAs<LinearType>( n + ".fc_embedding" );
            fc_embedding_->installSharedOutput( w.mixer_output );
            fc_embedding_->build( contexts.hidden );

            layer_ = this->template getComponentAs<LayerType>( n + ".layer" );
            layer_->installSharedWorkspace( w );
            layer_->build( contexts.layer );

            final_mixer_ = this->template getComponentAs<ResidualType>( n + ".final_mixer" );
            final_mixer_->installSharedOutputs( w.residual_normed, w.residual_down, w.residual_activated, w.residual_up,
                w.sublayer_input, nullptr, nullptr, nullptr );
            final_mixer_->build( contexts.last_stream );

            lm_head_ = this->template getComponentAs<LmHeadType>( n + ".lm_head" );
            lm_head_->build( contexts.last_hidden );

            const auto device = this->getExecutionContext()->getDeviceId();

            kept_streams_ = std::make_shared<TensorType>( device,
                shape_t{ 1, config_.getDecodeTokens() + 1, config_.getStreamWidth() }, n + ".kept_streams" );
            kept_embeddings_ = std::make_shared<TensorType>( device,
                shape_t{ 1, config_.getDecodeTokens(), config_.getModelDim() }, n + ".kept_embeddings" );
            draft_stream_ = std::make_shared<TensorType>( device, shape_t{ 1, 1, config_.getStreamWidth() }, n + ".draft_stream" );

            // The token a step reads and the one it writes, side by side as the log-probability reads a sequence.
            draft_tokens_ = std::make_shared<TokenIndexType>( device, shape_t{ 1, 2 }, n + ".draft_tokens" );
            draft_token_.emplace( draft_tokens_->view( shape_t{ 1, 1 }, 0 ) );
            drafted_token_.emplace( draft_tokens_->view( shape_t{ 1, 1 }, 1 ) );

            indexer_ = layer_->indexer();
            open_block_before_draft_.reset();

            if ( indexer_ )
                open_block_before_draft_.emplace( indexer_->makeOpenBlockCopy() );

            transfer_stream_.reset();
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        using SamplerType = typename OperationTraits<OperationType::SamplingOp, TDeviceType, TPrecision>::type;
        using LogProbabilityType = typename OperationTraits<OperationType::NextTokenLogProbabilityOp, TDeviceType, TPrecision>::type;

        Qwen4Config config_;

        std::shared_ptr<RmsNormType> norm_hidden_{ nullptr };
        std::shared_ptr<LinearType> fc_hidden_{ nullptr };
        std::shared_ptr<RmsNormType> norm_embedding_{ nullptr };
        std::shared_ptr<LinearType> fc_embedding_{ nullptr };
        std::shared_ptr<LayerType> layer_{ nullptr };
        std::shared_ptr<ResidualType> final_mixer_{ nullptr };
        std::shared_ptr<LmHeadType> lm_head_{ nullptr };

        // How many of the vocabulary's first tokens the draft under way chooses among.
        dim_t draft_candidates_{ 0 };

        WorkspaceType workspace_{};
        std::shared_ptr<TensorType> streams_{ nullptr };

        // The target's residual states the head has yet to pair with a token, [1, 1 + decode tokens, n * H]: row 0 the one
        // before the target's position, then a decode pass's; and that pass's token embeddings, [1, decode tokens, H].
        std::shared_ptr<TensorType> kept_streams_{ nullptr };
        std::shared_ptr<TensorType> kept_embeddings_{ nullptr };

        // What the next draft step reads.
        std::shared_ptr<TensorType> draft_stream_{ nullptr };
        std::shared_ptr<TokenIndexType> draft_tokens_{ nullptr };
        std::optional<TokenIndexType> draft_token_;
        std::optional<TokenIndexType> drafted_token_;
        std::optional<Tensor<TensorDataType::INT32, HostReadableStagingMemoryResource<TDeviceType>>> drafted_on_host_;

        std::unique_ptr<SamplerType> sampler_;
        // The same for the vocabulary's first tokens; null where every draft chooses from all of it.
        std::unique_ptr<SamplerType> first_sampler_;
        std::unique_ptr<LogProbabilityType> log_probability_;

        // The layer's indexer, null where the configuration has none, and its open block as a draft found it: on the
        // device, since every draft copies it out and back.
        std::shared_ptr<typename LayerType::IndexerType> indexer_{ nullptr };
        std::optional<TensorType> open_block_before_draft_;

        // Host staging for copyStateOut and copyStateIn, made at the first.
        std::optional<typename StateSnapshot::StreamSnapshot> transfer_stream_;

        struct Contexts
        {
            BuildContext stream;
            BuildContext streams_apart;
            BuildContext hidden;
            BuildContext layer;
            BuildContext last_stream;
            BuildContext last_hidden;
        };

        /// The target's chunk for what a prefill runs, one row for what only a draft step does. The layer never decodes
        /// more than one token: a draft's come one at a time.
        Contexts resolveContexts( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            if ( input_shape.size() != 3 || input_shape[ 0 ] != 1 || input_shape[ 2 ] != config_.getStreamWidth() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4DraftHead '{}': a draft is one sequence's, [1, T, {}]", this->getName(), config_.getStreamWidth() ) );
            }

            const dim_t chunk = context.getPrefillSize();
            const dim_t model_dim = config_.getModelDim();
            const BuildContext layer = context.withDecodeTokens( 1 );
            const BuildContext pooled = layer.withInstalledOutput( true );

            return {
                pooled.withShape( shape_t{ 1, chunk, config_.getStreamWidth() } ),
                pooled.withShape( shape_t{ 1, chunk * config_.getStreams(), model_dim } ),
                pooled.withShape( shape_t{ 1, chunk, model_dim } ),
                pooled,
                pooled.withShape( shape_t{ 1, 1, config_.getStreamWidth() } ),
                layer.withInstalledOutput( false ).withShape( shape_t{ 1, 1, model_dim } ),
            };
        }

        /// Whether the end of a conversation is nearly all tokens a shorter vocabulary has: at most kOthersOfLast of its last
        /// kLastTokens past it. More, as in most languages but English, and drafts would be lost that cost more than the rows.
        [[nodiscard]] bool keepsToFirstTokens( std::span<const std::int32_t> conversation ) const
        {
            constexpr std::size_t kLastTokens = 64;
            constexpr std::ptrdiff_t kOthersOfLast = 8;

            if ( conversation.empty() )
                return false;

            const auto last = conversation.last( std::min( kLastTokens, conversation.size() ) );

            return std::ranges::count_if( last, [&]( std::int32_t token ) { return token >= config_.getDraftVocabulary(); } ) <= kOthersOfLast;
        }

        /// Row @p row of the kept states.
        TensorType keptStream( dim_t row ) const
        {
            return kept_streams_->view( shape_t{ 1, 1, config_.getStreamWidth() }, row * config_.getStreamWidth() );
        }

        /// The layer's input for rows of states and the embeddings of the tokens after them, in the slot the target's first
        /// layer reads: no slot of the layer's own.
        TensorType& combine( const TensorType& stream, const TensorType& embedded, bool is_decode )
        {
            const dim_t rows = stream.shape()[ 1 ];

            const auto project = [&]( LinearType& projection, const TensorType& input ) -> TensorType&
            {
                return is_decode ? projection.decode( input ) : projection.forward( input );
            };

            auto& normed = norm_hidden_->forward( stream );

            ( void )project( *fc_hidden_, normed.view( shape_t{ 1, rows * config_.getStreams(), config_.getModelDim() } ) );

            auto& token = project( *fc_embedding_, norm_embedding_->forward( embedded ) );

            // The states' slot may be this one; they were read above.
            auto repeated = workspace_.after_mixer->view( stream.shape() );
            repeat( token, repeated, this->getExecutionContext() );

            combined_view_.emplace( streams_->view( stream.shape() ) );
            add( *combined_view_, repeated, *combined_view_, this->getExecutionContext() );

            return *combined_view_;
        }

        std::optional<TensorType> combined_view_;

        void takeRows( const TensorType& stream, const TensorType& embedded, dim_t position )
        {
            layer_->takeIntoCache( combine( stream, embedded, false ), position );
        }

        [[nodiscard]] std::size_t streamBytes() const noexcept
        {
            return static_cast<std::size_t>( config_.getStreamWidth() ) * sizeof( float );
        }

        typename StateSnapshot::StreamSnapshot& transferStream()
        {
            if ( !transfer_stream_ )
            {
                transfer_stream_.emplace( this->hostReadableStagingDeviceId(), draft_stream_->shape(),
                    this->getName() + ".stream_transfer" );
            }

            return *transfer_stream_;
        }

        void requireBuilt( const char* caller ) const
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( std::format( "Qwen4DraftHead '{}': {} before build", this->getName(), caller ) );
        }

        void requireStateBytes( std::size_t given, std::size_t expected ) const
        {
            if ( given != expected )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4DraftHead '{}': {} bytes given for a state that takes {}", this->getName(), given, expected ) );
            }
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t model_dim = config_.getModelDim();

            // Unit offset: Qwen's norms scale by (1 + weight). The states are normed a stream at a time.
            this->addComponent( std::make_shared<RmsNormType>( n + ".norm_hidden", RmsNormConfig( shape_t{ config_.getStreamWidth() } )
                .withEpsilon( config_.getRMSNormEpsilon() ).withBias( false ).withUnitOffset( 1.0f ).withGroupSize( model_dim ) ) );
            this->addComponent( std::make_shared<RmsNormType>( n + ".norm_embedding", RmsNormConfig( shape_t{ model_dim } )
                .withEpsilon( config_.getRMSNormEpsilon() ).withBias( false ).withUnitOffset( 1.0f ) ) );

            this->addComponent( std::make_shared<LinearType>( n + ".fc_hidden", LinearConfig( model_dim, model_dim ).withBias( false ) ) );
            this->addComponent( std::make_shared<LinearType>( n + ".fc_embedding", LinearConfig( model_dim, model_dim ).withBias( false ) ) );

            // Past the target's layers, none of which it is: no per-layer embedding.
            this->addComponent( std::make_shared<LayerType>( n + ".layer", config_, config_.getNumLayers() ) );
            this->addComponent( std::make_shared<ResidualType>( n + ".final_mixer", config_.getFinalMixerConfig() ) );
            this->addComponent( std::make_shared<LmHeadType>( n + ".lm_head",
                LinearConfig( model_dim, config_.getVocabSize() ).withBias( false ) ) );
        }
    };
}
