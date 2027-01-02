/**
 * @file Qwen4.ixx
 * @brief Qwen 4 decoder-only transformer network over the n-stream residual state (inference: prefill + decode).
 *
 * See Specifications/Dnn/Models/Qwen4/Qwen4.md 3 and Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase C step 6.
 */

export module Dnn.Components.Qwen4Transformer;

import std;
import Dnn.Components.Qwen4Config;
import Dnn.Components.Qwen4AttentionBlock;
import Dnn.Components.Qwen4DeltaNetBlock;
import Dnn.Components.Qwen4DraftHead;
import Dnn.Components.Qwen4RotaryPositions;
import Dnn.Components.Qwen4VisionTower;
import Dnn.Components.Qwen4VisionTowerConfig;
import Dnn.PlacedImage;
import Dnn.ImageWeightsPlacement;
import Dnn.Components.ITransformerBlock;

import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.LanguageModelNetwork;
import Dnn.PromptChunks;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.RuntimeMode;
import Dnn.Components.TokenEmbedding;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.Components.PerLayerEmbedding;
import Dnn.Components.GatedResidual;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.Linear;
import Dnn.ActivationType;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;
import Compute.CpuMemoryResource;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceId;
import Compute.DeviceTypeTraits;
import Compute.GqaState;
import Compute.GqaWorkspace;
import Compute.LentCacheRows;
import Dnn.Components.Qwen4BlockWorkspace;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Serialization.ModelArchive;
import Serialization.Mode;
import Serialization.Metadata;
import Serialization.WeightsReader;
import Serialization.PackageFiles;
import Serialization.Tensor;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief Qwen 4 transformer (decoder-only) for autoregressive inference.
     *
     * Graph: TokenEmbedding, repeated into the n streams -> per layer, its per-layer embedding where it has one, then
     * [Qwen4AttentionBlock | Qwen4DeltaNetBlock] -> the read-only final mixer -> Linear (lm_head). The final mixer's
     * norm is the only norm before the head; Qwen 4 has no separate final norm.
     *
     * A layer's per-layer embedding is its block's child `ple`, as the converter names it, and the network runs it
     * before the block's step because it reads the token ids. With its n-gram table in a file (TTableResidency File),
     * mapNgramTables() names the directory the tables are in, and onPrepareDecode() reads each decode step's rows
     * outside the recorded step (Dnn/Models/Qwen4/Qwen4-MoE.md 8, step 7).
     *
     * With routed experts in pinned host memory, a prefill chunk of at least kMinimumStreamedTokens copies each layer's
     * host experts to one of two device slots, the next layer but one copying while the next computes
     * (Dnn/Models/Qwen4/Qwen4-MoE.md 6, *Prefill streams*); a shorter one, and a decode of several tokens, copies only the
     * experts it is routed to, each once, and a decode step reads them in place.
     *
     * Each full-attention layer attends the keys its indexer selects (Qwen4.md 3.3). Prefix reuse is a return to the
     * position savePosition() kept: the DeltaNet layers, the per-layer embeddings and the indexers' open blocks put back
     * their host copies, and the attention caches rewind positionally.
     *
     * The rows of the KV caches no conversation has reached hold copies of those experts, so a short conversation reads more
     * of them from the device than the plan has room for (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1). Every pass that writes rows claims them
     * first (claimCacheRows), which takes the copies out of their way.
     *
     * With a vision tower (addVisionTower), a prefill puts an image's soft tokens in the place of its positions' embeddings,
     * and every token turns by the position the prompt's images give it (Qwen4RotaryPositions). Images attend causally, as
     * text does, so a chunk may end inside one.
     *
     * With a draft head (addDraftHead), every pass hands the head its rows, and draftTokensWhileSure() proposes the next
     * tokens for decodeTokens() to check (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7).
     *
     * @tparam TExpertQuantization The routed banks' weight policy.
     * @tparam TTableResidency     Where the per-layer embeddings' n-gram tables are held: on the device, or each in its
     *         own file beside the weights (NgramEmbedding).
     * @tparam TKvCachePolicy      How the full-attention layers' caches hold their keys and values (Qwen4AttentionBlock).
     * @tparam TDenseQuantization  The weight policy of the attention, DeltaNet and shared-expert projections and of the
     *         output head. Every other weight, the tables included, holds the activation precision (Dnn/Models/Qwen4/Qwen4-MoE.md
     *         9, decision 2).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device, KvCachePolicy TKvCachePolicy = NoKvCompression,
        WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4Transformer : public LanguageModelNetwork<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using NetworkBase = LanguageModelNetwork<TDeviceType, TPrecision>;
        using ExpertQuantization = TExpertQuantization;
        using DenseQuantization = TDenseQuantization;
        using TensorType = Tensor<TPrecision, MR>;

        // Host-resident where the device's memory is separate from the host's, as Qwen 3.8's: a gather, never a multiply.
        static constexpr EmbeddingTableResidency kEmbeddingTableResidency =
            DeviceTypeTraits<TDeviceType>::memory_separate_from_host
            ? EmbeddingTableResidency::Host : EmbeddingTableResidency::Device;

        using TokenEmbeddingType = TokenEmbedding<TDeviceType, dtype_t::INT32, TPrecision, NoWeightQuant, kEmbeddingTableResidency>;
        using LmHeadLinearType = Linear<TDeviceType, TPrecision, TDenseQuantization>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using AttentionBlockType = Qwen4AttentionBlock<TDeviceType, TPrecision, TExpertQuantization, TTableResidency, TKvCachePolicy,
            TDenseQuantization>;
        using DeltaNetBlockType = Qwen4DeltaNetBlock<TDeviceType, TPrecision, TExpertQuantization, ActivationType::Sigmoid,
            TTableResidency, TDenseQuantization>;
        using PerLayerEmbeddingType = PerLayerEmbedding<TDeviceType, TPrecision, TTableResidency>;
        using ExpertBankType = typename DeltaNetBlockType::FeedForwardType::ExpertsType;
        using DraftHeadType = Qwen4DraftHead<TDeviceType, TPrecision, TExpertQuantization, TTableResidency, TKvCachePolicy,
            TDenseQuantization>;

        /// The vision tower computes in BF16 on every device, whatever the decoder does: its weights are BF16.
        static constexpr TensorDataType kImagePrecision = TensorDataType::BF16;

        using VisionTowerType = Qwen4VisionTower<TDeviceType, kImagePrecision>;

        /// Whether an image's tokens turn by their row and column wherever a position is read: the rotary embedding and the
        /// key selection.
        static constexpr bool kImageRowsTurn =
            OperationTraits<OperationType::RopeOp, TDeviceType, TPrecision>::type::kReadsRotaryPositions
            && OperationTraits<OperationType::QsaIndexerOp, TDeviceType, TPrecision>::type::kReadsRotaryPositions;

        /// Where an image can be read: where the device has the vision tower's attention and layer normalization as well.
        static constexpr bool kImagesRun = kImageRowsTurn
            && OperationSupported<OperationType::VisionAttentionOp, TDeviceType, kImagePrecision, void>
            && OperationSupported<OperationType::LayerNormOp, TDeviceType, kImagePrecision, void>;

        /// Whether the vision tower's weights can wait in host memory: where images are read and memory is apart from the host's.
        static constexpr bool kImageWeightsWaitInHost =
            kImagesRun && requires { typename DeviceTypeTraits<TDeviceType>::weight_staging; };

        /// Whether a prefill can copy split banks' host experts to the device: Q4_0 on CUDA.
        static constexpr bool kStagesExperts = ExpertBankType::kStagesExperts;

        /// Whether decode can move experts between device and host memory: Q4_0 on CUDA.
        static constexpr bool kTradesExperts = ExpertBankType::kTradesExperts;

        /// The tokens decoded between two choices of the experts to move, replayed at every value from 1 to 96
        /// (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1, *The exchange's interval*).
        static constexpr dim_t kExpertTradeInterval = 32;

        /// The rows a pass claims past those it writes: a draft's steps write a few, and most decode steps then find their rows
        /// claimed.
        static constexpr dim_t kRowsClaimedAhead = 256;

        /// Where a draft head runs: its rows go into its cache alone, which CUDA's and Metal's attention do.
        static constexpr bool kDraftHeadRuns = TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal;

        /// The fewest tokens a prefill chunk copies every host expert at, by the copy engine; a shorter chunk copies only
        /// the experts it is routed to (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F step 2). One token is a decode step.
        static constexpr dim_t kMinimumStreamedTokens = 512;

        static constexpr bool kTablesInFiles = ( TTableResidency == EmbeddingTableResidency::File );
        using TransformerBlockType = ITransformerBlock<TDeviceType, TPrecision>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;
        using PromptChunksType = PromptChunks<TDeviceType, TPrecision>;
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

        ~Qwen4Transformer() override
        {
            waitForExpertCopies();
        }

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
            return prefillFrom( input, 0 );
        }

        /**
         * @brief Prefill from @p start_offset, the positions before it already held (prompt-prefix reuse).
         *
         * @p input is the whole prompt, so a token's index is its position. Above 0, the DeltaNet layers, the per-layer
         * embeddings and the indexers go on from the state they hold, so it is correct only after a rewind to the saved
         * position put that state back.
         *
         * @param input        Token ids [B, T].
         * @param start_offset The first position to prefill, inside the prompt.
         * @return Logits [B, 1, vocab] for the last position.
         */
        TensorType& prefillFrom( const TokenIndexType& input, dim_t start_offset ) override
        {
            return prefillWithImages( input, start_offset, {} );
        }

        /**
         * @brief prefillFrom() for a prompt with images in it.
         *
         * @p start_offset, the end of @p input and a chunk's may each lie inside an image. Every image of the prompt is given,
         * those before @p start_offset too, since the positions of the tokens after them follow from them.
         *
         * @throws std::logic_error When there are images and addVisionTower() was not called.
         */
        TensorType& prefillWithImages( const TokenIndexType& input, dim_t start_offset, std::span<const PlacedImage> images ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4Transformer must be built before calling prefill()." );

            const dim_t B = input.shape()[ 0 ];
            const dim_t T_prompt = input.shape()[ 1 ];

            if ( start_offset < 0 || start_offset >= T_prompt )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::prefillFrom: start_offset {} must lie inside the prompt (length {})", start_offset, T_prompt ) );
            }

            if ( !images.empty() )
                requireImagesRead( B );

            if ( start_offset == 0 )
                undecided_ = {};

            // Before the positions are set: the tokens it takes in are the last prompt's.
            takeDecodedTokens( start_offset );
            setRotaryPositions( images );
            this->discardSavedPositionsAt( start_offset );

            // One that a prefill ended by an exception left behind.
            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->dropReadAhead();
            }

            // A prefill copies whole host stacks to the staging slots, which trades have changed since they last held one.
            if constexpr ( kTradesExperts )
            {
                if ( expert_trader_ )
                {
                    expert_trader_->finish();
                    expert_staging_->forget();
                }
            }

            // The whole prompt's rows at once. Those past it that an earlier conversation claimed hold copies again.
            claimCacheRows( T_prompt, true );

            TensorType* last_stream = nullptr;
            dim_t T_last = 0;

            prompt_chunks_.begin();

            for ( dim_t offset = start_offset; offset < T_prompt; offset += T_last )
            {
                T_last = std::min<dim_t>( prefill_chunk_size_, T_prompt - offset );

                requireRowsClaimed( offset + T_last );

                const auto chunk_input = prompt_chunks_.chunk( input, offset, T_last, exec_context_.get() );

                // The first two layers' copies run under the embedding and the first layer's mixer.
                if constexpr ( kStagesExperts )
                {
                    if ( expert_staging_ && expert_staging_->streams( B * T_last ) )
                        expert_staging_->begin();
                }

                TensorType* stream = &embedStreams( chunk_input, B, T_last, offset, images );

                for ( std::size_t i = 0; i < blocks_.size(); ++i )
                {
                    if ( embeddings_[ i ] )
                    {
                        stream = &embeddings_[ i ]->prefill( *stream, chunk_input, offset );

                        // The next chunk's rows come off the drive while the device computes this one.
                        if ( const dim_t next = offset + T_last; next < T_prompt )
                        {
                            embeddings_[ i ]->readAhead( prompt_chunks_.chunk( input, next,
                                std::min<dim_t>( prefill_chunk_size_, T_prompt - next ), exec_context_.get() ) );
                        }
                    }

                    stream = &blocks_[ i ]->prefill( *stream, offset );
                }

                if ( draft_head_ )
                    draft_head_->prefill( *stream, *embedded_ptr_, offset );

                last_stream = stream;
            }

            // The head reads the last position only: a whole chunk of logit rows is the vocabulary times the chunk. Each
            // sequence's row is a decode's.
            const auto last_rows = prompt_chunks_.lastRows( *last_stream, exec_context_.get() );

            logits_ptr_ = &lm_head_->decode( final_mixer_->decodeTokens( last_rows ) );

            this->setCachedLength( T_prompt );

            return *logits_ptr_;
        }

    protected:

        TensorType& onDecode( const TokenIndexType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4Transformer must be built before calling decode()." );

            this->discardSavedPositionsAt( position );

            const dim_t B = input.shape()[ 0 ];
            TensorType* stream = &embedStreams( input, B, 1 );

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                if ( embeddings_[ i ] )
                    stream = &embeddings_[ i ]->decode( *stream, input, position );

                stream = &blocks_[ i ]->decode( *stream, position );
            }

            if ( draft_head_ )
                draft_head_->keepDecoded( *stream, *embedded_ptr_ );

            logits_ptr_ = &lm_head_->decode( final_mixer_->decodeTokens( *stream ) );

            return *logits_ptr_;
        }

        /**
         * @brief decode() for T tokens in a row (Gemma4Mtp.md 4.7): every block's multi-token decode, then the final
         *        mixer and the head through Linear::decode, so each row is a decode's.
         *
         * No carried state takes several tokens in: they are undecided until a rewind, or the next pass, says how many
         * stay (takeDecodedTokens). Called or replayed, onPrepareDecode notes them.
         */
        TensorType& onDecodeTokens( const TokenIndexType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4Transformer must be built before calling decodeTokens()." );

            // The number of tokens is checked before the pass, in onPrepareDecode.
            requireOneSequence( input );

            const dim_t tokens = input.shape()[ 1 ];

            this->discardSavedPositionsAt( position );

            TensorType* stream = &embedStreams( input, 1, tokens );

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                if ( embeddings_[ i ] )
                {
                    stream = tokens > 1 ? &embeddings_[ i ]->decodeTokens( *stream, input, position )
                        : &embeddings_[ i ]->decode( *stream, input, position );
                }

                stream = &blocks_[ i ]->decodeTokens( *stream, position );
            }

            if ( draft_head_ )
                draft_head_->keepDecoded( *stream, *embedded_ptr_ );

            logits_ptr_ = &lm_head_->decode( final_mixer_->decodeTokens( *stream ) );

            return *logits_ptr_;
        }

        /// What a decode of one token or several needs first: the carried state brought to its position, each per-layer
        /// embedding's n-gram rows, of a table in its file, and for several tokens the staging slots their host experts
        /// are copied into. The self-check calls it twice for one pass, and the second finds its own tokens undecided
        /// from that position, none of them taken.
        void onPrepareDecode( const TokenIndexType& input, dim_t position ) override
        {
            const dim_t tokens = input.shape()[ 1 ];

            if ( tokens > config_.getDecodeTokens() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::decodeTokens: {} tokens, and this network was built for at most {} "
                    "(Qwen4Config::withDecodeTokens)", tokens, config_.getDecodeTokens() ) );
            }

            if ( tokens > 1 )
                requireOneSequence( input );

            takeDecodedTokens( position );

            if ( tokens > 1 || draft_head_ )
                undecided_ = UndecidedTokens{ position, tokens };

            if ( const dim_t end = position + tokens; end + config_.getDecodeTokens() > claimed_rows_ )
                claimCacheRows( end, false );

            requireRowsClaimed( position + tokens );

            // One bank's call takes the slots for every layer's.
            if constexpr ( kStagesExperts )
            {
                if ( tokens > 1 && expert_staging_ )
                    expertBank( 0 )->prepareDecodeTokens();
            }

            if constexpr ( kTablesInFiles )
            {
                for ( auto* embedding : embeddings_ )
                {
                    if ( embedding )
                        embedding->prepareDecode( input );
                }
            }
        }

        dim_t onDraftWhileSure( TokenIndexType& tokens, dim_t position, float sure_to_keep, float sure_to_go_on,
            std::span<const std::int32_t> conversation, const std::function<void()>& while_drafting ) override
        {
            if ( !draft_head_ || !this->isBuilt() )
                throw std::logic_error( "Qwen4Transformer::draftTokensWhileSure: this network has no draft head" );

            const dim_t length = tokens.shape()[ 1 ];

            if ( tokens.shape()[ 0 ] != 1 || length < 2 || length > config_.getDecodeTokens() || position < 1 )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::draftTokensWhileSure: tokens [{}, {}] at position {}; one sequence of 2 to {} tokens, "
                    "the decode tokens this network was built for, after at least one token", tokens.shape()[ 0 ], length,
                    position, config_.getDecodeTokens() ) );
            }

            takeDecodedTokens( position );
            draft_head_->startDraft( tokens.view( shape_t{ 1, 1 }, 0 ), conversation );

            dim_t drafted = 0;
            float sure = 1.0f;

            // The tokens the checking pass will read n-gram rows for, each asked for while the step after it runs.
            std::vector<std::int32_t> ngrams( conversation.end() - std::min( std::ssize( conversation ), kNgramTokens ), conversation.end() );

            while ( drafted + 1 < length )
            {
                // The head's row for a token is the one before the token's own.
                const dim_t row = position - 1 + drafted;
                requireRowsClaimed( row + 1 );

                ( void )this->draftStep( draft_head_->draftToken(), row, draft_head_->draftCandidates(), [ & ]() -> TokenIndexType&
                {
                    return draft_head_->decode( token_embedding_->forward( draft_head_->draftToken() ), row );
                } );

                if ( !ngrams.empty() )
                {
                    draft_head_->readDraftedToken();
                    prefetchNgramRows( ngrams );
                }

                if ( drafted == 0 && while_drafting )
                    while_drafting();

                exec_context_->synchronize();

                sure *= draft_head_->draftProbability();

                // Not a number is unsure as well.
                if ( !( sure >= sure_to_keep ) )
                    break;

                TokenIndexType slot = tokens.view( shape_t{ 1, 1 }, ++drafted );
                draft_head_->acceptDraft( slot );

                if ( !( sure >= sure_to_go_on ) )
                    break;

                if ( !ngrams.empty() )
                    ngrams.push_back( draft_head_->draftedToken() );
            }

            draft_head_->endDraft();

            return drafted;
        }

        // More than any n-gram reaches back over.
        static constexpr std::ptrdiff_t kNgramTokens = 16;

        /// Ask the drive for the rows the per-layer embeddings read for the last of @p tokens.
        void prefetchNgramRows( std::span<const std::int32_t> tokens )
        {
            if constexpr ( kTablesInFiles )
            {
                for ( auto* embedding : embeddings_ )
                {
                    if ( embedding )
                        embedding->prefetchRowsOfLast( tokens );
                }
            }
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
            // A copy back from these may still be on the stream.
            exec_context_->synchronize();

            held_deltanet_state_.clear();
            held_deltanet_state_.shrink_to_fit();
            held_embedding_state_.clear();
            held_embedding_state_.shrink_to_fit();
        }

        /**
         * @brief Return to a position inside the last decode of several tokens, or to a saved one, all or nothing.
         *
         * No other position is accepted: the DeltaNet layers and the per-layer embeddings carry summaries that cannot
         * drop a suffix, and the indexers reuse their open block's slots. Tokens still undecided are in none of them, so
         * the ones before the position are taken in and the rest forgotten; at a saved position each puts back the copy
         * savePosition took. The attention caches are asked first, since their answer changes nothing.
         */
        bool onRewindKvCache( dim_t position, dim_t cached_length ) override
        {
            if ( undecided_.reaches( position ) )
            {
                for ( auto* block : attention_blocks_ )
                {
                    if ( !block->canRewindTo( position, cached_length ) )
                        return false;
                }

                advanceStateTo( position );

                return true;
            }

            const auto which = std::ranges::find_if( kSavedPositions,
                [&]( SavedPosition kept ) { return this->savedPosition( kept ) == position; } );

            if ( position < 0 || which == kSavedPositions.end() )
                return false;

            const SavedCopies& copies = saved_[ indexOf( *which ) ];

            for ( auto* block : attention_blocks_ )
            {
                if ( !block->canRewindTo( position, cached_length ) )
                    return false;
            }

            for ( std::size_t i = 0; i < attention_blocks_.size(); ++i )
            {
                if ( !attention_blocks_[ i ]->rewindToSnapshot( position, cached_length, copies.attention.at( i ) ) )
                {
                    throw std::logic_error( std::format(
                        "Qwen4Transformer: layer cache refused a rewind to {} it had accepted", position ) );
                }
            }

            for ( std::size_t i = 0; i < deltanet_blocks_.size(); ++i )
                deltanet_blocks_[ i ]->restoreState( copies.deltanet.at( i ) );

            std::size_t saved = 0;

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->restoreState( copies.embeddings.at( saved++ ) );
            }

            if ( draft_head_ )
                draft_head_->restoreState( copies.draft_head.value() );

            undecided_ = {};

            return true;
        }

        /// Copy to the host what a return to the position needs: each DeltaNet layer's state, each per-layer embedding's
        /// history and window, and each indexer's open block. Not waited for: a wait here is a wait for the first token.
        bool onSavePosition( dim_t position, SavedPosition which ) override
        {
            takeDecodedTokens( position );

            SavedCopies& copies = saved_[ indexOf( which ) ];

            if ( copies.empty() )
            {
                for ( auto* block : deltanet_blocks_ )
                    copies.deltanet.push_back( block->makeStateSnapshot() );

                for ( auto* block : attention_blocks_ )
                    copies.attention.push_back( block->makeStateSnapshot() );

                for ( auto* embedding : embeddings_ )
                {
                    if ( embedding )
                        copies.embeddings.push_back( embedding->makeStateSnapshot() );
                }

                if ( draft_head_ )
                    copies.draft_head.emplace( draft_head_->makeStateSnapshot() );
            }

            for ( std::size_t i = 0; i < deltanet_blocks_.size(); ++i )
                deltanet_blocks_[ i ]->snapshotState( copies.deltanet[ i ] );

            for ( std::size_t i = 0; i < attention_blocks_.size(); ++i )
                attention_blocks_[ i ]->snapshotState( copies.attention[ i ] );

            std::size_t saved = 0;

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->snapshotState( copies.embeddings[ saved++ ] );
            }

            if ( draft_head_ )
                draft_head_->snapshotState( *copies.draft_head );

            return true;
        }

        /// Each layer's cache rows or carried state, its per-layer embedding's with it, and the draft head's after them; the
        /// copies kept for a return to the saved positions move out with them.
        void onSaveState( ModelState& state ) override
        {
            const dim_t length = this->cachedLength();
            takeDecodedTokens( length );

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
                blocks_[ i ]->copyStateOut( length, this->layerBuffer( state, i, blocks_[ i ]->stateBytes( length ) ) );

            if ( draft_head_ )
                draft_head_->copyStateOut( length, this->layerBuffer( state, blocks_.size(), draft_head_->stateBytes( length ) ) );

            for ( const SavedPosition which : kSavedPositions )
                state.saved_position_layers[ indexOf( which ) ] = takeSavedPosition( which );
        }

        void onRestoreState( ModelState& state ) override
        {
            const dim_t length = state.cached_length;
            undecided_ = {};
            setRotaryPositions( state.cached_images );

            claimCacheRows( length, true );
            requireRowsClaimed( length );

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
                blocks_[ i ]->copyStateIn( length, this->savedLayer( state, i, blocks_[ i ]->stateBytes( length ) ) );

            if ( draft_head_ )
                draft_head_->copyStateIn( length, this->savedLayer( state, blocks_.size(), draft_head_->stateBytes( length ) ) );

            // The copies the network held for another conversation go to the state, spent.
            for ( const SavedPosition which : kSavedPositions )
            {
                auto held = takeSavedPosition( which );
                giveSavedPosition( which, std::move( state.saved_position_layers[ indexOf( which ) ] ) );
                state.saved_position_layers[ indexOf( which ) ] = std::move( held );
            }
        }

    public:

        // ====================================================================
        // The draft head (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7)
        // ====================================================================

        /**
         * @brief Build the checkpoint's draft head beside the layers: a child of this network, priced and built with it.
         *
         * Before build(), and before placeExpertsOnDevice(), which places the head's experts with the layers'. The
         * network's configuration must allow decodeTokens() of the draft plus the token before it
         * (Qwen4Config::withDecodeTokens), since that is how a draft is checked.
         *
         * @throws std::logic_error      when built already, or a head was added before.
         * @throws std::invalid_argument when the configuration allows fewer than two decode tokens.
         */
        void addDraftHead() requires ( kDraftHeadRuns )
        {
            if ( this->isBuilt() || draft_head_ != nullptr )
                throw std::logic_error( "Qwen4Transformer::addDraftHead: before build(), once" );

            if ( config_.getDecodeTokens() < 2 )
            {
                throw std::invalid_argument(
                    "Qwen4Transformer::addDraftHead: the network decodes one token at a time (Qwen4Config::withDecodeTokens), "
                    "so it cannot check a draft" );
            }

            draft_head_ = std::make_shared<DraftHeadType>( this->getName() + ".drafter", config_ );

            this->addComponent( draft_head_ );
        }

        /// Whether a draft head was added.
        [[nodiscard]] bool hasDraftHead() const noexcept
        {
            return draft_head_ != nullptr;
        }

        /// Load the draft head's own weights file.
        void loadDraftHeadParameters( WeightsReader& reader )
        {
            if ( draft_head_ == nullptr )
                throw std::logic_error( "Qwen4Transformer::loadDraftHeadParameters: no draft head was added" );

            draft_head_->loadParameters( reader );

            fillExpertCopies( config_.getNumLayers(), config_.getNumLayers() + 1 );
        }

        // ====================================================================
        // Images (Dnn/Models/Qwen4/Qwen4-MoE.md 2.1)
        // ====================================================================

        /**
         * @brief Build the checkpoint's vision tower beside the layers, priced and built with this network, before build().
         *
         * @param tower_config The tower's geometry, Qwen4VisionTowerConfig::fromMetadata() of its weights, and the most soft
         *                     tokens an image is given.
         * @param placement    Where the tower's weights wait between images. In either place the tower computes in the
         *                     blocks' workspace, which is idle whenever a chunk is embedded.
         * @throws std::logic_error      When built already, or a tower was added before.
         * @throws std::invalid_argument When the tower is another model's.
         */
        void addVisionTower( const Qwen4VisionTowerConfig& tower_config,
            ImageWeightsPlacement placement = ImageWeightsPlacement::Device ) requires ( kImagesRun )
        {
            if ( this->isBuilt() || vision_tower_ != nullptr )
                throw std::logic_error( "Qwen4Transformer::addVisionTower: before build(), once" );

            if ( tower_config.getModelDim() != config_.getModelDim() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::addVisionTower: the image weights are for a model of width {}, and this one's is {}",
                    tower_config.getModelDim(), config_.getModelDim() ) );
            }

            // The last pair of each: the axes are interleaved time, row, column.
            if ( std::max( 3 * tower_config.getRowPairs() - 2, 3 * tower_config.getColumnPairs() - 1 ) >= config_.getRotaryDim() / 2 )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::addVisionTower: {} pairs turn by an image's row and {} by its column, and a head turns {}",
                    tower_config.getRowPairs(), tower_config.getColumnPairs(), config_.getRotaryDim() / 2 ) );
            }

            vision_tower_ = std::make_shared<VisionTowerType>(
                this->getName() + ".vision_tower", tower_config, exec_context_.get(), placement );
        }

        /// Whether a vision tower was added, and so whether a prompt may hold images.
        [[nodiscard]] bool hasVisionTower() const noexcept
        {
            // By the raw pointer: an operator looked up on the shared one completes the tower's type where it has no operations.
            return vision_tower_.get() != nullptr;
        }

        /// Load the vision tower's own weights file.
        void loadImageParameters( WeightsReader& reader ) requires ( kImagesRun )
        {
            if ( vision_tower_ == nullptr )
                throw std::logic_error( "Qwen4Transformer::loadImageParameters: no vision tower was added" );

            embedded_image_.reset();
            vision_tower_->loadParameters( reader );
        }

        // ====================================================================
        // KV-cache and carried state
        // ====================================================================

        /**
         * @brief Map each per-layer embedding's n-gram table from the package's @p files, before the first prefill.
         *
         * Each table is the converter's `ngram_table.tf_layer_<i>.safetensors` (--ngram-table-files), named for the
         * layer whose embedding reads it.
         *
         * @param files The package's files, found by name.
         * @throws std::runtime_error    when the package has no table for a layer.
         * @throws std::invalid_argument when a table file is not the one its configuration describes (NgramEmbedding).
         */
        void mapNgramTables( const PackageFiles& files ) requires kTablesInFiles
        {
            for ( const dim_t layer : config_.getPerLayerEmbeddingLayers() )
            {
                const std::optional<std::filesystem::path> found = files.find( ngramTableFileName( layer ) );

                if ( !found )
                {
                    throw std::runtime_error( std::format( "Qwen4Transformer: {} has no n-gram table '{}'",
                        files.describe(), ngramTableFileName( layer ) ) );
                }

                const std::filesystem::path& file = *found;

                if ( config_.isFullAttentionLayer( layer ) )
                    this->template getComponentAs<AttentionBlockType>( blockName( layer ) )->perLayerEmbedding()->mapTable( file );
                else
                    this->template getComponentAs<DeltaNetBlockType>( blockName( layer ) )->perLayerEmbedding()->mapTable( file );
            }
        }

        /**
         * @brief Hold some routed experts of every layer in device memory and the rest in pinned host memory, before
         *        build() (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F). Where an expert is read from changes nothing the network
         *        computes.
         *
         * @param count   Experts a layer on the device, the same number in every layer.
         * @param ranking Every layer's experts, the first to be held first: [layers, experts], row by row. The device
         *                holds the first @p count of each row, and the copies in the KV caches' empty rows begin with the
         *                next. Empty holds the lowest-numbered. A row more ranks a draft head's experts, which without
         *                it begin with the lowest-numbered until tradeExperts() moves them.
         * @throws std::invalid_argument for a count past the experts a layer has, a ranking of another size or with an
         *         expert out of range or repeated among those held, or an expert format whose bank holds every expert on
         *         the device.
         */
        void placeExpertsOnDevice( dim_t count, std::span<const std::int32_t> ranking = {} )
        {
            if ( count < 0 || count > config_.getNumExperts() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer: {} experts on the device; a layer has {}", count, config_.getNumExperts() ) );
            }

            const dim_t ranked = config_.getNumLayers() * config_.getNumExperts();

            if ( !ranking.empty() && std::ssize( ranking ) != ranked && std::ssize( ranking ) != ranked + config_.getNumExperts() )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer: a ranking of {} experts; {} layers of {} have {}, and a draft head {} more", ranking.size(),
                    config_.getNumLayers(), config_.getNumExperts(), ranked, config_.getNumExperts() ) );
            }

            expert_ranking_.assign( ranking.begin(), ranking.end() );

            const auto firstRanked = [&]( dim_t bank )
            {
                std::vector<dim_t> experts( static_cast<std::size_t>( count ) );

                if ( const std::span<const std::int32_t> row = rankingOf( bank ); !row.empty() )
                    std::ranges::copy( row.first( static_cast<std::size_t>( count ) ), experts.begin() );
                else
                    std::iota( experts.begin(), experts.end(), dim_t{ 0 } );

                return experts;
            };

            for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
                expertBank( layer )->placeOnDevice( firstRanked( layer ) );

            if ( draft_head_ )
                draft_head_->experts()->placeOnDevice( firstRanked( config_.getNumLayers() ) );
        }

        /// The bytes of each allocation the vision tower pins, which build() makes last: none where its weights are on the device.
        [[nodiscard]] std::vector<std::size_t> hostImageBlocks( [[maybe_unused]] const BuildContext& context ) const
        {
            if constexpr ( kImagesRun )
            {
                if ( vision_tower_ )
                    return vision_tower_->pinnedHostBlocks( imageContext( context ) );
            }

            return {};
        }

        /// The bytes of each allocation that holds experts in host memory at the current placement, in the order build()
        /// makes them: every layer's, then the draft head's.
        [[nodiscard]] std::vector<std::size_t> hostExpertBlocks() const
        {
            std::vector<std::size_t> blocks;

            const auto append = [&blocks]( const std::vector<std::size_t>& stacks )
                { blocks.insert( blocks.end(), stacks.begin(), stacks.end() ); };

            for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
                append( expertBank( layer )->hostStackBytes() );

            if ( draft_head_ )
                append( draft_head_->experts()->hostStackBytes() );

            return blocks;
        }

        /**
         * @brief Count @p tokens decoded, and move the experts decode uses most into device memory in the background, in
         *        exchange for ones used less or as copies in the KV caches' empty rows (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1); between two
         *        decode passes, never during a prefill.
         *
         * It never waits: copies start here and complete while later passes run. Where an expert is read from changes no
         * result. Does nothing where every expert is on the device.
         */
        void tradeExperts( dim_t tokens )
        {
            if constexpr ( kTradesExperts )
            {
                if ( expert_trader_ )
                {
                    // Rows the next claim takes before copies chosen from here on, or at the choice after, would land: the
                    // experts there are found another place now, while they are still read.
                    const bool closes_soon = this->cachedLength() + config_.getDecodeTokens() + 2 * kExpertTradeInterval > claimed_rows_;

                    expert_trader_->advance( tokens, closes_soon ? claimed_rows_ + kRowsClaimedAhead : claimed_rows_ );
                }
            }
        }

        /// The experts tradeExperts() has moved into device memory since build(), over every layer and the draft head.
        [[nodiscard]] dim_t expertsTraded() const noexcept
        {
            if constexpr ( kTradesExperts )
                return expert_trader_ ? expert_trader_->traded() : 0;
            else
                return 0;
        }

        /// The experts decode reads from copies in the KV caches' empty rows, over every layer and the draft head.
        [[nodiscard]] dim_t expertsCopied() const noexcept
        {
            if constexpr ( kTradesExperts )
                return expert_trader_ ? expert_trader_->copies() : 0;
            else
                return 0;
        }

        /// Whether layer @p layer's device stack holds @p expert; a copy in a KV cache's empty rows does not count.
        bool isExpertOnDevice( dim_t layer, dim_t expert ) const
        {
            return expertBank( layer )->isExpertOnDevice( expert );
        }

        /// The converter's name for the file holding layer @p layer's n-gram table.
        static std::string ngramTableFileName( dim_t layer )
        {
            return std::format( "ngram_table.tf_layer_{}.safetensors", layer );
        }

        /// The file beside the weights that ranks each layer's experts by use, written by make_expert_ranking.py.
        static constexpr std::string_view kExpertRankingFileName = "expert_ranking.safetensors";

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

            if ( draft_head_ )
                draft_head_->resetKvCache();

            undecided_ = {};
            claimCacheRows( 0, true );
            this->setCachedLength( 0 );
            this->discardDecodeRecordings();
        }

        // ====================================================================
        // Accessors / Diagnostics
        // ====================================================================

        /// The components' parameters and the vision tower's, which is not one of them.
        dim_t parameterCount() const override
        {
            dim_t count = NetworkBase::parameterCount();

            if constexpr ( kImagesRun )
            {
                if ( vision_tower_ )
                    count += vision_tower_->parameterCount();
            }

            return count;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            if constexpr ( kImagesRun )
            {
                if ( vision_tower_ )
                    stats += vision_tower_->getMemoryStats();
            }

            if ( streams_ )
                stats.device_state_bytes += occupiedTensorBytes( *streams_ );

            stats.device_state_bytes += prompt_chunks_.deviceStorageBytes();
            stats.device_state_bytes += gqa_workspace_.deviceStorageBytes();
            stats.device_state_bytes += block_workspace_.deviceStorageBytes();

            if constexpr ( kStagesExperts )
            {
                if ( expert_staging_ )
                    stats.device_state_bytes += occupiedDeviceBytes( expert_staging_->deviceBytes(), allocationGranularity( exec_context_->getDeviceId() ) );
            }

            // The execution context is this network's own, and what it holds is priced here once.
            const std::size_t granularity = allocationGranularity( this->getDeviceId() );

            if ( hasVisionTower() && this->isBuilt() )
                stats.device_state_bytes += this->getExecutionContext()->rotaryPositionBytes( cache_rows_, granularity );

            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), config_.getDecodeTokens(), granularity ) );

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

            // In inference every block takes its activations from the one shared workspace, priced once below.
            const bool pooled = context.isInferenceMode();
            const BuildContext block_context = blockContext( context, chunk ).withInstalledOutput( pooled );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    stats += this->template getComponentAs<AttentionBlockType>( blockName( i ) )->getRequiredMemory( block_context );
                else
                    stats += this->template getComponentAs<DeltaNetBlockType>( blockName( i ) )->getRequiredMemory( block_context );
            }

            if ( draft_head_ )
                stats += draft_head_->getRequiredMemory( block_context );

            if constexpr ( kImagesRun )
            {
                if ( vision_tower_ )
                {
                    stats += vision_tower_->getRequiredMemory( imageContext( context ).withInstalledOutput( pooled ) );
                    stats.device_state_bytes +=
                        this->getExecutionContext()->rotaryPositionBytes( T, context.getAllocationGranularity() );
                }
            }

            const BuildContext final_context = finalContext( context );

            stats += this->template getComponentAs<ResidualType>( n + ".final_mixer" )->getRequiredMemory( final_context.withShape(
                shape_t{ B, config_.getDecodeTokens(), config_.getStreamWidth() } ) );
            stats += this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" )->getRequiredMemory( final_context );

            const std::size_t granularity = context.getAllocationGranularity();

            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), config_.getDecodeTokens(), granularity ) );
            stats.device_state_bytes += occupiedDeviceBytes( storageBytes<TPrecision>( B * chunk * config_.getStreamWidth() ), granularity );
            stats.device_state_bytes += gqaWorkspaceDeviceBytes<TDeviceType, TPrecision>( granularity, B, config_.getNumHeads(),
                config_.getHeadDim(), T, chunk, chunk, prefillScoreWidth( T ) );
            stats.device_state_bytes += PromptChunksType::requiredBytes( B, chunk, config_.getStreamWidth(), granularity );

            if ( pooled )
                stats.device_state_bytes += Qwen4BlockWorkspace<TDeviceType, TPrecision>::requiredBytes( configFor( T ), B, chunk, granularity, imageBlockBytes( context ) );

            if constexpr ( kStagesExperts )
            {
                if ( pooled )
                    stats.device_state_bytes += occupiedDeviceBytes( 2 * expertStagingSlotBytes(), granularity );
            }

            return stats;
        }

        /**
         * @brief The chunk rungs choosePrefillChunk() walks for this family, largest first: Qwen 3.8's, whose mixers
         *        these are, and two longer. A chunk copies the experts it uses from host memory once however long it
         *        is, so 2,048 rows prefill 7,558 tokens in 2.4 s against 4.0, and 4,096 rows 3,072 tokens in 0.79 s
         *        against 1.00 (Dnn/Models/Qwen4/Qwen4-MoE.md 8). Below 64 rows the GEMM M dimension is tensor-core-hostile, so the
         *        smallest rung is the floor.
         */
        static constexpr dim_t kPrefillChunkRungs[] = { 4096, 2048, 1024, 512, 256, 128, 64 };

        /**
         * @brief Whether any layer prefills unfused where the planner gives it a block of score rows
         *        (choosePrefillScoreRows): none of this family's does.
         */
        bool wantsPrefillScoreRows() const noexcept
        {
            return false;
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
         * embedding and those under `tf_layer_N.indexer` its key selection. Any other name the network does not hold
         * refuses.
         */
        void loadParameters( WeightsReader& reader )
        {
            const int device_index = this->getExecutionContext()->getDeviceId().index;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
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

            fillExpertCopies( 0, config_.getNumLayers() );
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
            attention_blocks_.clear();

            // A copy to or from these may still be on the stream, and copies of experts on their way into the caches.
            exec_context_->synchronize();
            waitForExpertCopies();

            for ( SavedCopies& copies : saved_ )
                copies.clear();

            this->forgetSavedPositions();
            undecided_ = {};

            // One slot set serves every layer: one block is live at a time (Qwen4BlockWorkspace).
            const bool pooled = context.isInferenceMode();

            if ( pooled )
            {
                block_workspace_ = makeQwen4BlockWorkspace<TDeviceType, TPrecision>(
                    configFor( T ), exec_context_->getDeviceId(), B, prefill_chunk_size_, n + ".block_ws.", imageBlockBytes( context ) );
            }

            if constexpr ( kStagesExperts )
            {
                // Freed before the new slots are allocated: a rebuild must not hold both.
                expert_staging_.reset();

                const std::size_t slot_bytes = expertStagingSlotBytes();

                if ( pooled && slot_bytes > 0 )
                {
                    expert_staging_ = std::make_shared<ExpertStagingType>( exec_context_->getDeviceId(), slot_bytes,
                        kMinimumStreamedTokens );

                    for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
                        expertBank( layer )->installExpertStaging( expert_staging_, static_cast<std::size_t>( layer ) );
                }
            }

            // Where a prefill stages experts, decode trades them: a bank a layer, then the draft head's.
            if constexpr ( kTradesExperts )
            {
                expert_trader_.reset();

                if ( expert_staging_ )
                {
                    const auto layers = static_cast<std::size_t>( config_.getNumLayers() );

                    expert_trader_ = std::make_shared<ExpertTraderType>( exec_context_.get(), layers + ( draft_head_ ? 1 : 0 ),
                        config_.getNumExperts(), kExpertTradeInterval );

                    for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
                        expertBank( layer )->installExpertTrader( expert_trader_, static_cast<std::size_t>( layer ) );

                    if ( draft_head_ )
                        draft_head_->experts()->installExpertTrader( expert_trader_, layers );
                }
            }

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                {
                    auto block = this->template getComponentAs<AttentionBlockType>( blockName( i ) );

                    if ( pooled )
                        block->installSharedWorkspace( block_workspace_ );

                    block->build( block_context );

                    // MUST agree with prefillScoreWidth(), which sizes the score buffer.
                    if ( context.isInferenceMode() )
                        block->setUseFlashPrefill( usesFlashPrefill() );

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                    embeddings_.push_back( block->perLayerEmbedding().get() );
                    attention_blocks_.push_back( block.get() );
                }
                else
                {
                    auto block = this->template getComponentAs<DeltaNetBlockType>( blockName( i ) );

                    if ( pooled )
                        block->installSharedWorkspace( block_workspace_ );

                    block->build( block_context );

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                    embeddings_.push_back( block->perLayerEmbedding().get() );
                    deltanet_blocks_.push_back( block.get() );
                }
            }

            const BuildContext final_context = finalContext( context );

            final_mixer_ = this->template getComponentAs<ResidualType>( n + ".final_mixer" );
            final_mixer_->build( final_context.withShape( shape_t{ B, config_.getDecodeTokens(), config_.getStreamWidth() } ) );

            lm_head_ = this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" );
            lm_head_->build( final_context );

            streams_ = std::make_shared<TensorType>( exec_context_->getDeviceId(),
                shape_t{ B, prefill_chunk_size_, config_.getStreamWidth() }, n + ".streams" );
            prompt_chunks_.allocate( exec_context_->getDeviceId(), B, prefill_chunk_size_, config_.getStreamWidth(), n + ".prompt" );

            if ( draft_head_ )
            {
                draft_head_->installSharedWorkspace( block_workspace_, streams_ );
                draft_head_->build( block_context );
                draft_head_->setUseFlashPrefill( usesFlashPrefill() );
            }

            if constexpr ( kImagesRun )
            {
                embedded_image_.reset();

                if ( vision_tower_ )
                {
                    const Qwen4VisionTowerConfig& tower = vision_tower_->getConfig();

                    if ( pooled )
                        vision_tower_->installBlock( block_workspace_.block );

                    vision_tower_->build( imageContext( context ) );
                    exec_context_->reserveRotaryPositions( T, tower.getRowPairs(), tower.getColumnPairs() );
                }
            }

            if ( context.isInferenceMode() )
            {
                // score_width MUST match the flash decision set on each attention block above.
                gqa_workspace_ = makeGqaWorkspace<TDeviceType, TPrecision>( exec_context_->getDeviceId(), B, config_.getNumHeads(),
                    config_.getHeadDim(), T, prefill_chunk_size_, prefill_chunk_size_, prefillScoreWidth( T ), n + ".gqa_ws." );

                const GqaState gqa_state = gqa_workspace_.state();

                for ( auto* block : blocks_ )
                    block->setState( gqa_state );

                if ( draft_head_ )
                    draft_head_->setState( gqa_state );
            }

            lendCacheRowsToExperts( T );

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

        using ExpertStagingType = std::conditional_t<kStagesExperts, typename ExpertBankType::ExpertStagingType, int>;

        // The two slots a long prefill copies host experts into; null when every expert is on the device.
        std::shared_ptr<ExpertStagingType> expert_staging_;

        using ExpertTraderType = std::conditional_t<kTradesExperts, typename ExpertBankType::ExpertTraderType, int>;

        // Moves experts between device and host memory as decode uses them; null when every expert is on the device.
        std::shared_ptr<ExpertTraderType> expert_trader_;

        // As placeExpertsOnDevice() took it: a row a layer, perhaps one for a draft head, or empty.
        std::vector<std::int32_t> expert_ranking_;

        // The rows [0, claimed) of every KV cache are the conversation's; past them are copies of experts. The caches' whole
        // length when none are kept, so every pass finds its rows claimed.
        dim_t claimed_rows_{ 0 };
        dim_t cache_rows_{ 0 };
        bool lends_cache_rows_{ false };

        /// Bank @p bank's row of the ranking, a draft head's being the one after the layers'; empty where it has none.
        std::span<const std::int32_t> rankingOf( dim_t bank ) const
        {
            const auto experts = static_cast<std::size_t>( config_.getNumExperts() );
            const std::size_t first = static_cast<std::size_t>( bank ) * experts;

            return first + experts <= expert_ranking_.size()
                ? std::span<const std::int32_t>( expert_ranking_ ).subspan( first, experts ) : std::span<const std::int32_t>{};
        }

        /// Hand the trader the attention caches' rows, once every layer has its kernels.
        void lendCacheRowsToExperts( dim_t context_length )
        {
            cache_rows_ = context_length;
            claimed_rows_ = context_length;
            lends_cache_rows_ = false;

            if constexpr ( kTradesExperts )
            {
                if ( !expert_trader_ )
                    return;

                std::vector<LentCacheRows> lent;

                const auto append = [&lent]( const std::vector<LentCacheRows>& rows ) { lent.insert( lent.end(), rows.begin(), rows.end() ); };

                for ( const auto* block : attention_blocks_ )
                    append( block->lendCacheRows() );

                if ( draft_head_ )
                    append( draft_head_->lendCacheRows() );

                for ( dim_t bank = 0; bank < config_.getNumLayers() + ( draft_head_ ? 1 : 0 ); ++bank )
                {
                    if ( const std::span<const std::int32_t> row = rankingOf( bank ); !row.empty() )
                        expert_trader_->setRanking( static_cast<std::size_t>( bank ), row );
                }

                lends_cache_rows_ = expert_trader_->lendRows( lent );

                if ( lends_cache_rows_ )
                    claimed_rows_ = 0;
            }
        }

        /**
         * @brief Make rows [0, @p rows) of every KV cache, and kRowsClaimedAhead more, the conversation's, before a pass
         *        writes them: ordered on the stream after the last pass that read a copy there.
         *
         * The one way rows are taken from the copies, and given back when a conversation shortens. Launches, so never
         * inside a recorded pass.
         *
         * @param prompt Whether the rows come at once, so the experts that lose their copies had no warning.
         */
        void claimCacheRows( dim_t rows, bool prompt )
        {
            if constexpr ( kTradesExperts )
            {
                if ( lends_cache_rows_ )
                {
                    claimed_rows_ = std::min( rows + kRowsClaimedAhead, cache_rows_ );
                    expert_trader_->claimRows( claimed_rows_, prompt );
                }
            }
        }

        /// Refuse a pass that writes rows up to @p rows where copies of experts are: it would write over weights. Asked
        /// here and not in the attention operation, which a replayed pass does not call.
        void requireRowsClaimed( dim_t rows ) const
        {
            if ( lends_cache_rows_ && rows > claimed_rows_ && claimed_rows_ < cache_rows_ )
            {
                throw std::logic_error( std::format( "Qwen4Transformer: a pass writes the KV caches to row {} and only {} are "
                    "claimed; the rest hold copies of experts", rows, claimed_rows_ ) );
            }
        }

        /// Fill the empty rows with copies of banks [first, end)'s experts, once their weights are loaded.
        void fillExpertCopies( [[maybe_unused]] dim_t first, [[maybe_unused]] dim_t end )
        {
            if constexpr ( kTradesExperts )
            {
                if ( lends_cache_rows_ )
                    expert_trader_->fillCopies( static_cast<std::size_t>( first ), static_cast<std::size_t>( end ) );
            }
        }

        /// The caches and the banks are freed apart, and a copy reads one and writes the other.
        void waitForExpertCopies() const noexcept
        {
            if constexpr ( kTradesExperts )
            {
                if ( expert_trader_ )
                    expert_trader_->wait();
            }
        }

        ExpertBankType* expertBank( dim_t layer ) const
        {
            if ( config_.isFullAttentionLayer( layer ) )
                return this->template getComponentAs<AttentionBlockType>( blockName( layer ) )->feedForward()->experts().get();

            return this->template getComponentAs<DeltaNetBlockType>( blockName( layer ) )->feedForward()->experts().get();
        }

        // The largest slot a layer's host experts need at the current placement; 0 when none is in host memory.
        std::size_t expertStagingSlotBytes() const
        {
            std::size_t slot_bytes = 0;

            for ( dim_t layer = 0; layer < config_.getNumLayers(); ++layer )
                slot_bytes = std::max( slot_bytes, expertBank( layer )->stagingSlotBytes() );

            return slot_bytes;
        }

        std::shared_ptr<TokenEmbeddingType> token_embedding_{ nullptr };
        std::shared_ptr<ResidualType> final_mixer_{ nullptr };
        std::shared_ptr<LmHeadLinearType> lm_head_{ nullptr };

        // When addDraftHead() added one; owned by the component tree as well.
        std::shared_ptr<DraftHeadType> draft_head_{ nullptr };

        // When addVisionTower() added one. Held here and not among the components, whose precision is the decoder's.
        std::shared_ptr<VisionTowerType> vision_tower_{ nullptr };

        // The last image the tower read with its soft tokens: the next chunk's too, when a chunk ended inside it. They are in
        // host memory, since the blocks compute where the tower left them, and FP32 there, which holds every BF16 value
        // exactly: a BF16 tensor is only ever in memory a device reads.
        std::optional<PreparedImage> embedded_image_;
        std::optional<Tensor<TensorDataType::FP32, CpuMemoryResource>> soft_tokens_;

        void requireImagesRead( dim_t sequences ) const
        {
            if ( !hasVisionTower() )
                throw std::logic_error( "Qwen4Transformer::prefillWithImages: this network has no vision tower (addVisionTower)" );

            if ( sequences != 1 )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::prefillWithImages: images are read for one sequence, and the prompt has {}", sequences ) );
            }
        }

        /// Turn every later pass's tokens by the positions of the conversation that holds @p images; it stays until the next
        /// prompt or conversation, since a decode step reads it.
        void setRotaryPositions( std::span<const PlacedImage> images )
        {
            if ( !hasVisionTower() )
                return;

            const Qwen4RotaryPositions positions = Qwen4RotaryPositions::around( images );
            exec_context_->setRotaryPositions( positions.rows, positions.shift );
        }

        /// Write the soft tokens of each image in [first, first + the chunk's rows) over those rows of its token embeddings.
        void embedImages( [[maybe_unused]] TensorType& embedded, [[maybe_unused]] dim_t first,
            [[maybe_unused]] std::span<const PlacedImage> images )
        {
            if constexpr ( kImagesRun )
            {
                const dim_t width = config_.getModelDim();
                const dim_t end = first + embedded.shape()[ 1 ];

                for ( const PlacedImage& placed : images )
                {
                    const dim_t from = std::max( first, placed.position );
                    const dim_t to = std::min( end, placed.end() );

                    if ( from >= to )
                        continue;

                    if ( !embedded_image_ || !( *embedded_image_ == placed.image ) )
                    {
                        embedded_image_.reset();

                        const auto& read = vision_tower_->embed( placed.image );
                        soft_tokens_.emplace( Device::Cpu(), read.shape() );
                        copy( read, *soft_tokens_, this->getExecutionContext() );
                        embedded_image_ = placed.image;
                    }

                    const shape_t rows{ 1, to - from, width };
                    auto target = embedded.view( rows, ( from - first ) * width );
                    copy( soft_tokens_->view( rows, ( from - placed.position ) * width ), target, this->getExecutionContext() );
                }
            }
        }

        /// The bytes the vision tower needs of the blocks' workspace, zero without one.
        std::size_t imageBlockBytes( [[maybe_unused]] const BuildContext& context ) const
        {
            if constexpr ( kImagesRun )
            {
                if ( vision_tower_ )
                    return vision_tower_->blockBytes( imageContext( context ) );
            }

            return 0;
        }

        /// The context the vision tower is built and priced at: one image of the most tokens it is given.
        BuildContext imageContext( const BuildContext& context ) const requires ( kImagesRun )
        {
            return context.forChild( shape_t{ 1, vision_tower_->getConfig().getMaxTokens(), vision_tower_->squareDim() } );
        }

        // Non-owning views of the layer list, valid after build; the component tree owns the blocks. embeddings_ holds
        // each layer's per-layer embedding, null where it has none.
        std::vector<TransformerBlockType*> blocks_;
        std::vector<PerLayerEmbeddingType*> embeddings_;
        std::vector<DeltaNetBlockType*> deltanet_blocks_;
        std::vector<AttentionBlockType*> attention_blocks_;

        /// The tokens of a decode of several that no carried state holds yet: how many stay is for the caller to say. With
        /// a draft head, one token's as well: the layers hold it, and the head takes it before the next pass.
        struct UndecidedTokens
        {
            dim_t position{ 0 };
            dim_t count{ 0 };

            /// Whether a rewind to @p at drops some of them or none: before one, or just past the last, which is the only
            /// place where one token's layers already hold it.
            [[nodiscard]] bool reaches( dim_t at ) const noexcept
            {
                if ( count == 1 )
                    return at == position + 1;

                return count > 0 && at >= position && at <= position + count;
            }
        };

        UndecidedTokens undecided_;

        /// Take the undecided tokens before @p position into every carried state, and forget the rest. Launches, so
        /// never inside a recorded pass.
        void advanceStateTo( dim_t position )
        {
            const dim_t first = undecided_.position;
            const dim_t tokens = position - first;
            const bool layers_hold_them = undecided_.count == 1;
            undecided_ = {};

            if ( tokens == 0 )
                return;

            if ( draft_head_ )
                draft_head_->takeDecoded( tokens, first );

            if ( layers_hold_them )
                return;

            for ( auto* block : deltanet_blocks_ )
                block->advanceState( tokens );

            for ( auto* block : attention_blocks_ )
                block->advanceState( tokens, first );

            for ( auto* embedding : embeddings_ )
            {
                if ( embedding )
                    embedding->advanceState( tokens );
            }
        }

        /**
         * @brief Bring the carried state to @p position, where the next pass begins or a copy is taken: past every
         *        undecided token, or before the first, which runs them again.
         *
         * @throws std::logic_error between the two, or past them: the cached length still counts the rejected tokens
         *         until rewindKvCache() is given where they stop.
         */
        void takeDecodedTokens( dim_t position )
        {
            if ( undecided_.count == 0 )
                return;

            if ( position != undecided_.position && position != undecided_.position + undecided_.count )
            {
                throw std::logic_error( std::format(
                    "Qwen4Transformer: position {} after a decode of {} tokens from {}; rewindKvCache() to where the "
                    "accepted ones end first", position, undecided_.count, undecided_.position ) );
            }

            advanceStateTo( position );
        }

        static void requireOneSequence( const TokenIndexType& input )
        {
            if ( input.shape()[ 0 ] != 1 )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Transformer::decodeTokens: a batch of {}; several tokens are decoded for one sequence", input.shape()[ 0 ] ) );
            }
        }

        /// The host copies savePosition() takes, in the order of each list above: everything a return to that
        /// position puts back. Separate from the self-check's copies, which a decode step takes and frees while a
        /// saved position stays valid.
        struct SavedCopies
        {
            std::vector<typename DeltaNetBlockType::StateSnapshot> deltanet;
            std::vector<typename AttentionBlockType::StateSnapshot> attention;
            std::vector<typename PerLayerEmbeddingType::StateSnapshot> embeddings;
            std::optional<typename DraftHeadType::StateSnapshot> draft_head;

            bool empty() const noexcept
            {
                return deltanet.empty() && attention.empty() && embeddings.empty();
            }

            void clear() noexcept
            {
                deltanet.clear();
                attention.clear();
                embeddings.clear();
                draft_head.reset();
            }
        };

        std::array<SavedCopies, kSavedPositions.size()> saved_;

        /// One saved position's pieces moved out for a ModelState, the network keeping none: each DeltaNet layer's three, each
        /// indexer's open block, each per-layer embedding's two, then a draft head's open block and kept state.
        std::vector<std::unique_ptr<ITensor>> takeSavedPosition( SavedPosition which )
        {
            SavedCopies& copies = saved_[ indexOf( which ) ];
            std::vector<std::unique_ptr<ITensor>> pieces;

            const auto give = [&]<typename TPiece>( TPiece& piece ) { pieces.push_back( std::make_unique<TPiece>( std::move( piece ) ) ); };

            for ( auto& snapshot : copies.deltanet )
            {
                give( snapshot.query_key_window );
                give( snapshot.value_window );
                give( snapshot.recurrent );
            }

            for ( auto& snapshot : copies.attention )
            {
                if ( snapshot.open_block )
                    give( *snapshot.open_block );
            }

            for ( auto& snapshot : copies.embeddings )
            {
                give( snapshot.ngram_history );
                give( snapshot.conv_window );
            }

            if ( copies.draft_head )
            {
                if ( copies.draft_head->layer.open_block )
                    give( *copies.draft_head->layer.open_block );

                give( copies.draft_head->stream );
            }

            copies.clear();

            return pieces;
        }

        /// The reverse of takeSavedPosition. No pieces is no saved position.
        void giveSavedPosition( SavedPosition which, std::vector<std::unique_ptr<ITensor>> pieces )
        {
            SavedCopies& copies = saved_[ indexOf( which ) ];
            copies.clear();

            if ( pieces.empty() )
                return;

            const std::size_t indexers = static_cast<std::size_t>( std::ranges::count_if( attention_blocks_,
                []( const auto* block ) { return block->indexer() != nullptr; } ) );
            const std::size_t embeddings = static_cast<std::size_t>( std::ranges::count_if( embeddings_,
                []( const auto* embedding ) { return embedding != nullptr; } ) );

            const std::size_t draft_head = draft_head_ ? ( config_.hasIndexer() ? 2 : 1 ) : 0;

            if ( pieces.size() != 3 * deltanet_blocks_.size() + indexers + 2 * embeddings + draft_head )
                throw std::invalid_argument( "Qwen4Transformer::restoreState: a saved position of another network" );

            std::size_t next = 0;

            const auto take = [&]<typename TPiece>( std::type_identity<TPiece> ) -> TPiece
            {
                auto* piece = dynamic_cast<TPiece*>( pieces.at( next++ ).get() );

                if ( !piece )
                    throw std::invalid_argument( "Qwen4Transformer::restoreState: a saved position of another network" );

                return std::move( *piece );
            };

            using DeltaNetSnapshot = typename DeltaNetBlockType::StateSnapshot;
            using EmbeddingSnapshot = typename PerLayerEmbeddingType::StateSnapshot;
            using OpenBlockSnapshot = typename AttentionBlockType::IndexerType::OpenBlockSnapshot;

            for ( std::size_t i = 0; i < deltanet_blocks_.size(); ++i )
            {
                auto query_key = take( std::type_identity<decltype( DeltaNetSnapshot::query_key_window )>{} );
                auto value = take( std::type_identity<decltype( DeltaNetSnapshot::value_window )>{} );
                auto recurrent = take( std::type_identity<decltype( DeltaNetSnapshot::recurrent )>{} );

                copies.deltanet.push_back( DeltaNetSnapshot{ std::move( query_key ), std::move( value ), std::move( recurrent ) } );
            }

            for ( auto* block : attention_blocks_ )
            {
                typename AttentionBlockType::StateSnapshot snapshot;

                if ( block->indexer() )
                    snapshot.open_block.emplace( take( std::type_identity<OpenBlockSnapshot>{} ) );

                copies.attention.push_back( std::move( snapshot ) );
            }

            for ( std::size_t i = 0; i < embeddings; ++i )
            {
                auto history = take( std::type_identity<decltype( EmbeddingSnapshot::ngram_history )>{} );
                auto window = take( std::type_identity<decltype( EmbeddingSnapshot::conv_window )>{} );

                copies.embeddings.push_back( EmbeddingSnapshot{ std::move( history ), std::move( window ) } );
            }

            if ( draft_head_ )
            {
                using DraftHeadSnapshot = typename DraftHeadType::StateSnapshot;

                typename AttentionBlockType::StateSnapshot layer;

                if ( config_.hasIndexer() )
                    layer.open_block.emplace( take( std::type_identity<OpenBlockSnapshot>{} ) );

                auto stream = take( std::type_identity<decltype( DraftHeadSnapshot::stream )>{} );

                copies.draft_head.emplace( DraftHeadSnapshot{ std::move( layer ), std::move( stream ) } );
            }
        }

        // The embedding repeated into the streams, [B, chunk, n * H]; a pass views its rows.
        std::shared_ptr<TensorType> streams_{ nullptr };

        // Host copies the decode self-check takes (holdDecodeState), kept between checks.
        std::vector<typename DeltaNetBlockType::StateSnapshot> held_deltanet_state_;
        std::vector<typename PerLayerEmbeddingType::StateSnapshot> held_embedding_state_;

        // Shared by every attention block; one layer is live at a time.
        GqaWorkspace<TDeviceType, TPrecision> gqa_workspace_{};

        // Every block's activations but the per-layer embeddings', shared by all of them for the same reason.
        Qwen4BlockWorkspace<TDeviceType, TPrecision> block_workspace_{};

        TensorType* logits_ptr_{ nullptr };

        // Declared last so it is destroyed first: the stream synchronizes before any tensor above is freed.
        std::unique_ptr<IExecutionContext> exec_context_{ nullptr };

        std::string blockName( dim_t layer ) const
        {
            return this->getName() + ".tf_layer_" + std::to_string( layer );
        }

        /// The token embedding of @p tokens, repeated into the n streams: S_0 = [e, e, ..., e] (Qwen4.md 3.1). The
        /// embedding itself stays in its own output, where a draft head reads it after the layers. In a prefill, the rows from
        /// @p first of the prompt, those of its @p images hold their soft tokens.
        TensorType& embedStreams( const TokenIndexType& tokens, dim_t B, dim_t T, dim_t first = 0,
            std::span<const PlacedImage> images = {} )
        {
            auto& embedded = token_embedding_->forward( tokens );
            embedImages( embedded, first, images );

            streams_view_.emplace( streams_->view( shape_t{ B, T, config_.getStreamWidth() } ) );
            repeat( embedded, *streams_view_, this->getExecutionContext() );
            embedded_ptr_ = &embedded;

            return *streams_view_;
        }

        std::optional<TensorType> streams_view_;
        TensorType* embedded_ptr_{ nullptr };
        PromptChunksType prompt_chunks_;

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

        /// The configuration at a context of @p context_length, for what the blocks share: the indexer's scores are sized by it.
        Qwen4Config configFor( dim_t context_length ) const
        {
            Qwen4Config config( config_ );
            config.withMaxSequenceLength( std::min( config_.getMaxSequenceLength(), context_length ) );

            return config;
        }

        /// Every block is built at the context length, which sizes the KV caches, and the chunk it prefills at.
        BuildContext blockContext( const BuildContext& context, dim_t chunk ) const
        {
            const auto& input_shape = context.inputShape();

            return context.forChild( shape_t{ input_shape[ 0 ], input_shape[ 1 ], config_.getStreamWidth() } )
                .withPrefillSize( chunk )
                .withFusedDecode( context.isInferenceMode() )
                .withDecodeTokens( config_.getDecodeTokens() );
        }

        /// The final mixer and the head read one position, the last, or every token of a multi-token decode.
        BuildContext finalContext( const BuildContext& context ) const
        {
            return context.forChild( shape_t{ context.inputShape()[ 0 ], config_.getDecodeTokens(), config_.getModelDim() } );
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
