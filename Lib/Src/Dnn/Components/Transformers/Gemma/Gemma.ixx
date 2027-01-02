/**
 * @file Gemma.ixx
 * @brief Gemma 4 decoder-only transformer network (inference: prefill + decode).
 *
 * Device-templated Gemma 4 autoregressive decoder. Modeled on LlamaTransformer,
 * with the two structural deltas that make Gemma heterogeneous:
 *
 *  - The layer list is NOT homogeneous. Gemma interleaves sliding (local) and
 *    full-attention (global) blocks 5:1 over 48 layers (final layer global), and
 *    the two are distinct GemmaBlock instantiations (kGlobal false/true) that
 *    differ in head_dim / KV-head count / K=V / window / RoPE. The transformer
 *    drives them polymorphically through ITransformerBlock (one virtual call per layer
 *    per token step, negligible against the per-layer GEMMs). See Gemma.md section 8.
 *
 *  - One shared GQA transient workspace serves both geometries. CudaGqaOp::setState
 *    takes only the raw scratch pointer and indexes it with its own HS_, so sizing
 *    q_permute / v_out at the MAX head_dim (global 512) lets the local layers
 *    (head_dim 256) use a prefix of the same buffer; preatt / att are head_dim-
 *    independent ([B, NH, chunk, T], NH shared at 16).
 *
 * Inference-only (Gemma is an inference target): forward()/backward() are not
 * implemented; the generation loop drives prefill()/decode().
 *
 * Two Gemma deltas are handled by deliberate design decision:
 *  - Embedding scale (x sqrt(hidden_size)) is applied at runtime in
 *    TokenEmbedding::forward via TokenEmbeddingConfig::embedding_scale (set in
 *    createGraph). The table is stored raw so it can be shared with the tied
 *    lm_head; see WeightTying.md D5. (Superseded the earlier converter-fold
 *    decision, BACKLOG Step 5d 2026-06-20, when weight tying landed.)
 *  - Final logit softcap (30 * tanh(logits / 30)) is applied host-side at the
 *    sampler: it is strictly monotonic, so it does not change greedy argmax, and
 *    GemmaConfig::getFinalLogitSoftcapping() carries the scalar for samplers that
 *    need it. sequenceLogLikelihood() applies it before its log-softmax, since a
 *    probability is not invariant to it the way an argmax is.
 */

export module Dnn.Components.GemmaTransformer;

import std;
import Dnn.Components.GemmaConfig;
import Dnn.Components.GemmaFeedForward;
import Dnn.Components.GemmaBlock;
import Dnn.Components.GemmaDrafter;
import Dnn.Components.GemmaImageEmbedder;
import Dnn.Components.GemmaVisionTower;
import Dnn.Components.ITransformerBlock;
import Dnn.Samplers.SamplingConfig;
import Dnn.SamplingParams;

import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.LanguageModelNetwork;
import Dnn.PromptChunks;
import Dnn.ImageWeightsPlacement;
import Dnn.PreparedImage;
import Dnn.PlacedImage;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.ModelType;
import Dnn.RuntimeMode;
import Dnn.Components.TokenEmbedding;
import Dnn.Components.Linear;
import Dnn.Components.RmsNorm;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;
import Dnn.Quantization.KvCache.SlidingWindowKvFp8;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceId;
import Compute.DeviceTypeTraits;
import Compute.GqaState;
import Compute.GqaWorkspace;
import Compute.KvCacheView;
import Compute.CpuMemoryResource;
import Compute.ExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.OperationType;
import Dnn.SequenceLogLikelihood;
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
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief Gemma 4 transformer (decoder-only) for autoregressive inference.
     *
     * Graph: TokenEmbedding -> GemmaBlock x N (heterogeneous local/global) ->
     * RmsNorm -> Linear (lm_head). The embedding sqrt(d) scale and the final logit
     * softcap are handled by the converter and the sampler respectively (see the
     * file header). kFeedForward is every block's feed-forward sublayer (GemmaBlock). TKvCachePolicy is the local
     * (sliding) layers' cache, TGlobalKvCachePolicy the global layers': uncompressed, or PerTokenKvFp8.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision,
        WeightQuantPolicy TWeightQuantization = NoWeightQuant, KvCachePolicy TKvCachePolicy = NoKvCompression,
        GemmaFeedForward kFeedForward = GemmaFeedForward::Dense, KvCachePolicy TGlobalKvCachePolicy = NoKvCompression>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaTransformer : public LanguageModelNetwork<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using NetworkBase = LanguageModelNetwork<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        // D4 Design B: weight-quantized bodies store the tied embedding/lm_head table
        // as six-bit codes with one FP16 scale per 32 elements of a row -- one code
        // tensor and one scale tensor read by both consumers. Against FP8 per row it is
        // closer to BF16 on every measure in 18% fewer bytes (Quantization.md, "The tied
        // table -- six bits per 32"). The NoWeightQuant body keeps the BF16 table and
        // head, preserving the exact HF token-parity oracle in the reference configuration.
        using TableQuantizationPolicy = std::conditional_t<TWeightQuantization::kIsQuantized, PerGroupInt6<32>, NoWeightQuant>;

        using TokenEmbeddingType = TokenEmbedding<TDeviceType, dtype_t::INT32, TPrecision, TableQuantizationPolicy>;
        using LmHeadLinearType = Linear<TDeviceType, TPrecision, TableQuantizationPolicy>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        // TKvCachePolicy applies to the LOCAL (sliding) layers only -- they attend a
        // bounded window, so their KV cache can be a ring (SlidingWindowKvCache.md D4).
        // GLOBAL (full-attention) layers attend the entire context, so their cache holds
        // every position, uncompressed or in FP8 (TGlobalKvCachePolicy), never a ring.
        using LocalBlockType = GemmaBlock<TDeviceType, TPrecision, /*kGlobal*/ false, TWeightQuantization, TKvCachePolicy, kFeedForward>;
        using GlobalBlockType = GemmaBlock<TDeviceType, TPrecision, /*kGlobal*/ true, TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>;
        using TransformerBlockType = ITransformerBlock<TDeviceType, TPrecision>;
        // The draft model's head has the table's format: most of a draft step's bytes, and at six bits it drafts what it
        // does in BF16 (Gemma4Mtp.md 4.7).
        using DrafterType = GemmaDrafter<TDeviceType, TPrecision, NoWeightQuant, TableQuantizationPolicy>;

        /// Where a draft model can run: wherever the device has its read-only attention over this network's caches at this precision,
        /// CUDA at BF16 and Metal at FP16 and BF16.
        static constexpr bool kDraftModelRuns = OperationSupported<OperationType::SharedKvAttentionOp, TDeviceType, TPrecision, void>;

        /// What reads an image computes in BF16 on every device, whatever the decoder does: its weights are BF16, and the 12B's
        /// embedder passes the largest value FP16 holds (Gemma4Modality.md 5.3).
        static constexpr TensorDataType kImagePrecision = TensorDataType::BF16;

        using ImageEmbedderType = GemmaImageEmbedder<TDeviceType, kImagePrecision>;
        using VisionTowerType = GemmaVisionTower<TDeviceType, kImagePrecision>;

        /// Whether the prefill lets an image's tokens attend each other in both directions.
        static constexpr bool kImageRowsAttend = GlobalBlockType::AttentionType::OpType::kReadsPrefillKeyBounds
            && LocalBlockType::AttentionType::OpType::kReadsPrefillKeyBounds;

        /// Where an image embedder runs, the 12B's: where the device has its layer normalization.
        static constexpr bool kImageEmbedderRuns =
            kImageRowsAttend && OperationSupported<OperationType::LayerNormOp, TDeviceType, kImagePrecision, void>;

        /// Where a vision tower runs, the 26B-A4B's: where the device has its attention and its pooling.
        static constexpr bool kVisionTowerRuns = kImageRowsAttend
            && OperationSupported<OperationType::VisionAttentionOp, TDeviceType, kImagePrecision, void>
            && OperationSupported<OperationType::VisionPoolingOp, TDeviceType, kImagePrecision, void>;

        /// Where an image can be read, by either.
        static constexpr bool kImagesRun = kImageEmbedderRuns || kVisionTowerRuns;

        /// Whether a vision tower's weights can wait in host memory between images.
        static constexpr bool kImageWeightsWaitInHost =
            kVisionTowerRuns && requires { typename DeviceTypeTraits<TDeviceType>::weight_staging; };

        /// Where a decode can take several tokens in a row, the verify of a draft.
        static constexpr bool kDecodesTokens = TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal;

        /// Whether the sliding layers keep a ring (SlidingWindowKvCache.md), which a long write overwrites.
        static constexpr bool kLocalLayersRing =
            std::is_same_v<TKvCachePolicy, SlidingWindowKvCache> || std::is_same_v<TKvCachePolicy, SlidingWindowKvFp8>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;
        using ComponentPtr = typename NetworkBase::ComponentPtr;

        explicit GemmaTransformer( const std::string& name, const GemmaConfig& config, DeviceId device_id )
            : NetworkBase( name ), config_( config ), exec_context_( createExecutionContext( device_id ) )
        {
            config_.validate();

            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument(
                    std::format( "GemmaTransformer: device type mismatch: expected {}, got {}",
                        deviceTypeToString( TDeviceType ),
                        deviceTypeToString( device_id.type ) ) );
            }

            createGraph();

            this->setExecutionContext( exec_context_.get() );
        }

        ~GemmaTransformer() override = default;

        // ====================================================================
        // Compute interface (inference-only)
        // ====================================================================

        TensorType& forward( const TokenIndexType& /*input*/ ) override
        {
            throw std::runtime_error(
                "GemmaTransformer is inference-only; use prefill()/decode() for autoregressive generation." );
        }

        TokenIndexType& backward( const TokenIndexType& /*input*/, const TensorType& /*output_grad*/ ) override
        {
            throw std::runtime_error( "GemmaTransformer is inference-only; backward() is not implemented." );
        }

        TensorType& prefill( const TokenIndexType& input ) override
        {
            return prefillFrom( input, 0 );
        }

        /**
         * @brief Chunked prefill starting at an absolute position (prompt-prefix reuse).
         *
         * `input` is the FULL prompt tensor, so the token index and the absolute
         * position coincide; chunking simply starts at start_offset instead of 0.
         * Positions [0, start_offset) must already be resident in the KV caches
         * (rewindKvCache). start_offset must lie inside the prompt so at least one
         * position is prefilled and the returned last-position logits are fresh.
         */
        TensorType& prefillFrom( const TokenIndexType& input, dim_t start_offset ) override
        {
            return prefillWithImages( input, start_offset, {} );
        }

        TensorType& prefillWithImages( const TokenIndexType& input, dim_t start_offset, std::span<const PlacedImage> images ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaTransformer must be built before calling prefill()." );

            const std::int64_t T_prompt = input.shape()[ 1 ];

            if ( start_offset < 0 || start_offset >= T_prompt )
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::prefillFrom: start_offset {} must lie inside the prompt (length {})",
                    start_offset, T_prompt ) );

            if ( !images.empty() )
                requireImagesRead( input.shape()[ 0 ] );

            this->discardSavedPositionsAt( start_offset );

            std::int64_t offset = start_offset;

            TensorType* last_block_out = nullptr;

            prompt_chunks_.begin();

            // Chunked prefill: slice the prompt into prefill_chunk_size_ chunks and
            // feed each through the heterogeneous layer list to populate the KV cache. A chunk
            // ends early where it would cut an image.
            while ( offset < T_prompt )
            {
                const std::int64_t T_actual = prefillChunkEnd( offset, prefill_chunk_size_, T_prompt, images ) - offset;

                const auto chunk_input = prompt_chunks_.chunk( input, offset, T_actual, this->getExecutionContext() );

                TensorType* block_input = &token_embedding_->forward( chunk_input );

                // Causal attention again when the chunk's blocks are done, or have thrown.
                const KeyBoundsScope bounds( embedImages( *block_input, offset, offset + T_actual, images ), this->getExecutionContext() );

                for ( auto* block : blocks_ )
                {
                    auto& block_out = block->prefill( *block_input, offset );
                    block_input = &block_out;
                }

                last_block_out = block_input;
                offset += T_actual;
            }

            // Extract the last position from the final chunk output -> [B, 1, model_dim].
            const auto last_pos = prompt_chunks_.lastRows( *last_block_out, this->getExecutionContext() );

            normalized_ptr_ = &final_rmsnorm_->forward( last_pos );

            logits_ptr_ = &lm_head_->forward( *normalized_ptr_ );

            this->setCachedLength( T_prompt );

            return *logits_ptr_;
        }

    protected:

        TensorType& onDecode( const TokenIndexType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaTransformer must be built before calling decode()." );

            TensorType* block_input = &token_embedding_->forward( input );

            for ( auto* block : blocks_ )
            {
                auto& block_out = block->decode( *block_input, position );
                block_input = &block_out;
            }

            normalized_ptr_ = &final_rmsnorm_->forward( *block_input );
            logits_ptr_ = &lm_head_->forward( *normalized_ptr_ );

            return *logits_ptr_;
        }

        /**
         * onDecode() over T tokens: the blocks' multi-token decode, then the final norm and the head on every row,
         * the head through Linear::decode so each row is a decode's. The final-normed hidden state keeps all T rows,
         * the drafter's next round reading the row at the last accepted token (Gemma4Mtp.md 4.7).
         */
        TensorType& onDecodeTokens( const TokenIndexType& input, dim_t position ) override
        {
            if constexpr ( !kDecodesTokens )
            {
                ( void )input;
                ( void )position;

                throw std::logic_error( "GemmaTransformer::decodeTokens: a multi-token decode runs on CUDA and Metal" );
            }
            else
            {
                if ( !this->isBuilt() )
                    throw std::runtime_error( "GemmaTransformer must be built before calling decodeTokens()." );

                const dim_t tokens = input.shape()[ 1 ];

                if ( input.shape()[ 0 ] != 1 || tokens < 1 || tokens > config_.getDecodeTokens() )
                {
                    throw std::invalid_argument( std::format(
                        "GemmaTransformer::decodeTokens: input [{}, {}]; one sequence of 1 to {} tokens, the decode "
                        "tokens this network was built for (GemmaConfig::withDecodeTokens)",
                        input.shape()[ 0 ], tokens, config_.getDecodeTokens() ) );
                }

                TensorType* block_input = &token_embedding_->forward( input );

                for ( auto* block : blocks_ )
                {
                    block_input = &block->decodeTokens( *block_input, position );
                }

                normalized_ptr_ = &final_rmsnorm_->forward( *block_input );
                logits_ptr_ = &lm_head_->decode( *normalized_ptr_ );

                return *logits_ptr_;
            }
        }

        void onDraftFrom( dim_t hidden_row ) override
        {
            if constexpr ( !kDraftModelRuns )
            {
                ( void )hidden_row;

                throw std::logic_error( "GemmaTransformer::draftTokens: no draft model runs on this device at this precision" );
            }
            else
            {
                if ( drafter_ == nullptr || !this->isBuilt() )
                {
                    throw std::logic_error(
                        "GemmaTransformer::draftTokens: this network was not built with a draft model (addDrafter)" );
                }

                drafter_->startFrom( finalNormedRow( hidden_row ) );
            }
        }

    public:

        std::unique_ptr<ITensor> keepDraftRow( dim_t hidden_row ) const override
        {
            requireDrafter( "keepDraftRow" );

            const TensorType row = finalNormedRow( hidden_row );
            auto kept = std::make_unique<TensorType>( this->getDeviceId(), row.shape() );

            copy( row, *kept, this->getExecutionContext() );

            return kept;
        }

        void restoreDraftRow( dim_t hidden_row, const ITensor& kept ) override
        {
            requireDrafter( "restoreDraftRow" );

            const auto* row = dynamic_cast<const TensorType*>( &kept );

            if ( row == nullptr )
                throw std::invalid_argument( "GemmaTransformer::restoreDraftRow: a row keepDraftRow did not keep" );

            TensorType slot = finalNormedRow( hidden_row );

            copy( *row, slot, this->getExecutionContext() );
        }

    protected:

        /**
         * The draft model's steps (Gemma4Mtp.md 2.2): every step at `position`, the first from the hidden state
         * onDraftFrom() put in place, each later one from the step before; each token its argmax, on the device,
         * into the slot the next step embeds. The target's caches are read, never written.
         */
        void onDraftTokens( TokenIndexType& tokens, dim_t position ) override
        {
            if constexpr ( !kDraftModelRuns )
            {
                ( void )tokens;
                ( void )position;

                throw std::logic_error( "GemmaTransformer::draftTokens: no draft model runs on this device at this precision" );
            }
            else
            {
                const dim_t length = tokens.shape()[ 1 ];

                if ( tokens.shape()[ 0 ] != 1 || length < 2 || length > config_.getDecodeTokens() )
                {
                    throw std::invalid_argument( std::format(
                        "GemmaTransformer::draftTokens: tokens [{}, {}]; one sequence of 2 to {} tokens, the decode "
                        "tokens this network was built for", tokens.shape()[ 0 ], length, config_.getDecodeTokens() ) );
                }

                if ( !draft_sampler_ )
                {
                    draft_sampler_ = std::make_unique<DraftSamplerType>( this->getExecutionContext(),
                        SamplingConfig{}.withVocabularySize( drafter_->getConfig().getVocabSize() ) );
                }

                const KvCacheView sliding = lastSlidingLayerCache();
                const KvCacheView global = lastGlobalLayerCache();
                const SamplingParams greedy{ 0.0f, 1, 1.0f };

                for ( dim_t step = 0; step + 1 < length; ++step )
                {
                    const TokenIndexType token = tokens.view( shape_t{ 1, 1 }, step );
                    TokenIndexType next = tokens.view( shape_t{ 1, 1 }, step + 1 );

                    auto& logits = drafter_->decode( token_embedding_->forward( token ), position, sliding, global );

                    draft_sampler_->enqueueForwardOnDevice( logits, next, greedy, 0.0f );
                }
            }
        }

    public:

        /**
         * @brief Teacher-forced log-likelihood of `input` -- the corpus-perplexity path.
         *
         * Runs the same chunked prefill generation runs, but evaluates the head at EVERY
         * position rather than the last, in windows of `getLogLikelihoodWindow()` rows, and
         * reduces each window where the logits are (NextTokenLogProbabilityOp) before the next
         * overwrites it; the model synchronizes once, at the end. The final-logit softcap is
         * applied to each row before the log-softmax: the sampler applies it before sampling,
         * and a probability, unlike an argmax, is not invariant to it.
         *
         * The prefill overwrites the KV caches from position 0, as prefill() does; sequenceLogLikelihoodFrom
         * from its offset, as prefillFrom() does.
         *
         * @throws std::out_of_range when a token past the first is outside the vocabulary.
         */
        SequenceLogLikelihood sequenceLogLikelihood( const TokenIndexType& input ) override
        {
            return sequenceLogLikelihoodFrom( input, 0 );
        }

        /**
         * @brief The same, scoring only from `start_offset`: positions [0, start_offset) must already be resident
         * in the caches (rewindKvCache), as for prefillFrom. Scores the tokens after start_offset, each given
         * everything before it.
         */
        SequenceLogLikelihood sequenceLogLikelihoodFrom( const TokenIndexType& input, dim_t start_offset ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "GemmaTransformer must be built before calling sequenceLogLikelihood()." );

            const dim_t B = input.shape()[ 0 ];
            const dim_t T = input.shape()[ 1 ];

            if ( B != 1 )
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::sequenceLogLikelihood: batch must be 1, got {} -- the targets are the "
                    "sequence's own next tokens, which two rows cannot share", B ) );

            if ( T < 2 )
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::sequenceLogLikelihood: need at least 2 tokens to score one position, got {}", T ) );

            if ( start_offset < 0 || start_offset > T - 2 )
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::sequenceLogLikelihoodFrom: start_offset {} leaves no position to score in a "
                    "sequence of {}", start_offset, T ) );

            this->discardSavedPositionsAt( start_offset );

            const dim_t model_dim = config_.getModelDim();
            const dim_t vocab_size = config_.getVocabSize();
            const dim_t window = resolveLogLikelihoodWindow( prefill_chunk_size_ );

            auto host_tokens = toHost<TensorDataType::INT32>( input, this->getExecutionContext() );

            requireTokensInVocabulary( host_tokens.data(), T, vocab_size );

            if ( !log_likelihood_op_ )
            {
                log_likelihood_op_ = std::make_unique<LogLikelihoodOpType>(
                    this->getExecutionContext(), config_.getFinalLogitSoftcapping() );
            }

            log_likelihood_op_->begin( T - 1 );

            dim_t offset = start_offset;

            while ( offset < T )
            {
                const dim_t chunk_length = std::min<dim_t>( prefill_chunk_size_, T - offset );

                auto chunk_input = input.view( shape_t{ B, chunk_length }, offset );

                TensorType* block_input = &token_embedding_->forward( chunk_input );

                for ( auto* block : blocks_ )
                {
                    block_input = &block->prefill( *block_input, offset );
                }

                for ( dim_t start = 0; start < chunk_length; start += window )
                {
                    const dim_t rows = std::min<dim_t>( window, chunk_length - start );

                    // The sequence's last token predicts nothing, so a window holding only it
                    // has no work. Every other window has at least one scored position.
                    if ( offset + start + 1 >= T )
                        break;

                    auto window_input = block_input->view(
                        shape_t{ B, rows, model_dim }, start * model_dim );

                    auto& normalized = final_rmsnorm_->forward( window_input );
                    auto& logits = lm_head_->forward( normalized );

                    log_likelihood_op_->forward( logits, input, offset + start,
                        std::min<dim_t>( rows, T - 1 - ( offset + start ) ) );
                }

                offset += chunk_length;
            }

            this->setCachedLength( T );
            this->synchronize();

            SequenceLogLikelihood result;

            for ( const float log_probability : log_likelihood_op_->logProbabilities( T - 1 ).subspan( static_cast<std::size_t>( start_offset ) ) )
            {
                result.total_log_probability += log_probability;
            }

            result.scored_positions = T - 1 - start_offset;

            return result;
        }

        // ====================================================================
        // KV-cache orchestration
        // ====================================================================

        void resetKvCache()
        {
            for ( auto* block : blocks_ )
                block->resetKvCache();

            this->setCachedLength( 0 );
            this->discardDecodeRecordings();
            this->forgetSavedPositions();
        }

    protected:

        /**
         * @brief Whether every layer's KV cache accepts a rewind to `position` for prefix reuse.
         *
         * All-or-nothing from the caller's perspective: returns true only when every layer accepted. A sliding
         * layer's ring refuses once a write has wrapped over the window a continuation from `position` attends; the
         * rings of a saved position (savePosition) then return to it, when nothing has written inside it since
         * and `position` is one a ring may rewind to from there. On false the caller falls back to a full prefill,
         * which positionally overwrites all caches -- so a refusal needs no cleanup.
         */
        bool onRewindKvCache( dim_t position, dim_t cached_length ) override
        {
            if ( everyLayerAccepts( position, cached_length ) )
                return true;

            for ( const SavedPosition which : kSavedPositions )
            {
                const dim_t saved = this->savedPosition( which );

                // No saved position is -1, below every position asked for.
                if ( position > saved || saved > cached_length || !everyLayerAccepts( position, saved ) )
                    continue;

                restoreSavedRings( which );

                return true;
            }

            return false;
        }

        /**
         * @brief Copy the sliding layers' rings at `position` to host memory, so a later rewind to it, or a little
         * before it, succeeds after a long write has wrapped them (AssistantMasterSession.md 8.2).
         *
         * Ordered on the network's stream after the work before it, and before the work after it; the global layers'
         * caches are positional and keep the prefix themselves. A network whose sliding layers keep every position
         * keeps nothing.
         */
        bool onSavePosition( dim_t position, SavedPosition which ) override
        {
            if constexpr ( kLocalLayersRing )
            {
                auto& rings = saved_rings_[ indexOf( which ) ];
                std::size_t ring = 0;

                for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
                {
                    if ( config_.isGlobalLayer( i ) )
                        continue;

                    auto block = this->template getComponentAs<LocalBlockType>( blockName( i ) );

                    if ( rings.size() == ring )
                    {
                        // The most a ring's state takes: every row, once it has wrapped.
                        rings.push_back( this->makeHostStateBuffer( block->stateBytes( context_length_ ) ) );
                    }

                    block->copyStateOut( position, savedRing( which, ring, block->stateBytes( position ) ) );
                    ++ring;
                }

                return true;
            } else {
                ( void )position;
                ( void )which;

                return false;
            }
        }

        /// Every layer's cache rows; the rings saved for a rewind move out with the saved positions.
        void onSaveState( ModelState& state ) override
        {
            const dim_t length = this->cachedLength();

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                blocks_[ i ]->copyStateOut( length, this->layerBuffer( state, i, blocks_[ i ]->stateBytes( length ) ) );
            }

            std::swap( state.saved_position_layers, saved_rings_ );
        }

        void onRestoreState( ModelState& state ) override
        {
            const dim_t length = state.cached_length;

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                blocks_[ i ]->copyStateIn( length, this->savedLayer( state, i, blocks_[ i ]->stateBytes( length ) ) );
            }

            // Buffers the network held for another conversation go to the state, spent, to be reused.
            std::swap( state.saved_position_layers, saved_rings_ );
        }

    public:

        // ====================================================================
        // Accessors / Diagnostics
        // ====================================================================

        // Structural kind comes from the Network base (ComponentType::Network);
        // the architecture family is reported here.
        ModelType getModelType() const
        {
            return ModelType::Gemma;
        }

        // ====================================================================
        // The draft model (Gemma4Mtp.md 4.1)
        // ====================================================================

        /**
         * @brief Build a draft model beside the blocks: a child of this network, priced and built with it.
         *
         * Before build(). The network's configuration must allow decodeTokens() of the draft plus the token before
         * it (GemmaConfig::withDecodeTokens), since that is how the draft is checked.
         *
         * @param drafter_config The draft model's geometry, GemmaDrafter::configFromMetadata() of its weights.
         * @throws std::logic_error      when built already, or a draft model was added before.
         * @throws std::invalid_argument when the configuration allows fewer than two decode tokens.
         */
        void addDrafter( const GemmaConfig& drafter_config )
            requires ( kDraftModelRuns )
        {
            if ( this->isBuilt() || drafter_ != nullptr )
            {
                throw std::logic_error( "GemmaTransformer::addDrafter: before build(), once" );
            }

            if ( config_.getDecodeTokens() < 2 )
            {
                throw std::invalid_argument(
                    "GemmaTransformer::addDrafter: the network decodes one token at a time (GemmaConfig::withDecodeTokens), "
                    "so it cannot check a draft" );
            }

            // No context of its own: as a child it is given this network's, which it runs on (Gemma4Mtp.md 4.1).
            drafter_ = std::make_shared<DrafterType>( this->getName() + ".drafter", drafter_config, config_.getModelDim() );

            this->addComponent( drafter_ );
        }

        /// Whether a draft model was added.
        [[nodiscard]] bool hasDrafter() const noexcept
        {
            return drafter_ != nullptr;
        }

        /// Load the draft model's own weights file into the draft model added before build().
        void loadDrafterParameters( WeightsReader& reader )
            requires ( kDraftModelRuns )
        {
            if ( drafter_ == nullptr )
            {
                throw std::logic_error( "GemmaTransformer::loadDrafterParameters: no draft model was added" );
            }

            drafter_->loadParameters( reader );
        }

        // ====================================================================
        // Images (Gemma4Modality.md 5)
        // ====================================================================

        /**
         * @brief Build an image embedder beside the blocks: a child of this network, priced and built with it.
         *
         * Before build().
         *
         * @param image_config The embedder's geometry, GemmaImageEmbedderConfig::fromMetadata() of its weights.
         * @throws std::logic_error      when built already, or an embedder was added before.
         * @throws std::invalid_argument when its soft tokens are not this network's width, or an image could be longer
         *                               than the sliding layers' window, across which its tokens would not all attend.
         */
        void addImageEmbedder( const GemmaImageEmbedderConfig& image_config )
            requires ( kImageEmbedderRuns )
        {
            requireImagesFit( "addImageEmbedder", image_config.getModelDim(), image_config.getMaxPatches() );

            image_embedder_ = std::make_shared<ImageEmbedderType>( this->getName() + ".image_embedder", image_config, exec_context_.get() );
        }

        /**
         * @brief Build a vision tower beside the blocks in place of an image embedder, for the model that has one.
         *
         * Before build(), on addImageEmbedder()'s terms.
         *
         * @param tower_config The tower's geometry, GemmaVisionTowerConfig::fromMetadata() of its weights.
         * @param placement    Where its weights wait between images.
         */
        void addVisionTower( const GemmaVisionTowerConfig& tower_config,
            ImageWeightsPlacement placement = ImageWeightsPlacement::Device )
            requires ( kVisionTowerRuns )
        {
            requireImagesFit( "addVisionTower", tower_config.getModelDim(), tower_config.getMaxTokens() );

            vision_tower_ = std::make_shared<VisionTowerType>(
                this->getName() + ".vision_tower", tower_config, exec_context_.get(), placement );
        }

        /// Load the image weights file into the embedder or the tower added before build().
        void loadImageParameters( WeightsReader& reader )
            requires ( kImagesRun )
        {
            if ( !hasImageInput() )
                throw std::logic_error( "GemmaTransformer::loadImageParameters: no image embedder or vision tower was added" );

            visitImagePart( [&reader]( auto& part ) { part.loadParameters( reader ); } );
        }

        /// The bytes of each allocation the vision tower pins: none without one, or where its weights are on the device.
        [[nodiscard]] std::vector<std::size_t> hostImageBlocks( [[maybe_unused]] const BuildContext& context ) const
        {
            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr )
                    return vision_tower_->pinnedHostBlocks( imageContext( *vision_tower_, context ) );
            }

            return {};
        }

        /// The shortest prefill chunk a plan may choose: an image's tokens, which one chunk holds whole; zero for any.
        [[nodiscard]] dim_t shortestPrefillChunk() const noexcept
        {
            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr )
                    return vision_tower_->getConfig().getMaxTokens();
            }

            if constexpr ( kImageEmbedderRuns )
            {
                if ( image_embedder_ != nullptr )
                    return image_embedder_->getConfig().getMaxPatches();
            }

            return 0;
        }

        // ====================================================================
        // What Gemma 4's draft model reads (Gemma4Mtp.md 2.1)
        // ====================================================================

        /// The scaled token embedding of `token` [B, 1], in the embedding's output buffer until its next pass.
        TensorType& embed( const TokenIndexType& token )
        {
            return token_embedding_->forward( token );
        }

        /**
         * @brief The final-normed hidden state the head read last: [B, 1, model_dim] after a prefill (its last row) or a
         *        decode, [1, T, model_dim] after decodeTokens. The shape is the last called pass's; a replayed pass
         *        writes the same buffer and leaves the shape as it was, so after one finalNormedRow() is the reliable read.
         */
        const TensorType& finalNormedHidden() const
        {
            if ( normalized_ptr_ == nullptr )
                throw std::logic_error( "GemmaTransformer::finalNormedHidden: no prefill or decode has run" );

            return *normalized_ptr_;
        }

        /**
         * @brief Row `row` of the final-normed hidden state the last pass wrote, [1, 1, model_dim]: 0 after a prefill (its
         *        last position) or a decode, 0 to T - 1 after decodeTokens, whether the pass was called or replayed.
         *
         * Every pass writes its rows from the start of the final norm's output, so the row is read there by position.
         *
         * @throws std::invalid_argument when `row` is past the decode tokens the network was built for.
         */
        TensorType finalNormedRow( dim_t row ) const
        {
            if ( normalized_ptr_ == nullptr )
                throw std::logic_error( "GemmaTransformer::finalNormedRow: no prefill or decode has run" );

            if ( row < 0 || row >= config_.getDecodeTokens() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::finalNormedRow: row {} is not a row a pass of at most {} tokens writes",
                    row, config_.getDecodeTokens() ) );
            }

            const auto* rows = dynamic_cast<const TensorType*>( final_rmsnorm_->getOutputs().front() );
            const dim_t model_dim = config_.getModelDim();

            return rows->view( shape_t{ 1, 1, model_dim }, row * model_dim );
        }

        /// Throws unless a draft model runs here and the network was built with one.
        void requireDrafter( std::string_view call ) const
        {
            // The drafter is named only where it runs: at any other precision its type does not compile.
            if constexpr ( !kDraftModelRuns )
            {
                throw std::logic_error( std::format(
                    "GemmaTransformer::{}: no draft model runs on this device at this precision", call ) );
            }
            else
            {
                if ( drafter_ == nullptr || !this->isBuilt() )
                {
                    throw std::logic_error( std::format(
                        "GemmaTransformer::{}: this network was not built with a draft model (addDrafter)", call ) );
                }
            }
        }

        /// The cache of the last sliding layer, which the drafter's sliding layers attend.
        KvCacheView lastSlidingLayerCache() const
            requires ( kDecodesTokens )
        {
            for ( dim_t i = config_.getNumLayers() - 1; i >= 0; --i )
            {
                if ( !config_.isGlobalLayer( i ) )
                    return this->template getComponentAs<LocalBlockType>( blockName( i ) )->kvCacheView();
            }

            throw std::logic_error( "GemmaTransformer: no sliding layer" );
        }

        /// The cache of the last global layer, which the drafter's global layer attends.
        KvCacheView lastGlobalLayerCache() const
            requires ( kDecodesTokens )
        {
            for ( dim_t i = config_.getNumLayers() - 1; i >= 0; --i )
            {
                if ( config_.isGlobalLayer( i ) )
                    return this->template getComponentAs<GlobalBlockType>( blockName( i ) )->kvCacheView();
            }

            throw std::logic_error( "GemmaTransformer: no global layer" );
        }

        const GemmaConfig& getConfig() const noexcept
        {
            return config_;
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            visitImagePart( [&stats]( const auto& part ) { stats += part.getMemoryStats(); } );

            stats.device_state_bytes += block_workspace_.deviceStorageBytes();
            stats.device_state_bytes += gqa_workspace_.deviceStorageBytes();
            stats.device_state_bytes += prompt_chunks_.deviceStorageBytes();

            // When tied, lm_head and token_embedding report the same shared allocation;
            // subtract the lm_head contribution once so it is not double-counted (D7).
            if ( tie_word_embeddings_ && lm_head_ )
                stats.device_parameter_bytes -= lm_head_->getMemoryStats().device_parameter_bytes;

            // The execution context is this network's own, and what it holds is priced here once.
            const std::size_t granularity = allocationGranularity( this->getDeviceId() );
            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), config_.getDecodeTokens(), granularity ) );

            return stats;
        }

        /**
         * @brief What build( context ) would allocate for the whole model, without allocating.
         *
         * At the prefill chunk the context carries. Reads nothing from the device this network is
         * bound to, so one graph prices any device (Deployment.md section 4).
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            return requiredMemoryAtChunk( context, context.getResolvedPrefillSize() );
        }

        /**
         * @brief Whether any layer prefills unfused where the planner gives it a block of score rows
         *        (choosePrefillScoreRows): the global layers on Metal, at a head of 512.
         */
        bool wantsPrefillScoreRows() const noexcept
        {
            return GlobalBlockType::AttentionType::prefersUnfusedPrefill( config_.getGlobalHeadDim() )
                || LocalBlockType::AttentionType::prefersUnfusedPrefill( config_.getHeadDim() );
        }

        /**
         * @brief The chunk rungs choosePrefillChunk() walks for this family, largest first.
         *
         * Below 64 rows the GEMM M dimension is tensor-core-hostile on top of the weight re-read,
         * so the smallest rung is the floor rather than a step toward a smaller one.
         */
        static constexpr dim_t kPrefillChunkRungs[] = { 1024, 512, 256, 128, 64 };

    private:

        /**
         * @brief What build( context ) would allocate with the given prefill chunk.
         *
         * Mirrors onBuilding(): recurse with the same per-child contexts, then add the
         * transformer's own pooled buffers and apply the two no-double-count corrections.
         */
        MemoryStats requiredMemoryAtChunk( const BuildContext& context, std::int64_t prefill_chunk ) const
        {
            const auto& input_shape = context.inputShape();
            const dim_t B = input_shape[ 0 ];
            const dim_t T = input_shape[ 1 ];

            // The pooled workspace is installed on every block in inference mode
            // (allocateBlockWorkspace + installSharedWorkspace in onBuilding), and this
            // transformer accounts for it once below. Declaring it here is what stops each
            // block and each of its children from also counting their own slot.
            BuildContext block_context =
                context.forChild( shape_t{ B, T, config_.getModelDim() } )
                .withPrefillSize( prefill_chunk )
                .withInstalledOutput( context.isInferenceMode() )
                .withFusedDecode( context.isInferenceMode() )
                .withDecodeTokens( config_.getDecodeTokens() );

            const shape_t final_shape = context.isInferenceMode()
                ? shape_t{ B, headRows( prefill_chunk ), config_.getModelDim() }
                : shape_t{ B, T, config_.getModelDim() };

            const BuildContext final_context = context.forChild( final_shape );

            const std::string n = this->getName();

            MemoryStats stats;

            stats += this->template getComponentAs<TokenEmbeddingType>( n + ".temb" )
                ->getRequiredMemory( embeddingContext( context, prefill_chunk ) );

            for ( std::int64_t i = 0; i < config_.getNumLayers(); ++i )
            {
                const std::string block_name = n + ".tf_layer_" + std::to_string( i );

                if ( config_.isGlobalLayer( static_cast<dim_t>( i ) ) )
                {
                    stats += this->template getComponentAs<GlobalBlockType>( block_name )
                        ->getRequiredMemory( block_context );
                }
                else
                {
                    stats += this->template getComponentAs<LocalBlockType>( block_name )
                        ->getRequiredMemory( block_context );
                }
            }

            stats += this->template getComponentAs<RmsNormType>( n + ".rmsn_final" )
                ->getRequiredMemory( final_context );

            MemoryStats head_stats =
                this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" )
                    ->getRequiredMemory( final_context );

            stats += head_stats;

            if constexpr ( kDraftModelRuns )
            {
                if ( drafter_ != nullptr )
                    stats += drafter_->getRequiredMemory( drafterContext( context ) );
            }

            if constexpr ( kImageEmbedderRuns )
            {
                if ( image_embedder_ != nullptr )
                    stats += image_embedder_->getRequiredMemory( imageContext( *image_embedder_, context ) );
            }

            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr )
                {
                    stats += vision_tower_->getRequiredMemory(
                        imageContext( *vision_tower_, context ).withInstalledOutput( context.isInferenceMode() ) );
                }
            }

            const std::size_t granularity = context.getAllocationGranularity();

            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), config_.getDecodeTokens(), granularity ) );

            if ( context.isInferenceMode() )
            {
                stats.device_state_bytes +=
                    GemmaBlockWorkspace<TDeviceType, TPrecision>::requiredBytes( config_, B, prefill_chunk, granularity, towerBlockBytes( context ) );
                stats.device_state_bytes += gqaWorkspaceBytes(
                    B, T, prefill_chunk, resolveScoreBlock( context.getPrefillScoreRows(), prefill_chunk ), granularity );
                stats.device_state_bytes += PromptChunks<TDeviceType, TPrecision>::requiredBytes( B, prefill_chunk, config_.getModelDim(), granularity );
            }

            // Weight tying. The head reports the shared table (Linear reports an installed weight
            // rather than hiding it), so subtract it once. Matches getMemoryStats above.
            if ( config_.getTieWordEmbeddings() && context.isInferenceMode() )
            {
                stats.device_parameter_bytes -= head_stats.device_parameter_bytes;
            }

            return stats;
        }

    public:

        // The base sums children; when tied, lm_head shares the embedding table, so its
        // elements would be counted twice. Subtract them once to match getMemoryStats (D7).
        // The image part is not a child, so its own are added.
        dim_t parameterCount() const override
        {
            dim_t count = NetworkBase::parameterCount();

            if ( tie_word_embeddings_ && lm_head_ )
                count -= lm_head_->parameterCount();

            visitImagePart( [&count]( const auto& part ) { count += part.parameterCount(); } );

            return count;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << std::endl;
            oss << "Gemma Network: " << this->getName() << std::endl;
            oss << "Device: " << this->getDeviceId().toString() << std::endl;
            oss << config_.toString();

            if ( this->isBuilt() )
            {
                oss << "  Parameters: " << this->parameterCount() << std::endl;
                oss << "  Prefill chunk: " << prefill_chunk_size_ << std::endl;
            }

            return oss.str();
        }

        void loadParameters( WeightsReader& reader )
        {
            tie_word_embeddings_ = reader.getWeightsMetadata().tie_word_embeddings;

            const int device_index = this->getExecutionContext()->getDeviceId().index;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                auto [component_path, param_name] = parseParameterPath( full_name );

                ComponentPtr target = this->findComponent( component_path );
                target->loadParameter( param_name, blob );

                // The reader reuses its staging slot as soon as this returns,
                // and the quantize-on-load H2D is async on the op stream and does not
                // self-synchronize, so force completion here.
                this->getExecutionContext()->synchronize();
            };

            // Pinned on CUDA, the host's own memory on the CPU, shared memory on Metal.
            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>(
                consume, device_index );

            this->getExecutionContext()->synchronize();

            // Every tensor has landed, so the buffer full-precision weights were fitted through is
            // not held for the model's lifetime.
            this->getExecutionContext()->releaseLoadStaging();

            // Tie lm_head to the (raw) embedding table after all blobs stream. When tied,
            // lm_head.weight is absent from the file, so nothing was loaded into lm_head's
            // own allocation; we replace it with the shared table here (WeightTying.md D2).
            // On quantized bodies the table is INT6 and the head also adopts the shared
            // scales (D4 Design B).
            if ( tie_word_embeddings_ )
            {
                if constexpr ( TableQuantizationPolicy::kIsQuantized )
                {
                    lm_head_->installSharedWeight(
                        token_embedding_->getWeightTensorShared(),
                        token_embedding_->getWeightScalesTensorShared() );
                }
                else
                {
                    lm_head_->installSharedWeight( token_embedding_->getWeightTensorShared() );
                }
            }
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();
            const std::int64_t B = input_shape[ 0 ];
            const std::int64_t T = input_shape[ 1 ];

            context_length_ = T;

            // The chunk the caller resolved, threaded to every block (and its GQA op) via
            // block_context. The build never chooses one (Deployment.md section 7).
            prefill_chunk_size_ = context.getResolvedPrefillSize();

            // The block of score rows the caller resolved, or none: MUST be read as requiredMemoryAtChunk() reads it.
            prefill_score_block_ = resolveScoreBlock( context.getPrefillScoreRows(), prefill_chunk_size_ );

            // Blocks need full context length so GQA can size the KV cache; the block
            // handles the prefill/decode split internally.
            shape_t block_shape = { B, T, config_.getModelDim() };
            BuildContext block_context =
                BuildContext( block_shape, context.getRuntimeMode(), context.shouldInitializeParameters() )
                .withPrefillSize( prefill_chunk_size_ )
                .withFusedDecode( context.isInferenceMode() )
                .withDecodeTokens( config_.getDecodeTokens() );

            // Inference: final_rmsnorm and lm_head process the log-likelihood window or a multi-token decode's
            // tokens, one row for plain generation. MUST agree with requiredMemoryAtChunk().
            shape_t final_shape = context.isInferenceMode() ?
                shape_t{ B, headRows( prefill_chunk_size_ ), config_.getModelDim() }
                : shape_t{ B, T, config_.getModelDim() };

            BuildContext final_context( final_shape, context.getRuntimeMode(), context.shouldInitializeParameters() );

            token_embedding_ = this->template getComponentAs<TokenEmbeddingType>( this->getName() + ".temb" );
            token_embedding_->build( embeddingContext( context, prefill_chunk_size_ ) );

            // Shared per-block activation workspace (pooling): one slot set serves all
            // layers because the inference path runs exactly one block at a time.
            // Allocated before the layer loop so each block (and its components) can
            // skip self-allocation at build.
            if ( context.isInferenceMode() )
                allocateBlockWorkspace( B, towerBlockBytes( context ) );

            blocks_.clear();
            blocks_.reserve( static_cast<std::size_t>(config_.getNumLayers()) );

            for ( std::int64_t i = 0; i < config_.getNumLayers(); ++i )
            {
                const std::string block_name = this->getName() + ".tf_layer_" + std::to_string( i );

                // Heterogeneous layer list: the per-layer kind selects the GemmaBlock
                // instantiation (the two differ in head_dim / KV-heads / K=V / window / RoPE).
                if ( config_.isGlobalLayer( static_cast<dim_t>( i ) ) )
                {
                    auto block = this->template getComponentAs<GlobalBlockType>( block_name );

                    if ( context.isInferenceMode() )
                        block->installSharedWorkspace( block_workspace_ );

                    block->build( block_context );

                    // The global (unbounded) layers' flash decision MUST agree with prefillScoreWidth(): the
                    // cuBLASLt path would need an O(chunk x T_ctx) score buffer. Fused decode is declared on
                    // block_context above, so its scratch is part of the reservation.
                    if ( context.isInferenceMode() )
                    {
                        block->setUseFlashPrefill( usesFlashPrefillOnGlobalLayers( prefill_score_block_ ) );
                    }

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                }
                else
                {
                    auto block = this->template getComponentAs<LocalBlockType>( block_name );

                    if ( context.isInferenceMode() )
                        block->installSharedWorkspace( block_workspace_ );

                    block->build( block_context );

                    // Local (sliding) layers flash through the bounded-ring kernel variant, and read no shared
                    // preatt/att buffer when they do. MUST agree with prefillScoreWidth(), which allocates none
                    // once every layer flashes.
                    if ( context.isInferenceMode() )
                    {
                        block->setUseFlashPrefill( usesFlashPrefillOnLocalLayers( prefill_score_block_ ) );
                    }

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                }
            }

            final_rmsnorm_ = this->template getComponentAs<RmsNormType>( this->getName() + ".rmsn_final" );
            final_rmsnorm_->build( final_context );

            lm_head_ = this->template getComponentAs<LmHeadLinearType>( this->getName() + ".lm_head" );

            // Tied lm_head: install the shared embedding table BEFORE build so the head
            // never allocates its own [vocab_size, model_dim] weight (~0.7 GB INT6). Without
            // this, build allocates that weight and loadParameters immediately frees it when
            // it installs the shared table -- a wasted load-time VRAM transient that
            // raises the load high-water and lowers the loadable-context ceiling. The tie
            // flag comes from checkpoint metadata via config; token_embedding_ is built above
            // so its table/scales allocations already exist. Inference only (the shared table
            // is loaded/quantized by loadParameters). See WeightTying.md / GqaAttentionExtent
            // sibling BACKLOG item.
            // Adopt the config's tie decision now, not at loadParameters. onBuilding is where
            // tying actually happens, so leaving the member false until load left getMemoryStats
            // subtracting nothing while the head already held the shared table -- a ~2.0 GB
            // double-count on 12B for the whole window between build() and load.
            tie_word_embeddings_ = config_.getTieWordEmbeddings();

            if ( context.isInferenceMode() && config_.getTieWordEmbeddings() )
            {
                if constexpr ( TableQuantizationPolicy::kIsQuantized )
                    lm_head_->installSharedWeight(
                        token_embedding_->getWeightTensorShared(),
                        token_embedding_->getWeightScalesTensorShared() );
                else
                    lm_head_->installSharedWeight( token_embedding_->getWeightTensorShared() );
            }

            lm_head_->build( final_context );

            // Before the scratch reservation below: the draft model's decode attention shares the context's buffer.
            if constexpr ( kDraftModelRuns )
            {
                if ( drafter_ != nullptr )
                    drafter_->build( drafterContext( context ) );
            }

            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr && context.isInferenceMode() )
                    vision_tower_->installBlock( block_workspace_.block );
            }

            visitImagePart( [&]( auto& part ) { part.build( imageContext( part, context ) ); } );

            if ( context.isInferenceMode() )
            {
                allocateAndWireGqaWorkspace( B, input_shape[ 1 ] );
                prompt_chunks_.allocate( this->getExecutionContext()->getDeviceId(), B, prefill_chunk_size_, config_.getModelDim(), this->getName() + ".prompt" );
            }

            // Every operation shares the context's one scratch buffer. Reserving it at the largest
            // request, the figure the footprint reports, is what puts it in the footprint.
            this->getExecutionContext()->reserveScratch( this->getMemoryStats().device_scratch_bytes );

            normalized_ptr_ = nullptr;
            logits_ptr_ = nullptr;
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            NetworkBase::onTrainingModeChanging( training_mode );
        }

        void save_( ModelArchive& archive, SerializationMode /*mode*/ ) const override
        {
            SerializationMetadata meta = config_.toMetadata();
            meta.set( "type", "GemmaTransformer" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() );

            archive.writeMetadata( "transformer_meta.json", meta );
        }

    private:

        GemmaConfig config_;

        // The prefill chunk the caller resolved, taken from the BuildContext in onBuilding and
        // threaded to child components via BuildContext::withPrefillSize().
        std::int64_t prefill_chunk_size_{ 0 };

        // The positions every cache holds, from the BuildContext in onBuilding.
        dim_t context_length_{ 0 };

        // The sliding layers' rings as they stood at each saved position (onSavePosition), one copy a sliding layer, in
        // host memory: pinned on CUDA, the host's own on the Mac. Declared before exec_context_, which synchronizes
        // as it goes, so no copy is in flight when these are freed.
        std::array<std::vector<std::unique_ptr<ITensor>>, kSavedPositions.size()> saved_rings_;

        // Query positions an unfused prefill scores at a time, from the BuildContext in onBuilding; zero when it gave
        // none or no layer wants one, and every layer with a fused prefill then runs it.
        dim_t prefill_score_block_{ 0 };

        std::shared_ptr<TokenEmbeddingType> token_embedding_{ nullptr };
        // Non-owning, polymorphic view of the heterogeneous block list; the concrete
        // blocks are owned by the component tree (addComponent). Valid after build.
        std::vector<TransformerBlockType*> blocks_;
        std::shared_ptr<RmsNormType> final_rmsnorm_{ nullptr };
        std::shared_ptr<LmHeadLinearType> lm_head_{ nullptr };

        using LogLikelihoodOpType =
            typename OperationTraits<OperationType::NextTokenLogProbabilityOp, TDeviceType, TPrecision>::type;

        // Created at the first sequenceLogLikelihood(); holds no device memory.
        std::unique_ptr<LogLikelihoodOpType> log_likelihood_op_;

        // The draft model, when addDrafter() selected one; owned by the component tree as well.
        std::shared_ptr<DrafterType> drafter_{ nullptr };

        // What reads an image, when addImageEmbedder() or addVisionTower() selected it: one of the two at most. Held here and
        // not among the components, whose precision is the decoder's. Shared pointers, since one may hold a type that this
        // device never completes.
        std::shared_ptr<ImageEmbedderType> image_embedder_{ nullptr };
        std::shared_ptr<VisionTowerType> vision_tower_{ nullptr };

        using DraftSamplerType = typename OperationTraits<OperationType::SamplingOp, TDeviceType, TPrecision>::type;

        // The draft's argmax. Created at the first draft, as the model's own sampler is at its first token: its
        // vocabulary-wide scratch is outside the build's footprint.
        std::unique_ptr<DraftSamplerType> draft_sampler_;

        // Set from checkpoint metadata in loadParameters. When true, lm_head shares the
        // token embedding table (WeightTying.md) and lm_head.weight is absent from the file.
        bool tie_word_embeddings_{ false };

        // Shared per-block activation workspace (split scratch + one output slot per
        // graph position) -- inference only, owned here, one set serves all blocks
        // (exactly one layer is live at a time on the sequential path); blocks and
        // their components view prefixes. Sized at the wider (local vs global)
        // geometry, the same max-geometry convention as the GQA workspace below.
        GemmaBlockWorkspace<TDeviceType, TPrecision> block_workspace_{};

        // Shared GQA transient workspace -- inference only, owned here, shared across
        // all blocks. q_permute/v_out are sized at the MAX head_dim (global) so the
        // local layers reuse a prefix; preatt/att are head_dim-independent.
        GqaWorkspace<TDeviceType, TPrecision> gqa_workspace_{};

        // Activation pointers -- valid between prefill/decode and the next call.
        TensorType* normalized_ptr_{ nullptr };
        PromptChunks<TDeviceType, TPrecision> prompt_chunks_;
        TensorType* logits_ptr_{ nullptr };

        // Declared last so it is destroyed first -- cudaStreamSynchronize() fires in
        // releaseResources() before any tensor cudaFree() from members above.
        std::unique_ptr<IExecutionContext> exec_context_{ nullptr };

        /**
         * @brief Positions the head evaluates per pass, bounded by what a pass can supply.
         *
         * The head reads the block stack's output, and a prefill pass produces at most
         * prefill_chunk rows of it. Both onBuilding() and requiredMemoryAtChunk() resolve
         * through here, so the head cannot be built at one width and priced at another.
         */
        std::string blockName( dim_t index ) const
        {
            return this->getName() + ".tf_layer_" + std::to_string( index );
        }

        bool everyLayerAccepts( dim_t position, dim_t cached_length )
        {
            bool all_accepted = true;

            for ( auto* block : blocks_ )
                all_accepted = block->rewindKvCache( position, cached_length ) && all_accepted;

            return all_accepted;
        }

        /// Put the rings of a saved position back, ordered on the network's stream before what follows.
        void restoreSavedRings( SavedPosition which )
        {
            const dim_t position = this->savedPosition( which );
            std::size_t ring = 0;

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isGlobalLayer( i ) )
                    continue;

                auto block = this->template getComponentAs<LocalBlockType>( blockName( i ) );

                block->copyStateIn( position, savedRing( which, ring, block->stateBytes( position ) ) );
                ++ring;
            }
        }

        std::span<std::byte> savedRing( SavedPosition which, std::size_t ring, std::size_t bytes )
        {
            return std::span<std::byte>( static_cast<std::byte*>( saved_rings_[ indexOf( which ) ].at( ring )->rawData() ), bytes );
        }

        dim_t resolveLogLikelihoodWindow( dim_t prefill_chunk ) const
        {
            return std::min<dim_t>( config_.getLogLikelihoodWindow(), prefill_chunk );
        }

        /// Rows the final norm and the head are built for: a log-likelihood window, or a multi-token decode's tokens.
        dim_t headRows( dim_t prefill_chunk ) const
        {
            return std::max<dim_t>( resolveLogLikelihoodWindow( prefill_chunk ), config_.getDecodeTokens() );
        }

        // ====================================================================
        // Graph construction
        // ====================================================================

        void createGraph()
        {
            // Gemma scales the embedding output by sqrt(hidden_size). With weight tying
            // the table is stored raw and shared with lm_head, so the scale is applied at
            // runtime here instead of being folded into the converted table (WeightTying.md D5).
            TokenEmbeddingConfig embedding_config;
            embedding_config.withVocabSize( config_.getVocabSize() )
                .withEmbeddingDim( static_cast<std::size_t>(config_.getModelDim()) )
                .withEmbeddingScale( static_cast<float>(
                    std::sqrt( static_cast<double>( config_.getModelDim() ) ) ) );

            this->addComponent(
                std::make_shared<TokenEmbeddingType>( this->getName() + ".temb", embedding_config ) );

            // Heterogeneous transformer blocks: the same network config drives every
            // block; the kGlobal template flag selects the per-layer geometry from it.
            for ( std::int64_t i = 0; i < config_.getNumLayers(); ++i )
            {
                const std::string block_name = this->getName() + ".tf_layer_" + std::to_string( i );

                if ( config_.isGlobalLayer( static_cast<dim_t>( i ) ) )
                {
                    this->addComponent(
                        std::make_shared<GlobalBlockType>( block_name, config_, std::nullopt ) );
                }
                else
                {
                    this->addComponent(
                        std::make_shared<LocalBlockType>( block_name, config_, std::nullopt ) );
                }
            }

            // Final RMSNorm. Norm convention under investigation (Gemma 4 != Gemma 3); using RAW
            // (withUnitOffset default 0) to match the block norms -- see Gemma.Block.ixx createGraph.
            auto rms_config = RmsNormConfig( shape_t{ config_.getModelDim() } )
                .withEpsilon( config_.getRMSNormEpsilon() )
                .withBias( false );

            this->addComponent(
                std::make_shared<RmsNormType>( this->getName() + ".rmsn_final", rms_config, std::nullopt ) );

            // Language model head -- model_dim -> vocab_size, no bias. Allocated with its
            // own weight here; when the checkpoint sets tie_word_embeddings, loadParameters
            // replaces that weight with the shared (raw) embedding table (WeightTying.md).
            auto lm_head_config = LinearConfig( config_.getModelDim(), config_.getVocabSize() )
                .withBias( false );

            this->addComponent(
                std::make_shared<LmHeadLinearType>( this->getName() + ".lm_head", lm_head_config, std::nullopt ) );
        }

        // ====================================================================
        // Shared block scratch + GQA workspace
        // ====================================================================

        /**
         * @brief Whether the global layers prefill through the unbounded flash kernel: every build whose attention
         *        operation has one at the global head size, which the operation answers for its device and precision.
         *
         * No context threshold: on CUDA the kernel is 1.4x to 3.7x faster than the cuBLASLt pipeline at the global
         * layers' geometry from a 512-token prompt up (GqaFlashAttention.md 5.7), and has none in FP32. Metal fuses on
         * parity (MetalBackend.md 4.5), except where the operation prefers its unfused pipeline and the build has a
         * block of score rows for it (Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md section 8).
         *
         * @param score_block resolveScoreBlock()'s answer for the build asked about.
         */
        bool usesFlashPrefillOnGlobalLayers( dim_t score_block ) const
        {
            const dim_t head_size = config_.getGlobalHeadDim();

            return GlobalBlockType::AttentionType::supportsFlashPrefill( head_size )
                && !( score_block > 0 && GlobalBlockType::AttentionType::prefersUnfusedPrefill( head_size ) );
        }

        /**
         * @brief Whether the sliding layers prefill through the bounded-ring flash kernel, on CUDA 2.0x to 3.5x faster
         *        than their cuBLASLt pipeline: every build whose attention operation has one at the sliding head size,
         *        with the global layers' exception.
         */
        bool usesFlashPrefillOnLocalLayers( dim_t score_block ) const
        {
            const dim_t head_size = config_.getHeadDim();

            return LocalBlockType::AttentionType::supportsFlashPrefill( head_size )
                && !( score_block > 0 && LocalBlockType::AttentionType::prefersUnfusedPrefill( head_size ) );
        }

        /**
         * @brief The block of score rows a build context's value comes to: its rows where a layer wants a block,
         *        and zero -- no block, every layer fused where it can be -- where it carries none or no layer does.
         *
         * @throws std::invalid_argument when the block is longer than the chunk it is a block of.
         */
        dim_t resolveScoreBlock( dim_t score_rows, dim_t prefill_chunk ) const
        {
            if ( score_rows > prefill_chunk )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer: a block of {} prefill score rows is longer than the prefill chunk {}",
                    score_rows, prefill_chunk ) );
            }

            return wantsPrefillScoreRows() ? score_rows : 0;
        }

        /**
         * @brief Bytes the shared GQA prefill/decode scratch would take.
         *
         * Mirrors allocateAndWireGqaWorkspace(). The score buffers are the term that made
         * flash prefill worth ~1 GB at 64K -- score_width collapses to the ring capacity
         * once the global layers flash, and to nothing once every layer does, so this must
         * use the same prefillScoreWidth().
         */
        std::size_t gqaWorkspaceBytes(
            dim_t B, std::int64_t T_ctx, std::int64_t prefill_chunk, dim_t score_block, std::size_t granularity ) const
        {
            const dim_t HS_max = std::max( config_.getHeadDim(), config_.getGlobalHeadDim() );

            return gqaWorkspaceDeviceBytes<TDeviceType, TPrecision>( granularity, B, config_.getNumHeads(), HS_max, T_ctx,
                prefill_chunk, score_block > 0 ? score_block : prefill_chunk,
                prefillScoreWidth( T_ctx, prefill_chunk, score_block ) );
        }

        /// Clears the key bounds of a chunk that set them, however its passes end.
        class KeyBoundsScope
        {
        public:
            KeyBoundsScope( bool set, IExecutionContext* context ) noexcept
                : context_( set ? context : nullptr )
            {
            }

            ~KeyBoundsScope()
            {
                if ( context_ != nullptr )
                    context_->clearPrefillKeyBounds();
            }

            KeyBoundsScope( const KeyBoundsScope& ) = delete;
            KeyBoundsScope& operator=( const KeyBoundsScope& ) = delete;

        private:
            IExecutionContext* context_;
        };

        bool hasImageInput() const noexcept
        {
            bool found = false;
            visitImagePart( [&found]( const auto& ) { found = true; } );

            return found;
        }

        /// Call the action with the image embedder or the vision tower; not at all without one. Each type is named only where
        /// its operations exist.
        template<typename TAction>
        void visitImagePart( [[maybe_unused]] TAction&& action ) const
        {
            if constexpr ( kImageEmbedderRuns )
            {
                if ( image_embedder_ != nullptr )
                    action( *image_embedder_ );
            }

            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr )
                    action( *vision_tower_ );
            }
        }

        void requireImagesFit( const char* caller, dim_t model_dim, dim_t tokens ) const
        {
            if ( this->isBuilt() || hasImageInput() )
                throw std::logic_error( std::format( "GemmaTransformer::{}: before build(), once", caller ) );

            if ( model_dim != config_.getModelDim() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::{}: the image weights are for a model of width {}, and this one's is {}",
                    caller, model_dim, config_.getModelDim() ) );
            }

            if ( tokens > config_.getWindow() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::{}: an image of {} tokens is longer than the attention window of {}",
                    caller, tokens, config_.getWindow() ) );
            }
        }

        void requireImagesRead( dim_t sequences ) const
        {
            if ( !hasImageInput() )
            {
                throw std::logic_error( "GemmaTransformer::prefillWithImages: this network was built with neither an image "
                    "embedder (addImageEmbedder) nor a vision tower (addVisionTower)" );
            }

            if ( sequences != 1 )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer::prefillWithImages: images are read for one sequence, and the prompt has {}", sequences ) );
            }
        }

        /**
         * @brief Write each image of chunk [first, end) over its rows of the chunk's token embeddings, and let those rows
         *        attend to the image's last token.
         *
         * The embeddings are already scaled and a soft token is not (Gemma4Modality.md 5.1).
         *
         * @return Whether the chunk holds an image, so whether key bounds are set.
         */
        bool embedImages( TensorType& embeddings, dim_t first, dim_t end, std::span<const PlacedImage> images )
        {
            if constexpr ( kImagesRun )
            {
                const dim_t width = config_.getModelDim();
                std::vector<dim_t> bounds;

                for ( const PlacedImage& placed : images )
                {
                    if ( placed.end() <= first || placed.position >= end )
                        continue;

                    if ( bounds.empty() )
                    {
                        bounds.resize( static_cast<std::size_t>( end - first ) );
                        std::ranges::iota( bounds, first );
                    }

                    const dim_t row = placed.position - first;
                    auto rows = embeddings.view( shape_t{ 1, placed.image.tokens(), width }, row * width );

                    visitImagePart( [&]( auto& part ) { copy( part.embed( placed.image ), rows, this->getExecutionContext() ); } );
                    std::fill_n( bounds.begin() + row, placed.image.tokens(), placed.end() - 1 );
                }

                if ( bounds.empty() )
                    return false;

                this->getExecutionContext()->setPrefillKeyBounds( first, bounds );

                return true;
            }
            else
            {
                ( void )embeddings;
                ( void )first;
                ( void )end;
                ( void )images;

                return false;
            }
        }

        /// The context the image embedder is built and priced at: one image of the most patches it is given.
        static BuildContext imageContext( const ImageEmbedderType& embedder, const BuildContext& context )
        {
            const GemmaImageEmbedderConfig& image_config = embedder.getConfig();

            return context.forChild( shape_t{ 1, image_config.getMaxPatches(), image_config.getPatchDim() } );
        }

        /// The context the vision tower is built and priced at: one image of the most tokens it is given.
        static BuildContext imageContext( const VisionTowerType& tower, const BuildContext& context )
        {
            return context.forChild( shape_t{ 1, tower.getConfig().getMaxTokens(), tower.squareDim() } );
        }

        /// The context the draft model is built and priced at: the network's context, at the draft model's width.
        BuildContext drafterContext( const BuildContext& context ) const
            requires ( kDraftModelRuns )
        {
            const auto& input_shape = context.inputShape();

            return context.forChild( shape_t{ input_shape[ 0 ], input_shape[ 1 ], drafter_->getConfig().getModelDim() } );
        }

        /**
         * @brief The context the token embedding is built and priced at: in inference, one prefill chunk wide,
         *        since every inference pass embeds at most a chunk at a time.
         */
        static BuildContext embeddingContext( const BuildContext& context, std::int64_t prefill_chunk )
        {
            if ( !context.isInferenceMode() )
                return context;

            const auto& input_shape = context.inputShape();

            return context.forChild( shape_t{ input_shape[ 0 ], std::min<std::int64_t>( input_shape[ 1 ], prefill_chunk ) } );
        }

        std::int64_t prefillScoreWidth( std::int64_t T_ctx ) const
        {
            return prefillScoreWidth( T_ctx, prefill_chunk_size_, prefill_score_block_ );
        }

        /**
         * @brief Width of the shared prefill score buffer, for an explicit chunk so callers before build() can ask.
         *
         * A layer on the cuBLASLt path reads it across every cached column: the whole context for a global layer, or
         * for a sliding layer built without the ring cache, and the ring capacity (CudaGqaOp's cache_capacity_ for
         * kBounded) for a ring one. So it is the whole context when any layer of the first two kinds misses flash,
         * the ring capacity when only ring layers miss it, and zero -- no buffer -- when every layer flashes.
         */
        std::int64_t prefillScoreWidth( std::int64_t T_ctx, std::int64_t prefill_chunk, dim_t score_block ) const
        {
            const bool needs_whole_context = !usesFlashPrefillOnGlobalLayers( score_block )
                || ( !kLocalLayersRing && !usesFlashPrefillOnLocalLayers( score_block ) );

            if ( needs_whole_context )
                return T_ctx;

            if ( !usesFlashPrefillOnLocalLayers( score_block ) )
                return std::min<std::int64_t>( T_ctx, config_.getWindow() + prefill_chunk - 1 );

            return 0;
        }

        /// The bytes the vision tower needs of the blocks' workspace, zero without one.
        std::size_t towerBlockBytes( [[maybe_unused]] const BuildContext& context ) const
        {
            if constexpr ( kVisionTowerRuns )
            {
                if ( vision_tower_ != nullptr )
                    return vision_tower_->blockBytes( imageContext( *vision_tower_, context ) );
            }

            return 0;
        }

        void allocateBlockWorkspace( std::int64_t B, std::size_t least )
        {
            block_workspace_ = makeGemmaBlockWorkspace<TDeviceType, TPrecision>(
                config_, this->getExecutionContext()->getDeviceId(), B, prefill_chunk_size_,
                this->getName() + ".block_ws.", least );
        }

        void allocateAndWireGqaWorkspace( std::int64_t B, std::int64_t T_ctx )
        {
            // preatt/att carry the O(chunk x score_width) score matrix for the cuBLASLt path. The width MUST
            // match the flash decision set on the blocks in the build loop, or the cuBLASLt global path would
            // overflow a narrow buffer; both derive from usesFlashPrefillOnGlobalLayers().
            gqa_workspace_ = makeGqaWorkspace<TDeviceType, TPrecision>(
                this->getExecutionContext()->getDeviceId(), B, config_.getNumHeads(),
                std::max( config_.getHeadDim(), config_.getGlobalHeadDim() ),
                T_ctx, prefill_chunk_size_, prefill_score_block_ > 0 ? prefill_score_block_ : prefill_chunk_size_,
                prefillScoreWidth( T_ctx ), this->getName() + ".gqa_ws." );

            const GqaState gqa_state = gqa_workspace_.state();

            for ( auto* block : blocks_ )
                block->setState( gqa_state );
        }

        // ====================================================================
        // Helpers
        // ====================================================================

        std::pair<std::string, std::string> parseParameterPath( const std::string& full_name ) const
        {
            auto last_dot = full_name.rfind( '.' );

            if ( last_dot == std::string::npos )
                throw std::runtime_error( std::format( "Invalid parameter path: {}", full_name ) );

            return { full_name.substr( 0, last_dot ), full_name.substr( last_dot + 1 ) };
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            if ( input_shape.size() != 2 )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer: input must be rank 2 [B, T], got rank {}",
                    input_shape.size() ) );
            }

            if ( input_shape[ 0 ] < 1 || input_shape[ 1 ] < 1 )
            {
                throw std::invalid_argument( std::format(
                    "GemmaTransformer: B and T must be >= 1, got [{}, {}]",
                    input_shape[ 0 ], input_shape[ 1 ] ) );
            }
        }
    };
}
