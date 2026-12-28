/**
 * @file Qwen.ixx
 * @brief Qwen 3.8 decoder-only transformer network (inference: prefill + decode).
 *
 * The heterogeneous layer list is copied from GemmaTransformer, which is the one structure
 * in the tree that already solves this problem: build two block types, store both as
 * ITransformerBlock*, and drive them polymorphically (one virtual call per layer per token step,
 * negligible against the per-layer GEMMs). What is NOT copied is Gemma's `bool kGlobal`
 * flag: that is right for one mixer at two geometries, and Qwen's two kinds are different
 * mixers (Specifications/Dnn/Models/Qwen/Qwen3.8.md section 8, Phase 2 revision).
 *
 * ## Two block kinds, two memory models
 *
 * The published 27B geometry (`full_attention_interval: 4`) builds three QwenDeltaNetBlocks
 * per QwenAttentionBlock. The two kinds differ in more than their mixer:
 *
 *  - The attention layers hold a KV cache that GROWS with context, and share the pooled
 *    workspace and the GQA transient this network owns.
 *  - The DeltaNet layers hold a fixed-size recurrent state plus a short convolution window,
 *    neither of which depends on context length. Their activation slots share no width with
 *    the attention workspace's, so they pool through a SECOND workspace struct rather than a
 *    wider one. Both are owned here and both are counted once, by this network.
 *
 * One consequence reaches the product rather than the code: a DeltaNet layer refuses every
 * rewind, because a recurrent state is a lossy summary that cannot be rolled back to an earlier
 * position. Prefix reuse is therefore a return to a position saved beforehand (savePosition):
 * the DeltaNet layers put their host copy back and the attention layers rewind positionally.
 *
 * ## What this network cannot do yet
 *
 * Prefill runs the DeltaNet recurrence sequentially over the chunk (there is no chunked
 * UT-transform kernel yet), so long-prompt prefill on those layers is O(T) in steps.
 *
 * ## Untied tables
 *
 * Qwen 3.8 sets `tie_word_embeddings: false` -- two full-size tables, 1.271 B parameters
 * each. So unlike Gemma there is no weight-tying path here, and the two tables take
 * DIFFERENT policies from the plan: the embedding stays BF16 (section 5 moves it to host
 * memory, where it is a gather and never a multiply) while the head is FP4 because it drives
 * sampling and is re-read in full every decode step.
 *
 * The embedding table is HOST-RESIDENT on CUDA (section 8 item 6): 2.37 GiB of BF16 in
 * pinned memory, gathered across PCIe at 10 KiB per token, costing the card nothing.
 */

export module Dnn.Components.QwenTransformer;

import std;
import Dnn.Components.QwenConfig;
import Dnn.Components.QwenAttentionBlock;
import Dnn.Components.QwenDeltaNetBlock;
import Dnn.Components.QwenPrecisionPlan;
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
import Dnn.ModelType;
import Dnn.RuntimeMode;
import Dnn.Components.TokenEmbedding;
import Dnn.Components.Linear;
import Dnn.Components.RmsNorm;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.Weight.PrecisionPlan;
import Dnn.Quantization.KvCache.Policy;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceId;
import Compute.DeviceTypeTraits;
import Compute.GqaState;
import Compute.GqaWorkspace;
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
     * @brief Qwen 3.8 transformer (decoder-only) for autoregressive inference.
     *
     * Graph: TokenEmbedding -> [QwenAttentionBlock | QwenDeltaNetBlock] x N -> RmsNorm ->
     * Linear (lm_head).
     *
     * @tparam TWeightPlan A precision plan (or a bare policy, which lifts to a uniform one).
     *                     The network requires the embedding and head roles on top of what
     *                     its blocks require -- no block instantiates a table.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision,
        typename TWeightPlan = NoWeightQuant, KvCachePolicy TKvCachePolicy = NoKvCompression>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
              && EmbeddingPrecisionRole<PrecisionPlanFor<TWeightPlan>>
              && LanguageModelHeadRole<PrecisionPlanFor<TWeightPlan>>
    class QwenTransformer : public LanguageModelNetwork<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using NetworkBase = LanguageModelNetwork<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        using PrecisionPlan = PrecisionPlanFor<TWeightPlan>;

        // The two tables take different policies because they are different allocations.
        // Gemma's TableQuantizationPolicy exists to keep ONE shared table consistent across
        // two consumers; with tying off there is nothing to keep consistent, and section 5
        // prices the two separately.
        //
        // The table is HOST-RESIDENT on CUDA (section 5, item 6): 1.271 B parameters at
        // 2.37 GiB, gathered at 10 KiB per token over PCIe. It is a family property rather
        // than a plan role, because the plan states a storage FORMAT and this is a decision
        // about where those bytes sit -- the same table at the same precision either way.
        // Where the device's memory is the host's -- the CPU, Metal's unified memory -- the axis has no second
        // position, so the condition is a property of the device, not a preference.
        static constexpr EmbeddingTableResidency kEmbeddingTableResidency =
            DeviceTypeTraits<TDeviceType>::memory_separate_from_host
            ? EmbeddingTableResidency::Host : EmbeddingTableResidency::Device;

        using TokenEmbeddingType = TokenEmbedding<TDeviceType, dtype_t::INT32, TPrecision,
            typename PrecisionPlan::EmbeddingTable, kEmbeddingTableResidency>;
        using LmHeadLinearType = Linear<TDeviceType, TPrecision, typename PrecisionPlan::LanguageModelHead>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;

        using AttentionBlockType = QwenAttentionBlock<TDeviceType, TPrecision, TWeightPlan, TKvCachePolicy>;
        using DeltaNetBlockType = QwenDeltaNetBlock<TDeviceType, TPrecision, TWeightPlan>;
        using TransformerBlockType = ITransformerBlock<TDeviceType, TPrecision>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;
        using ComponentPtr = typename NetworkBase::ComponentPtr;

        explicit QwenTransformer( const std::string& name, const QwenConfig& config, DeviceId device_id )
            : NetworkBase( name ), config_( config ), exec_context_( createExecutionContext( device_id ) )
        {
            config_.validate();

            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument(
                    std::format( "QwenTransformer: device type mismatch: expected {}, got {}",
                        deviceTypeToString( TDeviceType ),
                        deviceTypeToString( device_id.type ) ) );
            }

            createGraph();

            this->setExecutionContext( exec_context_.get() );
        }

        ~QwenTransformer() override = default;

        // ====================================================================
        // Compute interface (inference-only)
        // ====================================================================

        TensorType& forward( const TokenIndexType& /*input*/ ) override
        {
            throw std::runtime_error(
                "QwenTransformer is inference-only; use prefill()/decode() for autoregressive generation." );
        }

        TokenIndexType& backward( const TokenIndexType& /*input*/, const TensorType& /*output_grad*/ ) override
        {
            throw std::runtime_error( "QwenTransformer is inference-only; backward() is not implemented." );
        }

        TensorType& prefill( const TokenIndexType& input ) override
        {
            return prefillFrom( input, 0 );
        }

        /**
         * @brief Chunked prefill starting at an absolute position (prompt-prefix reuse).
         *
         * `input` is the FULL prompt tensor, so token index and absolute position coincide. A
         * start_offset above 0 continues the DeltaNet layers from the state they hold, so it is
         * correct only after a rewind to the saved position put that state back.
         */
        TensorType& prefillFrom( const TokenIndexType& input, dim_t start_offset ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "QwenTransformer must be built before calling prefill()." );

            const std::int64_t T_prompt = input.shape()[ 1 ];

            if ( start_offset < 0 || start_offset >= T_prompt )
                throw std::invalid_argument( std::format(
                    "QwenTransformer::prefillFrom: start_offset {} must lie inside the prompt (length {})",
                    start_offset, T_prompt ) );

            this->discardSavedPositionsAt( start_offset );

            std::int64_t offset = start_offset;

            TensorType* last_block_out = nullptr;

            prompt_chunks_.begin();

            while ( offset < T_prompt )
            {
                const std::int64_t T_actual = std::min<std::int64_t>( prefill_chunk_size_, T_prompt - offset );

                const auto chunk_input = prompt_chunks_.chunk( input, offset, T_actual, this->getExecutionContext() );

                TensorType* block_input = &token_embedding_->forward( chunk_input );

                for ( auto* block : blocks_ )
                {
                    auto& block_out = block->prefill( *block_input, offset );
                    block_input = &block_out;
                }

                last_block_out = block_input;
                offset += T_actual;
            }

            // Last position only. The head emits TPrecision, so at 248,320 vocabulary a BF16
            // logit row is 0.474 MiB and materializing a whole chunk's rows would allocate
            // 0.237 GiB at chunk 512 -- the first of the two constraints section 5 draws from
            // the decode budget.
            const auto last_pos = prompt_chunks_.lastRows( *last_block_out, this->getExecutionContext() );

            normalized_ptr_ = &final_rmsnorm_->forward( last_pos );
            logits_ptr_ = &lm_head_->forward( *normalized_ptr_ );

            this->setCachedLength( T_prompt );

            return *logits_ptr_;
        }

        /**
         * @brief Teacher-forced log-likelihood of `input` -- the corpus-perplexity path.
         *
         * Runs the same prefill the generation path runs, but evaluates the head at EVERY
         * position instead of the final one, reading off the probability the model gave to
         * the token that actually followed. A whole chunk of logit rows cannot be
         * materialized at once (section 5), so the head is evaluated in windows of
         * `getLogLikelihoodWindow()` rows inside the chunk loop, and each window is
         * reduced where the logits are (NextTokenLogProbabilityOp) before the next overwrites
         * it; the model synchronizes once, at the end. The host reduction,
         * Dnn::nextTokenLogProbability, is the op's oracle.
         *
         * A window of 1 is valid and costs one head evaluation per token, which is decode's
         * price. Widening trades memory for passes and changes no result.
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
                throw std::runtime_error( "QwenTransformer must be built before calling sequenceLogLikelihood()." );

            const dim_t B = input.shape()[ 0 ];
            const dim_t T = input.shape()[ 1 ];

            if ( B != 1 )
                throw std::invalid_argument( std::format(
                    "QwenTransformer::sequenceLogLikelihood: batch must be 1, got {} -- the targets are the "
                    "sequence's own next tokens, which two rows cannot share", B ) );

            if ( T < 2 )
                throw std::invalid_argument( std::format(
                    "QwenTransformer::sequenceLogLikelihood: need at least 2 tokens to score one position, got {}", T ) );

            if ( start_offset < 0 || start_offset > T - 2 )
                throw std::invalid_argument( std::format(
                    "QwenTransformer::sequenceLogLikelihoodFrom: start_offset {} leaves no position to score in a "
                    "sequence of {}", start_offset, T ) );

            const dim_t model_dim = config_.getModelDim();
            const dim_t vocab_size = config_.getVocabSize();
            const dim_t head_positions = resolveLogLikelihoodWindow( prefill_chunk_size_ );

            auto host_tokens = toHost<TensorDataType::INT32>( input, this->getExecutionContext() );

            requireTokensInVocabulary( host_tokens.data(), T, vocab_size );

            if ( !log_likelihood_op_ )
            {
                log_likelihood_op_ = std::make_unique<LogLikelihoodOpType>( this->getExecutionContext(), 0.0f );
            }

            log_likelihood_op_->begin( T - 1 );

            this->discardSavedPositionsAt( start_offset );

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

                for ( dim_t start = 0; start < chunk_length; start += head_positions )
                {
                    const dim_t rows = std::min<dim_t>( head_positions, chunk_length - start );

                    // The sequence's last token predicts nothing, so a window holding only it
                    // has no work. Every other window has at least one scored position.
                    if ( offset + start + 1 >= T )
                        break;

                    auto window = block_input->view(
                        shape_t{ B, rows, model_dim }, start * model_dim );

                    auto& normalized = final_rmsnorm_->forward( window );
                    auto& logits = lm_head_->forward( normalized );

                    // Qwen applies no final-logit softcap.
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

    protected:

        TensorType& onDecode( const TokenIndexType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "QwenTransformer must be built before calling decode()." );

            this->discardSavedPositionsAt( position );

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

        /// Copy every DeltaNet layer's recurrent state and convolution windows to the host.
        void holdDecodeState() override
        {
            held_decode_state_.clear();

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    continue;

                auto block = this->template getComponentAs<DeltaNetBlockType>( blockName( i ) );
                auto snapshot = block->makeStateSnapshot();
                block->snapshotState( snapshot );
                held_decode_state_.push_back( std::move( snapshot ) );
            }
        }

        void restoreDecodeState() override
        {
            std::size_t held = 0;

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    continue;

                this->template getComponentAs<DeltaNetBlockType>( blockName( i ) )->restoreState( held_decode_state_.at( held++ ) );
            }
        }

        void releaseDecodeState() override
        {
            // A copy back from these may still be on the stream.
            exec_context_->synchronize();

            held_decode_state_.clear();
            held_decode_state_.shrink_to_fit();
        }

        /**
         * @brief Whether every layer's cache accepts a rewind to `position`. All-or-nothing to the caller.
         */
        bool onRewindKvCache( dim_t position, dim_t cached_length ) override
        {
            // The DeltaNet layers refuse every rewind; only a return to a saved position is possible, by
            // putting their copy back. The attention layers are asked first, since their answer changes nothing.
            const auto which = std::ranges::find_if( kSavedPositions,
                [&]( SavedPosition saved ) { return this->savedPosition( saved ) == position; } );

            if ( position < 0 || which == kSavedPositions.end() )
                return false;

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) && !blocks_[ i ]->rewindKvCache( position, cached_length ) )
                    return false;
            }

            const auto& snapshots = saved_state_[ indexOf( *which ) ];
            std::size_t saved = 0;

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    continue;

                this->template getComponentAs<DeltaNetBlockType>( blockName( i ) )->restoreState( snapshots.at( saved++ ) );
            }

            return true;
        }

        /// Copy every DeltaNet layer's recurrent state and convolution windows to the host, for a later return. Not
        /// waited for: a wait here is a wait for the first token.
        bool onSavePosition( dim_t, SavedPosition which ) override
        {
            auto& snapshots = saved_state_[ indexOf( which ) ];
            const bool allocate = snapshots.empty();
            std::size_t saved = 0;

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                    continue;

                auto block = this->template getComponentAs<DeltaNetBlockType>( blockName( i ) );

                if ( allocate )
                    snapshots.push_back( block->makeStateSnapshot() );

                block->snapshotState( snapshots.at( saved++ ) );
            }

            return true;
        }

        /// The attention layers' cache rows and the DeltaNet layers' recurrent state and windows; the copies kept for
        /// a return to the saved positions move out with them.
        void onSaveState( ModelState& state ) override
        {
            const dim_t length = this->cachedLength();

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                blocks_[ i ]->copyStateOut( length, this->layerBuffer( state, i, blocks_[ i ]->stateBytes( length ) ) );
            }

            for ( const SavedPosition which : kSavedPositions )
                state.saved_position_layers[ indexOf( which ) ] = takeSavedState( which );
        }

        void onRestoreState( ModelState& state ) override
        {
            const dim_t length = state.cached_length;

            for ( std::size_t i = 0; i < blocks_.size(); ++i )
            {
                blocks_[ i ]->copyStateIn( length, this->savedLayer( state, i, blocks_[ i ]->stateBytes( length ) ) );
            }

            // The copies the network held for another conversation go to the state, spent.
            for ( const SavedPosition which : kSavedPositions )
            {
                auto held = takeSavedState( which );
                giveSavedState( which, std::move( state.saved_position_layers[ indexOf( which ) ] ) );
                state.saved_position_layers[ indexOf( which ) ] = std::move( held );
            }
        }

    public:

        // ====================================================================
        // KV-cache orchestration
        // ====================================================================

        void resetKvCache()
        {
            for ( auto* block : blocks_ )
                block->resetKvCache();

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

            stats.device_state_bytes += block_workspace_.deviceStorageBytes();
            stats.device_state_bytes += deltanet_workspace_.deviceStorageBytes();
            stats.device_state_bytes += gqa_workspace_.deviceStorageBytes();
            stats.device_state_bytes += prompt_chunks_.deviceStorageBytes();

            // The execution context is this network's own, and what it holds is priced here once.
            const std::size_t granularity = allocationGranularity( this->getDeviceId() );
            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), 1, granularity ) );

            // No weight-tying correction: the tables are untied, so nothing is shared and
            // nothing is double-counted.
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
         * @brief The chunk rungs choosePrefillChunk() walks for this family, largest first.
         *
         * Inherited from Gemma: below 64 rows the GEMM M dimension is tensor-core-hostile on top
         * of the weight re-read, so the smallest rung is the floor.
         */
        static constexpr dim_t kPrefillChunkRungs[] = { 1024, 512, 256, 128, 64 };

        /**
         * @brief Whether any layer prefills unfused where the planner gives it a block of score rows
         *        (choosePrefillScoreRows): none of this family's does.
         */
        bool wantsPrefillScoreRows() const noexcept
        {
            return false;
        }

    private:

        /**
         * @brief What build( context ) would allocate with the given prefill chunk.
         */
        MemoryStats requiredMemoryAtChunk( const BuildContext& context, dim_t prefill_chunk ) const
        {
            const auto& input_shape = context.inputShape();
            const dim_t B = input_shape[ 0 ];
            const dim_t T = input_shape[ 1 ];

            BuildContext block_context =
                context.forChild( shape_t{ B, T, config_.getModelDim() } )
                .withPrefillSize( prefill_chunk )
                .withInstalledOutput( context.isInferenceMode() )
                .withFusedDecode( context.isInferenceMode() );

            const shape_t final_shape = context.isInferenceMode()
                ? shape_t{ B, resolveLogLikelihoodWindow( prefill_chunk ), config_.getModelDim() }
                : shape_t{ B, T, config_.getModelDim() };

            const BuildContext final_context = context.forChild( final_shape );

            const std::string n = this->getName();

            MemoryStats stats;

            stats += this->template getComponentAs<TokenEmbeddingType>( n + ".temb" )
                ->getRequiredMemory( embeddingContext( context, prefill_chunk ) );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                {
                    stats += this->template getComponentAs<AttentionBlockType>( blockName( i ) )
                        ->getRequiredMemory( block_context );
                }
                else
                {
                    stats += this->template getComponentAs<DeltaNetBlockType>( blockName( i ) )
                        ->getRequiredMemory( block_context );
                }
            }

            stats += this->template getComponentAs<RmsNormType>( n + ".rmsn_final" )
                ->getRequiredMemory( final_context );

            stats += this->template getComponentAs<LmHeadLinearType>( n + ".lm_head" )
                ->getRequiredMemory( final_context );

            const std::size_t granularity = context.getAllocationGranularity();

            stats.device_state_bytes += this->getExecutionContext()->getHeldDeviceBytes( granularity );
            stats.device_scratch_bytes = std::max( stats.device_scratch_bytes,
                NetworkBase::samplingScratchBytes( config_.getVocabSize(), 1, granularity ) );

            if ( context.isInferenceMode() )
            {
                stats.device_state_bytes += blockWorkspaceBytes( B, prefill_chunk, granularity );
                stats.device_state_bytes += gqaWorkspaceBytes( B, T, prefill_chunk, granularity );
                stats.device_state_bytes += PromptChunks<TDeviceType, TPrecision>::requiredBytes( B, prefill_chunk, config_.getModelDim(), granularity );

                if ( hasDeltaNetLayers() )
                    stats.device_state_bytes += deltaNetWorkspaceBytes( B, prefill_chunk, granularity );
            }

            return stats;
        }

    public:

        ModelType getModelType() const
        {
            return ModelType::Qwen;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << std::endl;
            oss << "Qwen Network: " << this->getName() << std::endl;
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
            const int device_index = this->getExecutionContext()->getDeviceId().index;

            auto consume = [&]( const std::string& full_name, const Serialization::ITensorBlob& blob )
            {
                auto [component_path, param_name] = parseParameterPath( full_name );

                ComponentPtr target = this->findComponent( component_path );
                target->loadParameter( param_name, blob );

                // The reader reuses its staging slot as soon as this returns, and a
                // quantize-on-load H2D is async on the op stream and does not self-
                // synchronize, so force completion here.
                this->getExecutionContext()->synchronize();
            };

            // Pinned on CUDA, the host's own memory on the CPU, shared memory on Metal.
            reader.streamTensorBlobs<typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource>(
                consume, device_index );

            this->getExecutionContext()->synchronize();

            // Every tensor has landed, so the buffer full-precision weights were fitted through is
            // not held for the model's lifetime.
            this->getExecutionContext()->releaseLoadStaging();

            // No tying step: Qwen's tables are independent and both arrive from the file.
        }

    protected:

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();
            const dim_t B = input_shape[ 0 ];
            const dim_t T = input_shape[ 1 ];

            // The chunk the caller resolved; the build never chooses one (Deployment.md section 7).
            prefill_chunk_size_ = context.getResolvedPrefillSize();

            // Blocks need the full context length so the attention can size its KV cache;
            // the block handles the prefill/decode split internally.
            BuildContext block_context =
                BuildContext( shape_t{ B, T, config_.getModelDim() },
                    context.getRuntimeMode(), context.shouldInitializeParameters() )
                .withPrefillSize( prefill_chunk_size_ )
                .withFusedDecode( context.isInferenceMode() );

            // Inference: final_rmsnorm and lm_head process the configured head positions,
            // which is one row for generation. MUST agree with getRequiredMemory().
            shape_t final_shape = context.isInferenceMode()
                ? shape_t{ B, resolveLogLikelihoodWindow( prefill_chunk_size_ ), config_.getModelDim() }
                : shape_t{ B, T, config_.getModelDim() };

            BuildContext final_context(
                final_shape, context.getRuntimeMode(), context.shouldInitializeParameters() );

            token_embedding_ = this->template getComponentAs<TokenEmbeddingType>( this->getName() + ".temb" );
            token_embedding_->build( embeddingContext( context, prefill_chunk_size_ ) );

            if ( context.isInferenceMode() )
            {
                allocateBlockWorkspace( B );

                if ( hasDeltaNetLayers() )
                    allocateDeltaNetWorkspace( B );
            }

            blocks_.clear();
            blocks_.reserve( static_cast<std::size_t>( config_.getNumLayers() ) );

            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                {
                    auto block = this->template getComponentAs<AttentionBlockType>( blockName( i ) );

                    if ( context.isInferenceMode() )
                        block->installSharedWorkspace( block_workspace_ );

                    block->build( block_context );

                    if ( context.isInferenceMode() )
                    {
                        // The flash decision MUST agree with prefillScoreWidth() below. Fused decode
                        // is declared on block_context.
                        block->setUseFlashPrefill( usesFlashPrefill() );
                    }

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                }
                else
                {
                    // Its own workspace, not the attention one: the DeltaNet transients are
                    // shaped by the mixer's geometry -- key/value widths, a per-head view --
                    // and share no width with the attention block's slots.
                    auto block = this->template getComponentAs<DeltaNetBlockType>( blockName( i ) );

                    if ( context.isInferenceMode() )
                        block->installSharedWorkspace( deltanet_workspace_ );

                    block->build( block_context );

                    blocks_.push_back( static_cast<TransformerBlockType*>( block.get() ) );
                }
            }

            final_rmsnorm_ = this->template getComponentAs<RmsNormType>( this->getName() + ".rmsn_final" );
            final_rmsnorm_->build( final_context );

            lm_head_ = this->template getComponentAs<LmHeadLinearType>( this->getName() + ".lm_head" );
            lm_head_->build( final_context );

            if ( context.isInferenceMode() )
            {
                allocateAndWireGqaWorkspace( B, T );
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
            meta.set( "type", "QwenTransformer" )
                .set( "version", std::int64_t( 1 ) )
                .set( "name", this->getName() );

            archive.writeMetadata( "transformer_meta.json", meta );
        }

    private:

        QwenConfig config_;

        // The prefill chunk the caller resolved, taken from the BuildContext in onBuilding and
        // threaded to child components via BuildContext::withPrefillSize().
        dim_t prefill_chunk_size_{ 0 };

        std::shared_ptr<TokenEmbeddingType> token_embedding_{ nullptr };
        // Non-owning, polymorphic view of the layer list; the concrete blocks are owned by
        // the component tree (addComponent). Valid after build. Held as ITransformerBlock* even
        // though every element is an attention block today -- that is what the DeltaNet block
        // slots into without touching the loops.
        std::vector<TransformerBlockType*> blocks_;

        // Host copies the decode self-check takes, one per DeltaNet layer (holdDecodeState).
        std::vector<typename DeltaNetBlockType::StateSnapshot> held_decode_state_;

        // Host copies savePosition() takes, one per DeltaNet layer for each saved position. Separate from the
        // self-check's copies, which a decode step takes and frees while a saved position stays valid.
        std::array<std::vector<typename DeltaNetBlockType::StateSnapshot>, kSavedPositions.size()> saved_state_;

        using SnapshotPiece = Tensor<TensorDataType::FP32, HostReadableStagingMemoryResource<TDeviceType>>;

        /// One saved position's pieces moved out, three a DeltaNet layer, for a ModelState; the network keeps none.
        std::vector<std::unique_ptr<ITensor>> takeSavedState( SavedPosition which )
        {
            auto& snapshots = saved_state_[ indexOf( which ) ];
            std::vector<std::unique_ptr<ITensor>> pieces;

            for ( auto& snapshot : snapshots )
            {
                pieces.push_back( std::make_unique<SnapshotPiece>( std::move( snapshot.query_key_window ) ) );
                pieces.push_back( std::make_unique<SnapshotPiece>( std::move( snapshot.value_window ) ) );
                pieces.push_back( std::make_unique<SnapshotPiece>( std::move( snapshot.recurrent ) ) );
            }

            snapshots.clear();

            return pieces;
        }

        /// The reverse of takeSavedState.
        void giveSavedState( SavedPosition which, std::vector<std::unique_ptr<ITensor>> pieces )
        {
            auto& snapshots = saved_state_[ indexOf( which ) ];
            snapshots.clear();

            if ( pieces.size() % 3 != 0 )
                throw std::invalid_argument( "QwenTransformer::restoreState: a saved position of another network" );

            const auto take = [&]( std::size_t index ) { return std::move( static_cast<SnapshotPiece&>( *pieces[ index ] ) ); };

            for ( std::size_t i = 0; i < pieces.size(); i += 3 )
                snapshots.push_back( typename DeltaNetBlockType::StateSnapshot{ take( i ), take( i + 1 ), take( i + 2 ) } );
        }

        std::shared_ptr<RmsNormType> final_rmsnorm_{ nullptr };
        std::shared_ptr<LmHeadLinearType> lm_head_{ nullptr };

        using LogLikelihoodOpType =
            typename OperationTraits<OperationType::NextTokenLogProbabilityOp, TDeviceType, TPrecision>::type;

        // Created at the first sequenceLogLikelihood(); holds no device memory.
        std::unique_ptr<LogLikelihoodOpType> log_likelihood_op_;

        QwenAttentionBlockWorkspace<TDeviceType, TPrecision> block_workspace_{};

        // The DeltaNet layers' pooled activation slots -- allocated only when the geometry
        // actually has DeltaNet layers, so an all-attention configuration pays nothing.
        QwenDeltaNetBlockWorkspace<TDeviceType, TPrecision> deltanet_workspace_{};

        // Shared GQA transient workspace -- inference only, owned here, shared across all
        // attention blocks (exactly one layer is live at a time on the sequential path).
        GqaWorkspace<TDeviceType, TPrecision> gqa_workspace_{};

        // Activation pointers -- valid between prefill/decode and the next call.
        TensorType* normalized_ptr_{ nullptr };
        PromptChunks<TDeviceType, TPrecision> prompt_chunks_;
        TensorType* logits_ptr_{ nullptr };

        // Declared last so it is destroyed first -- cudaStreamSynchronize() fires in
        // releaseResources() before any tensor cudaFree() from the members above.
        std::unique_ptr<IExecutionContext> exec_context_{ nullptr };

        std::string blockName( dim_t layer_index ) const
        {
            return this->getName() + ".tf_layer_" + std::to_string( layer_index );
        }

        void createGraph()
        {
            TokenEmbeddingConfig embedding_config;
            embedding_config.withVocabSize( config_.getVocabSize() )
                .withEmbeddingDim( static_cast<std::size_t>( config_.getModelDim() ) );

            this->addComponent(
                std::make_shared<TokenEmbeddingType>( this->getName() + ".temb", embedding_config ) );

            // The heterogeneous layer list: three DeltaNet layers per full-attention layer
            // at the published interval of 4. Both kinds are stored as ITransformerBlock* and
            // driven polymorphically.
            for ( dim_t i = 0; i < config_.getNumLayers(); ++i )
            {
                if ( config_.isFullAttentionLayer( i ) )
                {
                    this->addComponent(
                        std::make_shared<AttentionBlockType>( blockName( i ), config_, std::nullopt ) );
                }
                else
                {
                    this->addComponent(
                        std::make_shared<DeltaNetBlockType>( blockName( i ), config_, std::nullopt ) );
                }
            }

            // Unit offset, like every stream norm in this family: Qwen scales by
            // (1 + weight) with weights stored zero-centered.
            auto rms_config = RmsNormConfig( shape_t{ config_.getModelDim() } )
                .withEpsilon( config_.getRMSNormEpsilon() )
                .withBias( false )
                .withUnitOffset( 1.0f );

            this->addComponent(
                std::make_shared<RmsNormType>( this->getName() + ".rmsn_final", rms_config, std::nullopt ) );

            // Language model head -- model_dim -> vocab_size, no bias, its OWN weight. The
            // tables are untied, so nothing replaces this allocation later.
            auto lm_head_config = LinearConfig( config_.getModelDim(), config_.getVocabSize() )
                .withBias( false );

            this->addComponent(
                std::make_shared<LmHeadLinearType>( this->getName() + ".lm_head", lm_head_config, std::nullopt ) );
        }

        // ====================================================================
        // Prefill chunk + shared workspaces
        // ====================================================================

        /**
         * @brief Whether the full-attention layers prefill through the fused FlashAttention kernel: every build whose
         *        attention operation has one at its head size, which the operation answers for its device and precision.
         *
         * No context threshold: on CUDA the kernel is 3.5x to 4.6x faster than the cuBLASLt pipeline at these layers'
         * geometry from a 512-token prompt up (GqaFlashAttention.md 5.7), and has none in FP32. Metal fuses on parity
         * (MetalBackend.md 4.5).
         */
        bool usesFlashPrefill() const
        {
            return AttentionBlockType::AttentionType::supportsFlashPrefill( config_.getHeadDim() );
        }

        /**
         * @brief Width of the shared prefill score buffer.
         *
         * Every layer here is unbounded, so unlike Gemma there is no window-bounded residue
         * to keep the buffer alive for: with flash on, nothing reads it, and the chunk-scaled
         * O(chunk x T_ctx) term disappears from the row cost entirely: zero, no buffer
         * (makeGqaWorkspace).
         */
        dim_t prefillScoreWidth( dim_t T_ctx ) const
        {
            return usesFlashPrefill() ? dim_t{ 0 } : T_ctx;
        }

        // Max slot widths, shared by the workspace allocation and its footprint so the two
        // cannot drift apart.
        struct WorkspaceWidths
        {
            dim_t model_dim;
            dim_t hidden_dim;
            dim_t q_width;
            dim_t kv_width;
            dim_t qkv_width;

            // One entry per slot makeQwenAttentionBlockWorkspace allocates, each a separate allocation.
            std::vector<dim_t> slotWidths() const
            {
                return { q_width, q_width, kv_width, kv_width, model_dim, qkv_width, 2 * q_width, q_width,
                         kv_width, q_width, q_width, model_dim, model_dim, model_dim, 2 * hidden_dim,
                         hidden_dim, model_dim, model_dim };
            }
        };

        WorkspaceWidths computeWorkspaceWidths() const
        {
            WorkspaceWidths widths;
            widths.model_dim = config_.getModelDim();
            widths.hidden_dim = config_.getHiddenDimension();
            widths.q_width = config_.getQProjectionWidth();
            widths.kv_width = config_.getKVProjectionWidth();
            widths.qkv_width = config_.getPackedQKVWidth();

            return widths;
        }

        bool hasDeltaNetLayers() const noexcept
        {
            return config_.getNumDeltaNetLayers() > 0;
        }

        std::size_t blockWorkspaceBytes( dim_t B, dim_t prefill_chunk, std::size_t granularity ) const
        {
            std::size_t bytes = 0;

            for ( dim_t width : computeWorkspaceWidths().slotWidths() )
            {
                bytes += occupiedDeviceBytes( storageBytes<TPrecision>( B * prefill_chunk * width ), granularity );
            }

            return bytes;
        }

        std::size_t deltaNetWorkspaceBytes( dim_t B, dim_t prefill_chunk, std::size_t granularity ) const
        {
            std::size_t bytes = 0;

            for ( dim_t width : qwenDeltaNetWorkspaceSlotWidths( config_ ) )
            {
                bytes += occupiedDeviceBytes( storageBytes<TPrecision>( B * prefill_chunk * width ), granularity );
            }

            return bytes;
        }

        std::size_t gqaWorkspaceBytes( dim_t B, dim_t T_ctx, dim_t prefill_chunk, std::size_t granularity ) const
        {
            return gqaWorkspaceDeviceBytes<TDeviceType, TPrecision>( granularity, B, config_.getNumHeads(), config_.getHeadDim(),
                T_ctx, prefill_chunk, prefill_chunk, prefillScoreWidth( T_ctx ) );
        }

        /**
         * @brief Positions the head evaluates per pass, bounded by what a pass can supply.
         *
         * The head reads the block stack's output, and a prefill pass produces at most
         * prefill_chunk rows of it, so a request above that names rows that never exist.
         * Clamping rather than throwing keeps the bound a property of the geometry: the
         * caller asks for the width it can afford, and the model answers with the width it
         * can serve. Both build() and getRequiredMemory() resolve through here so the head
         * buffer cannot be built at one width and predicted at another.
         */
        dim_t resolveLogLikelihoodWindow( dim_t prefill_chunk ) const
        {
            return std::min<dim_t>( config_.getLogLikelihoodWindow(), prefill_chunk );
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

        void allocateBlockWorkspace( dim_t B )
        {
            block_workspace_ = makeQwenAttentionBlockWorkspace<TDeviceType, TPrecision>(
                config_, this->getExecutionContext()->getDeviceId(), B, prefill_chunk_size_,
                this->getName() + ".block_ws." );
        }

        void allocateDeltaNetWorkspace( dim_t B )
        {
            deltanet_workspace_ = makeQwenDeltaNetBlockWorkspace<TDeviceType, TPrecision>(
                config_, this->getExecutionContext()->getDeviceId(), B, prefill_chunk_size_,
                this->getName() + ".dn_ws." );
        }

        void allocateAndWireGqaWorkspace( dim_t B, dim_t T_ctx )
        {
            // score_width MUST match the op's flash decision (set on each block above via
            // setUseFlashPrefill) or the cuBLASLt path would overflow a narrow buffer; both
            // derive from usesFlashPrefill().
            gqa_workspace_ = makeGqaWorkspace<TDeviceType, TPrecision>(
                this->getExecutionContext()->getDeviceId(), B, config_.getNumHeads(), config_.getHeadDim(),
                T_ctx, prefill_chunk_size_, prefill_chunk_size_, prefillScoreWidth( T_ctx ), this->getName() + ".gqa_ws." );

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
                    "QwenTransformer: input must be rank 2 [B, T], got rank {}",
                    input_shape.size() ) );
            }

            if ( input_shape[ 0 ] < 1 || input_shape[ 1 ] < 1 )
            {
                throw std::invalid_argument( std::format(
                    "QwenTransformer: B and T must be >= 1, got [{}, {}]",
                    input_shape[ 0 ], input_shape[ 1 ] ) );
            }
        }
    };
}
