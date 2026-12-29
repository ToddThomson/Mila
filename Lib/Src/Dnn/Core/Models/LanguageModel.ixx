/**
 * @file LanguageModel.ixx
 * @brief Abstract base for Mila autoregressive language models.
 *
 * Extends Model with blocking and streaming generation APIs common to all
 * language models. Derived classes implement the prefill + decode loop via
 * the protected onGenerating() hook.
 */

export module Dnn.LanguageModel;

import std;
import Dnn.Model;
import Dnn.ILanguageModel;
import Dnn.LanguageModelNetwork;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.RuntimeMode;
import Dnn.GenerateParams;
import Dnn.SamplingParams;
import Dnn.GenerateResult;
import Dnn.GenerationPause;
import Dnn.DecodedImage;
import Dnn.PreparedImage;
import Dnn.PlacedImage;
import Dnn.Samplers.TokenSampler;
import Dnn.Samplers.SpeculativeSampler;
import Dnn.Samplers.SamplingConfig;
import Compute.Device;
import Compute.DeviceType;
import Compute.DeviceId;
import Dnn.Component;
import Compute.Observation;
import Compute.CpuMemoryResource;
import Compute.DeviceTypeTraits;
import Compute.DispatchTime;
import Dnn.LanguageModelConfig;
import Serialization.SafeTensors;
import Serialization.WeightsReader;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class LanguageModel : public Model<TDeviceType, TPrecision>, public ILanguageModel
    {
    public:

        using Base = Model<TDeviceType, TPrecision>;

        LanguageModel( const LanguageModel& ) = delete;
        LanguageModel& operator=( const LanguageModel& ) = delete;
        LanguageModel( LanguageModel&& ) = default;
        LanguageModel& operator=( LanguageModel&& ) = default;

        virtual ~LanguageModel() = default;

        // ====================================================================
        // Public generation API
        // ====================================================================

        /**
         * @brief Generate tokens from a prompt, streaming each through on_token.
         *
         * Blocking, serial token generation: the model owns the decode loop (it owns
         * the KV cache and the device stream) and pushes every generated token (EOS
         * excluded) to on_token on the caller's thread until it stops. Returns why it
         * stopped and how much of the prompt was already in the caches -- what the caller
         * cannot reconstruct from the token stream. Timing/throughput are the harness's to
         * measure from the callback cadence; the model keeps no stopwatch. Callers that want
         * asynchrony own the threading (e.g. the Python ModelWorker runs this on its own thread).
         *
         * @param prompt_tokens  Input token ids.
         * @param on_token       Per-token callback invoked on the caller's thread.
         * @param params         Per-call generation parameters (loop bound + sampling).
         * @param stop           Stop token for cooperative cancellation.
         * @return               Why generation stopped, and the prompt tokens reused.
         */
        [[nodiscard]] GenerateResult generate(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params = {},
            std::stop_token stop = {} ) override
        {
            if ( !params.images.empty() && !readsImages() )
            {
                throw std::invalid_argument(
                    "LanguageModel::generate: the prompt has images and this model was not loaded to read them" );
            }

            // Each call is one reply: a presence penalty counts only the tokens this call produces. A model that
            // has never sampled under a penalty builds no sampler here; its first sample does.
            if ( token_sampler_ || params.sampling.presence_penalty != 0.0f || params.held_token >= 0 )
            {
                ensureSampler();
                token_sampler_->beginReply( params.sampling, params.held_token, params.held_token_draws );
            }

            try
            {
                return onGenerating( prompt_tokens, on_token, params, stop );
            }
            catch ( ... )
            {
                // Work that failed left the caches as far as it got, which no record of the prompt describes, so the
                // next call prefills in full rather than reuse a prefix it cannot trust.
                forgetCachedPrompt();

                throw;
            }
        }

        /// A family that can read images answers for how it was loaded.
        [[nodiscard]] bool readsImages() const noexcept override
        {
            return false;
        }

        [[nodiscard]] PreparedImage prepareImage( const DecodedImage& ) const override
        {
            throw std::logic_error( "LanguageModel::prepareImage: this model reads no images" );
        }

        // ====================================================================
        // Observation
        // ====================================================================

        /**
         * @brief Watch activations flowing through matching components on matching passes.
         *
         * The consumer's door onto observation. Every component already publishes on every
         * inference pass, but publication is gated per component and the network is behind a
         * protected accessor, so without this a caller cannot reach in -- which is how the
         * first consumer ended up with a purpose-built accessor bolted onto this class
         * instead of using the machinery that was already there.
         *
         * `pattern` is a component path with `*` matching any run of characters. What the
         * paths are is answerable: see componentPaths().
         *
         * @code
         * model->observe( "*.lm_head", ComputePassMask::inference(),
         *     []( std::string_view path, ComputePass pass, std::string_view stage,
         *         const ITensor& value )
         *     {
         *         // BORROWED and stream-ordered -- copy it here or synchronize yourself.
         *     } );
         * @endcode
         *
         * The tensor handed to the sink is borrowed for the duration of the call and ordered
         * on the publishing component's stream, not valid on the host. Publication never
         * synchronizes, because synchronizing is the clearest way for a probe to change what
         * it is observing.
         *
         * @return How many components matched. **Check it** -- zero means nothing will
         *         publish, and downstream that is indistinguishable from a clean run.
         */
        std::size_t observe( std::string_view pattern,
            Compute::ComputePassMask passes,
            Compute::ActivationObserver sink ) override
        {
            return this->getNetwork().observe( pattern, passes, std::move( sink ) );
        }

        /// Detach every observer and clear the sink. A probe that outlives its question costs.
        void stopObserving() override
        {
            this->getNetwork().stopObserving();
        }

        /// Every observable component path, for choosing a pattern or diagnosing a zero.
        std::vector<std::string> componentPaths() const override
        {
            return this->getNetwork().componentPaths();
        }

        /**
         * @brief Write this model's live weights as a safetensors weights file.
         *
         * The inverse of load: what this writes is what that reads. Weights go out as they
         * currently sit on the device, so a model loaded under FP4 or FP8 produces
         * PRE-QUANTIZED weights -- packed storage plus its scale companions. That is the
         * point of the operation: quantization is a load-time policy, so the quantized bytes
         * exist nowhere until a model has been built with one.
         *
         * The source weights file's metadata is written back verbatim, so the result loads by the
         * same path that loaded the original and is readable by any safetensors reader without
         * Mila.
         *
         * Family-agnostic by construction: the tensor vocabulary comes from the network's own
         * flat-save traversal, so a family is covered as soon as every composite that owns a
         * parameter drives both halves of it. A composite that only recurses and silently drops
         * its own tensors is the failure this cannot see -- the export tool's source
         * reconciliation is what catches that.
         *
         * @param path Destination weights file; parent directories are created.
         *
         * @throws std::runtime_error if the model carries no weights metadata (it was
         *         reconstructed from a checkpoint), or if the file cannot be written.
         */
        void save( const std::filesystem::path& path ) const override
        {
            if ( source_metadata_.architecture.empty() )
            {
                throw std::runtime_error(
                    "LanguageModel::save: this model carries no weights metadata, so "
                    "the file would declare no architecture and could not be loaded back. "
                    "Only a model built by load can be saved." );
            }

            Serialization::SafeTensorsWriter writer( path );

            writer.setMetadata(
                Serialization::kMilaConfigMetadataKey,
                Serialization::toMetadataJSON( source_metadata_ ) );

            writer.setMetadata(
                Serialization::kMilaQuantizationMetadataKey,
                weightQuantizationScheme() );

            const auto& network = this->getNetwork();

            // Empty prefix: the root's own name is dropped so tensors land under
            // "tf_layer_0.qkv_proj.weight", the vocabulary loadParameters() reads back.
            network.saveFlatTensors( writer, "", Serialization::TensorSavePass::Declare );

            writer.beginData();

            network.saveFlatTensors( writer, "", Serialization::TensorSavePass::Write );

            writer.close();
        }

        /**
         * @brief The scheme name save records for these weights, e.g. "per_group_fp4_64".
         */
        std::string weightQuantizationScheme() const override
        {
            return weightQuantizationName( weight_quantization_, fp4_group_size_ );
        }

        /**
         * @brief Seed the sampler's RNG for reproducible generation.
         *
         * Reproducibility is a property of the RNG stream, not of a single call: seed
         * once (before a run or a session), then the token stream is deterministic for
         * a given prompt and model. Deliberately not a per-call GenerateParams field,
         * so a caller cannot accidentally reset the stream on every call.
         */
        void seedSampler( std::uint64_t seed ) override
        {
            ensureSampler();
            token_sampler_->reseed( seed );
        }

        /// The network's state, the family's prefix-reuse records and the sampling stream (ILanguageModel::saveState).
        void saveState( ModelState& state ) override
        {
            state.held = false;

            this->getNetwork().saveState( state );
            onSaveState( state );

            state.sampling_stream.reset();

            if ( token_sampler_ )
                state.sampling_stream = token_sampler_->randomStream();

            this->getNetwork().synchronize();

            state.owner = static_cast<const ILanguageModel*>( this );
            state.held = true;
        }

        void restoreState( ModelState& state ) override
        {
            if ( state.owner != static_cast<const ILanguageModel*>( this ) )
                throw std::invalid_argument( "LanguageModel::restoreState: a state another model saved" );

            if ( !state.held )
                throw std::logic_error( "LanguageModel::restoreState: a state already restored, or never saved" );

            this->getNetwork().restoreState( state );
            onRestoreState( state );

            if ( state.sampling_stream )
            {
                ensureSampler();
                token_sampler_->setRandomStream( *state.sampling_stream );
            }

            this->getNetwork().synchronize();

            state.held = false;
        }

        /**
         * @brief Replay each generated token's forward pass from one recorded CUDA graph, or run it call by call.
         *
         * On after load for Llama, Gemma and Qwen. Output is identical either way; replay removes the
         * per-kernel launch gaps. Turn it off to step through a forward pass in a debugger. If a
         * recording cannot be made or does not reproduce the call-by-call result, the model turns
         * replay off itself and logs a warning.
         */
        void setDecodeReplay( bool enabled ) override
        {
            this->getNetwork().setDecodeReplay( enabled );
        }

        /// Whether generation replays recorded forward passes (see setDecodeReplay).
        [[nodiscard]] bool isDecodeReplayed() const noexcept override
        {
            return this->getNetwork().isDecodeReplayed();
        }

        /**
         * @brief Time each GPU dispatch by kernel, from now until it is turned off; turning it on starts afresh.
         *
         * For profiling a forward pass on Metal, which otherwise times only a whole command buffer: each dispatch is
         * encoded apart and timed by the GPU's own timestamps. Slower, with the same values; the rates while it is on
         * are not the model's. A no-op on CUDA, whose kernels Nsight Systems times one by one.
         */
        void setDispatchProfiling( bool enabled ) override
        {
            this->getNetwork().getExecutionContext()->setDispatchProfiling( enabled );
        }

        /// Each kernel's GPU time while dispatch profiling was on, longest first; empty on a device that times nothing.
        [[nodiscard]] std::vector<DispatchTime> dispatchProfile() const override
        {
            return this->getNetwork().getExecutionContext()->dispatchProfile();
        }

        [[nodiscard]] DeviceId getDeviceId() const noexcept override
        {
            return Base::getDeviceId();
        }

        [[nodiscard]] TensorDataType getPrecision() const noexcept override
        {
            return TPrecision;
        }

        [[nodiscard]] RuntimeMode getRuntimeMode() const noexcept override
        {
            return Base::getRuntimeMode();
        }

        [[nodiscard]] MemoryStats getMemoryStats() const override
        {
            return Base::getMemoryStats();
        }

    protected:

        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenTensor = Tensor<TensorDataType::INT32, MR>;

        /**
         * @param network              The transformer stack this model owns.
         * @param runtime_mode         Inference or Training, fixed for the model's lifetime.
         * @param source_metadata      The loaded weights file's metadata, written back verbatim by
         *                             save so the result loads by the same path.
         * @param weight_quantization  What the live weights actually are, which is a load-time
         *                             policy rather than a property of the source file.
         * @param fp4_group_size       The FP4 group those weights were built at.
         *
         * All default, because a model reconstructed from a checkpoint has no weights
         * metadata to carry; save refuses rather than writing a file that
         * declares nothing.
         */
        explicit LanguageModel(
            std::unique_ptr<LanguageModelNetwork<TDeviceType, TPrecision>> network,
            RuntimeMode runtime_mode,
            Serialization::WeightsMetadata source_metadata = {},
            WeightQuantization weight_quantization = WeightQuantization::None,
            int fp4_group_size = 128 )
            : Base( std::move( network ), runtime_mode )
            , source_metadata_( std::move( source_metadata ) )
            , weight_quantization_( weight_quantization )
            , fp4_group_size_( fp4_group_size )
        {}

        // ====================================================================
        // Token sampling (shared device sampler)
        // ====================================================================

        /**
         * @brief Optional final-logit softcap the sampler applies (0 disables).
         *
         * Gemma overrides this with its 30.0 cap; other models leave it at 0.
         */
        virtual float finalLogitSoftcap() const noexcept
        {
            return 0.0f;
        }

        /**
         * @brief Tokens the sampler never chooses: none unless a model names them.
         *
         * Gemma names its image, audio and video markers, which a deployment without that modality must not spend a
         * token on.
         */
        virtual std::vector<std::int32_t> suppressedTokens() const
        {
            return {};
        }

        /**
         * @brief Whether a prefill chunk may end inside an image: no, unless a model's images attend causally.
         *
         * Gemma's image tokens attend each other in both directions, so an image is read in one chunk. Qwen 4's attend the
         * tokens before them alone, as text does.
         */
        [[nodiscard]] virtual bool imagesMayBeCut() const noexcept
        {
            return false;
        }

        /**
         * @brief Sample the next token from a logits row on the device.
         *
         * Lazily constructs the model-owned TokenSampler on first use (the network is
         * built and the execution context valid by the time generation runs), then samples
         * from the final row of @p logits, writing the int32 token into @p token_out in
         * place (ready for the next decode step) and returning the host value.
         */
        std::int32_t sampleNext(
            const TensorType& logits,
            TokenTensor& token_out,
            const SamplingParams& params )
        {
            ensureSampler();

            return token_sampler_->sample( logits, token_out, params );
        }

        /**
         * @brief Enqueue a sampling step without waiting for the host readback.
         *
         * Decode-ahead half of the split sampleNext(): the token is written into
         * @p token_out on the device (ready for the next decode step) and its id
         * travels to the host asynchronously. awaitSampledToken() completes the pair.
         * At most one enqueue may be outstanding.
         */
        void enqueueSampleNext(
            const TensorType& logits,
            TokenTensor& token_out,
            const SamplingParams& params )
        {
            ensureSampler();

            token_sampler_->enqueueSample( logits, token_out, params );
        }

        /**
         * @brief Block until the last enqueueSampleNext()'s token id is host-visible.
         *
         * Waits only for that sampling step -- device work enqueued after it (the
         * ahead-decoded forward) keeps running, which is what hides the per-token
         * host gap.
         */
        std::int32_t awaitSampledToken()
        {
            return token_sampler_->awaitToken();
        }

        /**
         * @brief Build the model-owned speculative sampler for rounds of up to @p maximum_rows rows, once.
         *
         * Called before the first round of a drafted generation; its working stores scale with the rows.
         */
        void reserveSpeculativeSampler( dim_t maximum_rows )
        {
            if ( speculative_sampler_ && speculative_sampler_->maximumRows() >= maximum_rows )
                return;

            SamplingConfig config = SamplingConfig{}
                .withVocabularySize( this->vocabSize() )
                .withFinalLogitSoftcap( this->finalLogitSoftcap() )
                .withSuppressedTokens( this->suppressedTokens() )
                .withMaximumRows( maximum_rows );

            speculative_sampler_ = std::make_unique<SpeculativeSampler<TDeviceType, TPrecision>>(
                this->getNetwork().getExecutionContext(), config );
        }

        /**
         * @brief Enqueue a speculative round's choice from its verified logits rows (Gemma4Mtp.md 4.8).
         *
         * Each row draws one uniform from the model's sampling stream, in row order, as the ordinary sampler would
         * draw for those rows. The round's next token lands in slot 0 of @p tokens; awaitSpeculativeRound() returns
         * the kept tokens. reserveSpeculativeSampler() must have been called for at least @p rows.
         */
        void enqueueSpeculativeRound(
            const TensorType& logits,
            TokenTensor& tokens,
            dim_t rows,
            const SamplingParams& params )
        {
            ensureSampler();

            if ( !speculative_sampler_ || speculative_sampler_->maximumRows() < rows )
            {
                throw std::logic_error( std::format(
                    "LanguageModel::enqueueSpeculativeRound: a round of {} rows before reserveSpeculativeSampler( {} )",
                    rows, rows ) );
            }

            std::vector<float> uniforms( static_cast<std::size_t>( rows ) );

            for ( auto& uniform : uniforms )
                uniform = token_sampler_->drawUniform();

            speculative_sampler_->enqueueRound(
                logits, tokens, rows, token_sampler_->heldFor( params, rows ), uniforms, token_sampler_->producedTokens() );
        }

        /// Block until the last enqueueSpeculativeRound()'s choice is on the host: the kept drafts, then the next token.
        std::span<const std::int32_t> awaitSpeculativeRound()
        {
            const std::span<const std::int32_t> kept = speculative_sampler_->awaitRound();
            token_sampler_->countDraws( static_cast<dim_t>( kept.size() ) );

            return kept;
        }

        // ====================================================================
        // Pause points (GenerationPause)
        // ====================================================================

        /**
         * @brief Give the device to another conversation at a pause point, and put back what the reply keeps outside
         *        the conversation's state once pause() returns.
         *
         * Drains the stream first, so nothing runs while another conversation has the model. The sampler's reply is
         * kept and put back here -- built first if no reply has sampled yet, so another reply's hold cannot carry over
         * into this one; `put_back` writes the rest, such as the token not yet decoded or a draft's hidden row.
         */
        void giveWay( GenerationPause& pause, const std::function<void()>& put_back = {} )
        {
            auto& network = this->getNetwork();
            network.synchronize();

            ensureSampler();
            const auto reply = token_sampler_->keepReply();

            pause.pause();

            token_sampler_->resumeReply( reply );

            if ( put_back )
                put_back();

            network.synchronize();
        }

        /**
         * @brief A decode step's pause point, where the next token is sampled and not yet decoded: the token read
         *        back, the device given way, and the token put back where the next decode step reads it.
         *
         * @return The token, which the step takes in place of awaitSampledToken().
         */
        std::int32_t giveWayBeforeDecode( GenerationPause& pause, TokenTensor& next_token )
        {
            const std::int32_t token = awaitSampledToken();

            giveWay( pause, [&] { putToken( token, next_token ); } );

            return token;
        }

        /// Write a token the host holds into a device slot a pass reads, ordered on the stream; waits for it.
        void putToken( std::int32_t token, TokenTensor& slot )
        {
            Tensor<TensorDataType::INT32, CpuMemoryResource> host( Device::Cpu(), slot.shape() );
            host.data()[ 0 ] = token;

            copy( host, slot, this->getNetwork().getExecutionContext() );
            this->getNetwork().synchronize();
        }

        /**
         * @brief The prompt prefilled from `start`, as the network's prefillFrom does, with a pause point between
         *        prefill chunks when `pause` is given.
         *
         * The prompt is then prefilled one chunk at a time, at the chunks the network takes itself, so the caches and
         * the logits are the same with or without a pause. A pause taken here first forgets the model's prefix-reuse
         * records, as the caches hold part of a prompt no record describes; the generation writes them once the
         * prompt is prefilled, as it does without one.
         *
         * @param prompt The whole prompt [1, T].
         * @param start  The first position to prefill; [0, start) is in the caches.
         * @param chunk  The prefill chunk the network was built with.
         * @param pause  Where the generation gives way to another conversation; none prefills the prompt whole.
         * @param shared_prefix The prompt's first tokens other prompts begin with too (GenerateParams::shared_prefix):
         *               when they are not in the caches yet, the prefill stops at their end for the network to save it.
         * @param images The prompt's images. Neither `start` nor `shared_prefix` lies inside one, unless imagesMayBeCut().
         */
        TensorType& prefillPausing( const TokenTensor& prompt, dim_t start, dim_t chunk, GenerationPause* pause,
            dim_t shared_prefix = 0, std::span<const PlacedImage> images = {} )
        {
            auto& network = this->getNetwork();
            const dim_t length = prompt.shape()[ 1 ];

            if ( shared_prefix > start && shared_prefix < length && shared_prefix >= chunk )
            {
                ( void )prefillPausing( prompt.view( shape_t{ prompt.shape()[ 0 ], shared_prefix }, 0 ), start, chunk, pause, 0, images );
                network.savePosition( SavedPosition::SharedPrefix );
                start = shared_prefix;
            }

            if ( pause == nullptr || chunk <= 0 || length - start <= chunk )
                return network.prefillWithImages( prompt, start, images );

            dim_t from = start;

            while ( true )
            {
                const dim_t end = imagesMayBeCut() ? std::min( from + chunk, length ) : prefillChunkEnd( from, chunk, length, images );
                TensorType& logits = network.prefillWithImages( prompt.view( shape_t{ prompt.shape()[ 0 ], end }, 0 ), from, images );

                if ( end == length )
                    return logits;

                from = end;

                if ( pause->asked() )
                {
                    forgetCachedPrompt();
                    giveWay( *pause );
                }
            }
        }

        // ====================================================================
        // Network accessor
        // ====================================================================

        LanguageModelNetwork<TDeviceType, TPrecision>& getNetwork() noexcept
        {
            return static_cast<LanguageModelNetwork<TDeviceType, TPrecision>&>( *this->network_ );
        }

        const LanguageModelNetwork<TDeviceType, TPrecision>& getNetwork() const noexcept
        {
            return static_cast<const LanguageModelNetwork<TDeviceType, TPrecision>&>( *this->network_ );
        }

        // ====================================================================
        // Hook -- derived class implements the prefill + decode loop
        // ====================================================================

        /**
         * @brief Prefill + decode implementation hook.
         *
         * Derived classes own the full autoregressive generation loop.
         * on_token must be called for every generated token except EOS.
         * stop.stop_requested() must be checked on each decode step and
         * generation must abort early when signalled, returning the
         * GenerateStatus that reflects why the loop stopped, with the prompt
         * tokens the prefill skipped because the caches held them.
         *
         * @param prompt_tokens  Input token ids.
         * @param on_token       Per-token callback.
         * @param params         Per-call generation parameters (loop bound + sampling).
         * @param stop           Stop token for cooperative cancellation.
         * @return               Why generation stopped, and the prompt tokens reused.
         */
        virtual GenerateResult onGenerating(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop ) = 0;

        /// The first tokens of a prompt just prefilled that the network keeps a shared prefix for: the record a later
        /// prompt is compared against. Empty when it keeps none.
        [[nodiscard]] std::vector<std::int32_t> keptSharedPrefix( std::span<const std::int32_t> prompt ) const
        {
            const dim_t kept = this->getNetwork().savedPosition( SavedPosition::SharedPrefix );

            if ( kept <= 0 || kept > static_cast<dim_t>( prompt.size() ) )
                return {};

            const auto prefix = prompt.first( static_cast<std::size_t>( kept ) );

            return { prefix.begin(), prefix.end() };
        }

        /**
         * @brief Forget which tokens the caches hold, after a generation that threw.
         *
         * A model that reuses a cached prompt prefix overrides this to drop its record of it; one that reuses nothing
         * has nothing to forget.
         */
        virtual void forgetCachedPrompt() noexcept
        {
        }

        /// Keep the family's prefix-reuse records in a state saveState is filling: the tokens the caches hold, and
        /// the prompt whose end the network saved. A model that reuses nothing keeps nothing.
        virtual void onSaveState( ModelState& state )
        {
            state.cached_tokens.clear();
            state.saved_prompt.clear();
            state.shared_prefix.clear();
            state.cached_images.clear();
        }

        /// Take the records onSaveState kept back.
        virtual void onRestoreState( const ModelState& state )
        {
            ( void )state;
        }

        // ====================================================================
        // Pure virtual accessors
        // ====================================================================

        virtual std::int32_t eosToken() const noexcept = 0;

        virtual std::unordered_set<std::int32_t> stopTokens() const
        {
            return { eosToken() };
        }

        virtual dim_t maxSequenceLength() const noexcept = 0;
        virtual dim_t vocabSize() const noexcept = 0;

        /// The loaded weights file's metadata, carried so save can write it back verbatim.
        /// Empty for a model reconstructed from a checkpoint, which save refuses.
        Serialization::WeightsMetadata source_metadata_;

        /// What the live weights are, not what the source file was.
        WeightQuantization weight_quantization_{ WeightQuantization::None };

        /// The FP4 group the live weights were built at; meaningful only when they are FP4.
        int fp4_group_size_{ 128 };

    private:

        /// Lazily construct the model-owned sampler on first use (network built, context valid).
        void ensureSampler()
        {
            if ( !token_sampler_ )
            {
                SamplingConfig config = SamplingConfig{}
                    .withVocabularySize( this->vocabSize() )
                    .withFinalLogitSoftcap( this->finalLogitSoftcap() )
                    .withSuppressedTokens( this->suppressedTokens() );

                token_sampler_ = std::make_unique<TokenSampler<TDeviceType, TPrecision>>(
                    this->getNetwork().getExecutionContext(), config );
            }
        }

        std::unique_ptr<TokenSampler<TDeviceType, TPrecision>> token_sampler_;
        std::unique_ptr<SpeculativeSampler<TDeviceType, TPrecision>> speculative_sampler_;
    };
}
