/**
 * @file GemmaModel.ixx
 * @brief Gemma 4 inference model.
 *
 * Inference-only wrapper around a loaded GemmaTransformer network.
 */

export module Dnn.Models.GemmaModel;

import std;
import Core.FilePath;
import Dnn.Models.GemmaModelConfig;
import Dnn.LanguageModel;
import Dnn.LanguageModelConfig;
import Dnn.LanguageModelNetwork;
import Dnn.Models.QuantizationDispatch;
import Deployment.PrefillChunkRule;
import Deployment.PrefillScoreRowsRule;
import Deployment.DeviceReading;
import Deployment.DeviceReadings;
import Deployment.SpeculativeDecode;
import Deployment.Request;
import Deployment.Plan;
import Deployment.PlanMerit;
import Deployment.Plans;
import Deployment.Refusal;
import Deployment.RefusedError;
import Deployment.DeploymentPlanner;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;
import Dnn.Quantization.KvCache.QuantPolicy;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.RuntimeMode;
import Dnn.Components.GemmaTransformer;
import Dnn.Components.GemmaConfig;
import Dnn.Components.GemmaFeedForward;
import Dnn.Components.GemmaImageEmbedderConfig;
import Dnn.Components.GemmaVisionTowerConfig;
import Dnn.Models.GemmaImagePreparation;
import Dnn.Components.MixtureOfExperts;
import Dnn.GenerateParams;
import Dnn.GenerationPause;
import Dnn.DecodedImage;
import Dnn.ImageWeightsPlacement;
import Dnn.PreparedImage;
import Dnn.PlacedImage;
import Dnn.GenerateStatus;
import Dnn.GenerateResult;
import Dnn.PromptPrefixReuse;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.DeviceTypeTraits.Cpu;
import Compute.CpuMemoryResource;
#ifdef MILA_HAS_CUDA
import Compute.DeviceTypeTraits.Cuda;
import Compute.PinnableHostMemoryInfo;
#endif
import Compute.ExecutionContextFactory;
import Compute.IExecutionContext;
import Dnn.SamplingParams;
import Dnn.TensorOps;
import Serialization.WeightsReader;
import Serialization.SafeTensors;
import Serialization.Mode;
import Logging.Logger;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief Gemma 4 compatible inference model.
     *
     * Owns a loaded, built GemmaTransformer and drives the prefill + KV-cache
     * decode two-phase generation loop. Construction is only possible via
     * load(); the network is always built, weights-loaded, and in
     * inference mode when generation runs.
     *
     * Thread safety: not thread-safe; external synchronization required if shared.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class GemmaModel : public LanguageModel<TDeviceType, TPrecision>
    {
    public:
        /**
         * @brief KV policy for Gemma's LOCAL (sliding) layers.
         *
         * Bounded sliding-window ring (SlidingWindowKvCache.md Phase 3): their cache is sized
         * to the window working set instead of the full context. Strictly a memory
         * optimization -- tokens are identical to the full cache. It stays BF16 under an FP8
         * request: the GLOBAL (full-attention) layers' cache is the one the request decides.
         * Flip this alias to NoKvCompression to A/B the footprint against the full-context
         * sliding cache.
         *
         * Class scope rather than per-function so the load and footprint paths cannot be
         * pointed at different policies -- that would make a model report a figure for a
         * cache it does not build.
         */
        using GemmaSlidingKvPolicy = Quant::KvCache::SlidingWindowKvCache;

        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using ModelBase = LanguageModel<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;

        GemmaModel( const GemmaModel& ) = delete;
        GemmaModel& operator=( const GemmaModel& ) = delete;
        GemmaModel( GemmaModel&& ) = default;
        GemmaModel& operator=( GemmaModel&& ) = default;

        ~GemmaModel() = default;

        /**
         * @brief Whether a model of this family reads images on this device, at this precision, with such image weights.
         *
         * @param image_architecture What the image weights say they are: the 12B's embedder or the 26B-A4B's tower.
         */
        [[nodiscard]] static constexpr bool readsImageWeights( std::string_view image_architecture ) noexcept
        {
            using Network = GemmaTransformer<TDeviceType, TPrecision>;

            return ( Network::kImageEmbedderRuns && image_architecture == GemmaImageEmbedderConfig::kArchitecture )
                || ( Network::kVisionTowerRuns && image_architecture == GemmaVisionTowerConfig::kArchitecture );
        }

        [[nodiscard]] bool readsImages() const noexcept override
        {
            return plan_.imageWeights().has_value();
        }

        [[nodiscard]] PreparedImage prepareImage( const DecodedImage& image ) const override
        {
            if ( !readsImages() )
                throw std::logic_error( "GemmaModel::prepareImage: the model was loaded for text alone" );

            return Gemma::prepareImage( image );
        }

        /**
         * @brief Decide how this package would run on the devices the request allows, allocating nothing.
         *
         * Reads the weights header and, for each allowed device, constructs the graph there, takes one reading and
         * plans against it (Specifications/Deployment/Deployment.md). Nothing fitting is an answer, not an error: the refusal
         * names why for each device, and the devices not allowed.
         *
         * @throws std::invalid_argument on a device type mismatch, or a context length past the trained maximum.
         * @throws std::runtime_error    on an unreadable package or an unsupported quantization.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const Deployment::Request& requested )
        {
            DeviceReadings readings;

            return planDeployment( path, requested, readings );
        }

        /**
         * @brief Plan against the readings given: free memory as it is now for a device they do not hold.
         *
         * @param path      The weights.
         * @param requested The deployment asked for.
         * @param readings  The devices' readings, shared by plans that are compared with each other.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const Deployment::Request& requested,
            DeviceReadings& readings )
        {
            const Deployment::Request request =
                requested.resolveWeightQuantization( WeightsReader( path ).getWeightQuantization() );

            return planOnAllowedDevices( request, TDeviceType, [&]( DeviceId device )
                {
                    return dispatchChassis<std::expected<Deployment::Plan, DeviceShortfall>>(
                        path, request.getWeightQuantization(), request.getKvCacheCompression(), "GemmaModel::planDeployment",
                        [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>()
                        {
                            return planImpl<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>( path, request, device, readings );
                        } );
                } );
        }

        /**
         * @brief Load exactly this plan: its device, context length and prefill chunk, decided nowhere else.
         *
         * @throws std::invalid_argument when the package is not the one the plan was priced for.
         * @throws std::runtime_error    on load failure, including an allocation that free memory no longer
         *                               covers -- a load never re-plans.
         */
        static std::unique_ptr<GemmaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            requireDevice( "GemmaModel::load", plan.device() );

            // Gemma's Linear children (qkv/o/gate_up/down) pick up the weight-quant policy;
            // quantized bodies additionally store the tied embedding/lm_head table as INT6
            // per 32 (D4 Design B -- see GemmaTransformer::TableQuantizationPolicy).
            return dispatchChassis<std::unique_ptr<GemmaModel<TDeviceType, TPrecision>>>(
                path, plan.weightQuantization(), plan.kvCacheCompression(), "GemmaModel::load",
                [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>()
                {
                    return loadImpl<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>( path, plan );
                } );
        }

        /**
         * @brief Plan the request and load its best plan.
         *
         * @throws Deployment::RefusedError when nothing fits, carrying the refusal.
         */
        static std::unique_ptr<GemmaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Request& request )
        {
            const auto planned = planDeployment( path, request );

            if ( !planned )
            {
                throw Deployment::RefusedError( "GemmaModel::load", planned.error() );
            }

            return load( path, planned->best() );
        }

        /**
         * @brief Load Gemma 4 at a fixed context length: the request every value of which is fixed.
         *
         * The model_config carries the deployment decisions (context length, weight quantization, KV-cache
         * compression); every architectural parameter is read from the checkpoint metadata. A context length
         * that does not fit is refused rather than attempted (Deployment.md 12.2).
         *
         * @throws std::invalid_argument  on device type mismatch or zero context length.
         * @throws Deployment::RefusedError when the context length does not fit the device.
         * @throws std::runtime_error     on load failure or unsupported quantization.
         */
        static std::unique_ptr<GemmaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const GemmaModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            requireDevice( "GemmaModel::load", device_id );

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument(
                    "GemmaModel::load: context_length must be greater than zero" );
            }

            return load( path, Deployment::Request::fromModelConfig( model_config ).withAllowedDevices( device_id ) );
        }

        /// The plan this model was loaded with: what it runs, not a second derivation of it.
        const Deployment::Plan& getDeploymentPlan() const noexcept
        {
            return plan_;
        }

        /**
         * @brief What loading this checkpoint at this context length would cost in VRAM.
         *
         * Reads the artifact header for geometry and constructs the graph, then reports what
         * build() would allocate -- without building it, without reading a weight, and
         * therefore without needing the device to have room. Answers before a multi-gigabyte
         * download and for hardware the caller does not own.
         *
         * Returns measurements only. Whether a given headroom is too tight is a deployment
         * policy and belongs to the adaptor, not here; on Windows in particular WDDM
         * oversubscribes rather than failing, so "fits" is not a property the runtime can
         * decide. See Specifications/Dnn/Core/Components/MemoryFootprint.md.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or unsupported quantization.
         */
        static MemoryStats getRequiredMemory(
            const std::filesystem::path& path,
            const GemmaModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            return getDeploymentFootprint( path, model_config, device_id ).memory;
        }

        /**
         * @brief The same prediction, plus how this deployment would chunk its prefill.
         *
         * One graph construction and one reading of free memory answer both: the chunk is chosen
         * against the reading, and the memory is priced at that chunk -- the one a load given the
         * same reading builds with.
         *
         * The second half is what a caller choosing a context length needs and memory alone
         * cannot tell it: the largest context that fits can be one where the chunk has walked
         * down to its floor, because a longer context leaves less of the free memory for the
         * chunk. See Specifications/Dnn/Core/Components/MemoryFootprint.md section 11.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or unsupported quantization.
         */
        static DeploymentFootprint getDeploymentFootprint(
            const std::filesystem::path& path,
            const GemmaModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format(
                    "GemmaModel::getDeploymentFootprint: device type mismatch: expected {}, got {}",
                    deviceTypeToString( TDeviceType ),
                    deviceTypeToString( device_id.type ) ) );
            }

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument(
                    "GemmaModel::getDeploymentFootprint: context_length must be greater than zero" );
            }

            // The load's dispatcher: the footprint and the load must reach the identical instantiation, or a
            // model reports a figure it does not allocate.
            return dispatchChassis<DeploymentFootprint>(
                path, model_config.getWeightQuantization(), model_config.getKvCacheCompression(),
                "GemmaModel::getDeploymentFootprint",
                [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>()
                {
                    return deploymentFootprintImpl<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>(
                        path, model_config, device_id );
                } );
        }

        // ====================================================================
        // Accessors
        // ====================================================================

        /// Architecture/network configuration (read from the checkpoint metadata).
        const GemmaConfig& getNetworkConfig() const noexcept
        {
            return config_;
        }

        /// Deployment configuration (context length, weight-quant, kv-compression) this model was loaded with.
        const GemmaModelConfig& getModelConfig() const noexcept
        {
            return model_config_;
        }

        /// Deployment context length: the KV-cache depth the network was built with.
        dim_t contextLength() const noexcept
        {
            return static_cast<std::int64_t>( model_config_.getContextLength() );
        }

        /// AnyPosition: every layer caches each position, so a prompt resumes after any prefix it shares.
        PromptPrefixReuse promptPrefixReuse() const noexcept
        {
            return PromptPrefixReuse::AnyPosition;
        }

        /**
         * @brief The network geometry a load of this file builds.
         *
         * Public so a caller that constructs blocks itself -- the layer-streamed parity harness -- uses
         * the geometry a real load would, rather than a second reading of the metadata.
         */
        static GemmaConfig configFromMetadata( const WeightsMetadata& metadata )
        {
            GemmaConfig config(
                static_cast<dim_t>(metadata.embedding_dim),
                static_cast<dim_t>(metadata.num_layers) );

            config.withVocabularyLength( static_cast<dim_t>(metadata.vocab_size) )
                .withMaxSequenceLength( static_cast<dim_t>(metadata.max_seq_length) )
                .withNumHeads( static_cast<dim_t>(metadata.num_heads) )
                .withNumKVHeads( static_cast<dim_t>(metadata.num_kv_heads) )
                .withHeadDim( static_cast<dim_t>(metadata.head_dim) )
                .withGlobalHeadDim( static_cast<dim_t>(metadata.global_head_dim) )
                .withNumGlobalKVHeads( static_cast<dim_t>(metadata.num_global_kv_heads) )
                .withKeyEqualsValue( metadata.key_equals_value )
                .withHiddenDimension( static_cast<dim_t>(metadata.hidden_dim) )
                .withRMSNormEpsilon( metadata.norm_epsilon )
                .withWindow( static_cast<dim_t>(metadata.window) )
                .withSlidingWindowPattern( static_cast<dim_t>(metadata.sliding_window_pattern) )
                .withGlobalRotaryDim( static_cast<dim_t>(metadata.global_rotary_dim) )
                .withRoPETheta( metadata.rope_theta_local )
                .withGlobalRoPETheta( metadata.rope_theta_global )
                .withFinalLogitSoftcapping( metadata.final_logit_softcapping )
                .withTieWordEmbeddings( metadata.tie_word_embeddings )
                .withMixtureOfExperts( static_cast<dim_t>(metadata.num_experts),
                    static_cast<dim_t>(metadata.top_k_experts), static_cast<dim_t>(metadata.expert_hidden_dim) );

            return config;
        }

        // ====================================================================
        // Diagnostics
        // ====================================================================

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "GemmaModel\n";
            oss << "Device: " << this->getDeviceId().toString() << "\n";
            oss << config_.toString();
            oss << model_config_.toString();

            return oss.str();
        }

    protected:

        void forgetCachedPrompt() noexcept override
        {
            kv_token_history_.clear();
            cached_images_.clear();
            saved_prompt_length_ = 0;
        }

        /// The tokens the caches hold, and the prompt whose end the network saved, which moved into the state with it.
        void onSaveState( ModelState& state ) override
        {
            state.cached_tokens = kv_token_history_;
            state.cached_images = cached_images_;

            const auto saved = static_cast<std::size_t>( std::min<std::int64_t>(
                state.saved_positions[ indexOf( SavedPosition::PromptEnd ) ] >= 0 ? saved_prompt_length_ : 0, static_cast<std::int64_t>( kv_token_history_.size() ) ) );

            state.saved_prompt.assign( kv_token_history_.begin(), kv_token_history_.begin() + static_cast<std::ptrdiff_t>( saved ) );
            saved_prompt_length_ = 0;
        }

        void onRestoreState( const ModelState& state ) override
        {
            kv_token_history_ = state.cached_tokens;
            cached_images_ = state.cached_images;
            saved_prompt_length_ = static_cast<std::int64_t>( state.saved_prompt.size() );
        }

        GenerateResult onGenerating(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop ) override
        {
            // The prompt must fit the deployment context (the KV-cache depth the network
            // was built with). Context management is the caller's concern; reject rather
            // than silently truncate.
            if ( prompt_tokens.size() > static_cast<std::size_t>( contextLength() ) )
            {
                throw std::invalid_argument( std::format(
                    "GemmaModel::onGenerating: prompt length {} exceeds deployment context length {}",
                    prompt_tokens.size(), contextLength() ) );
            }

            // Stop set: the model defaults (EOS is a model/tokenizer property), unless the
            // caller overrides them for this call (advanced structured generation).
            std::unordered_set<std::int32_t> stop_ids;
            if ( params.stop_tokens.empty() )
                stop_ids = stopTokens();
            else
                for ( auto id : params.stop_tokens )
                    stop_ids.insert( static_cast<std::int32_t>( id ) );

            const std::vector<PlacedImage> images = placeImages( prompt_tokens, kImageToken, params.images );

            const std::int64_t seq_len = static_cast<std::int64_t>( prompt_tokens.size() );
            auto prefill_input = makeTokenTensor( prompt_tokens );

            // Transparent KV prefix reuse (PromptCaching.md): cache positions [0, n)
            // are a deterministic function of the first n tokens, so exact token
            // equality against what the caches already hold is the sole validity
            // test. The reused prompt rounds differently from a whole one, so a
            // caller that needs the reply independent of earlier calls turns reuse
            // off. Cap at seq_len - 1 so at least
            // the final position prefills and the sampled logits are fresh. A refused
            // rewind (bounded-ring staleness, cold cache) falls back to the full
            // prefill, which positionally overwrites regardless of cache state.
            std::int64_t common = 0;
            const std::int64_t comparable = std::min(
                seq_len, static_cast<std::int64_t>( kv_token_history_.size() ) );

            while ( common < comparable && kv_token_history_[ static_cast<std::size_t>( common ) ] == prompt_tokens[ static_cast<std::size_t>( common ) ] )
                ++common;

            // Up to an image the caches do not hold, and never from inside one: its tokens attend each other in both
            // directions, so they are read together (Gemma4Modality.md 5.4).
            const std::int64_t reuse = outsideImages(
                std::min( sharedWithImages( common, images, cached_images_ ), seq_len - 1 ), images );

            // A long reply wraps the sliding layers' rings past the window a rewind into it needs, and the rewind is
            // refused; the end of the previous prompt, which the network saved, is then the furthest point reused.
            // A rewind a little before that point the network takes from its saved rings itself. Another conversation's
            // prompt parts earlier, and returns to the end of the shared prefix kept (GenerateParams::shared_prefix).
            std::int64_t reused = 0;

            if ( params.reuse_kv_prefix && reuse > 0 )
            {
                if ( this->getNetwork().rewindKvCache( reuse ) )
                    reused = reuse;
                else if ( saved_prompt_length_ > 0 && saved_prompt_length_ < reuse
                    && this->getNetwork().rewindKvCache( saved_prompt_length_ ) )
                    reused = saved_prompt_length_;
                else if ( const dim_t shared = this->getNetwork().savedPosition( SavedPosition::SharedPrefix );
                    shared > 0 && shared <= reuse && this->getNetwork().rewindKvCache( shared ) )
                    reused = shared;
            }

            auto& logits = this->prefillPausing( prefill_input, reused, plan_.prefillChunkRows(), params.pause,
                params.reuse_kv_prefix ? outsideImages( params.shared_prefix, images ) : 0, images );

            if ( reused > 0 )
                Logging::Logger::info( std::format(
                    "GemmaModel: KV prefix reuse -- skipped {} of {} prompt tokens", reused, seq_len ) );

            // The caches now hold exactly the prompt; decode appends below in lockstep.
            kv_token_history_.assign( prompt_tokens.begin(), prompt_tokens.end() );
            cached_images_ = images;

            // The first token, chosen before the save below is enqueued: the host waits for this step alone, so the
            // reply begins without waiting for the copy. A drafted reply reads it from slot 0 of its round.
            auto first_token = plan_.speculativeDecode()
                ? draft_tokens_device_.view( shape_t{ 1, 1 }, 0 )
                : decode_token_device_.view( shape_t{ 1, 1 }, 0 );

            this->enqueueSampleNext( logits, first_token, params.sampling );

            // The prompt's end, kept so the next prompt can return to it after this reply (stream-ordered after the
            // prefill and before the first decode step); kept only where reuse is asked for, as a measurement that
            // turns reuse off wants each call independent of the last.
            saved_prompt_length_ = 0;

            if ( params.reuse_kv_prefix )
                saved_prompt_length_ = this->getNetwork().savePosition();

            if ( plan_.speculativeDecode() )
                return { generateWithDraft( seq_len, stop_ids, on_token, params, stop ), reused };

            // Decode-ahead pipeline: the sampler runs on the network stream (ordered
            // after the forward that produced the logits -- no synchronize needed) and
            // writes the sampled token into decode_token_device_ in place, so the NEXT
            // forward is enqueued before the host has read the token id back. The host
            // readback (awaitSampledToken) then overlaps the GPU forward, hiding the
            // per-token host gap (stream-sync wake-up, stop-check, on_token, and the
            // ~340 kernel-launch enqueues) that showed as saw-tooth decode utilization.
            //
            // Consequence: a sampled stop token has already been decoded into the KV
            // cache by the time the host sees it. The history append below keeps the
            // reuse bookkeeping exact -- and the cached stop-token K/V is itself
            // reusable, since the next turn's chat template starts with it.
            dim_t position = seq_len;
            int emitted = 0;

            // nullopt max_new_tokens => run to EOS / the context bound (the guard below).
            const int max_new = params.max_new_tokens.value_or( static_cast<int>( contextLength() ) );

            // The token a pause point read back, which the step takes in place of the await.
            std::optional<std::int32_t> sampled;

            while ( true )
            {
                if ( params.pause && params.pause->asked() )
                    sampled = this->giveWayBeforeDecode( *params.pause, decode_token_device_ );

                if ( stop.stop_requested() )
                {
                    // Drain the in-flight sampling step so nothing runs past return.
                    this->getNetwork().synchronize();
                    return { GenerateStatus::ClientCancelled, reused };
                }

                // Decode ahead only when another step could consume its logits: within
                // the per-call token budget, and with KV-cache room -- decode cannot
                // write at a position past the deployment context length.
                const bool more_steps_allowed = emitted + 1 < max_new;
                const bool cache_has_room = position < contextLength();

                TensorType* decode_logits = nullptr;

                if ( more_steps_allowed && cache_has_room )
                    decode_logits = &this->getNetwork().decode( decode_token_device_, position );

                const std::int32_t token = sampled ? *std::exchange( sampled, std::nullopt ) : this->awaitSampledToken();

                if ( decode_logits )
                {
                    // The ahead-decode entered this token into the KV cache at
                    // `position`, whatever it turns out to be; the reuse history
                    // must record it in lockstep.
                    kv_token_history_.push_back( token );
                    ++position;
                }

                if ( stop_ids.contains( token ) )
                {
                    // The ahead-decode of the stop token may still be in flight.
                    this->getNetwork().synchronize();
                    return { GenerateStatus::Success, reused };
                }

                on_token( token );
                ++emitted;

                if ( !decode_logits )
                {
                    // No ahead-decode was enqueued, so the stream drained at the await
                    // above. Token budget takes precedence over the context bound,
                    // matching the pre-pipeline loop's check order.
                    return { more_steps_allowed
                        ? GenerateStatus::ContextOverflow
                        : GenerateStatus::MaxNewTokensReached, reused };
                }

                this->enqueueSampleNext( *decode_logits, decode_token_device_, params.sampling );
            }
        }

        void onTraining() override
        {
            throw std::runtime_error(
                "GemmaModel::onTraining: Gemma is inference-only" );
        }

        /**
         * @brief Generation with the draft model (Gemma4Mtp.md 4.2 b, 4.4): each round the draft model proposes
         *        tokens after the one at `position`, one decodeTokens() checks them, and the round keeps the drafts
         *        the model agrees with and the model's own token after them.
         *
         * The draft is greedy, and the model chooses its token at every checked row with the caller's sampling, as it
         * would without a draft; a draft is kept while it is the token the model chose. With a greedy draft this is
         * the rule of Leviathan et al. (arXiv 2211.17192) -- a draft d is kept with probability p(d), and on a
         * rejection the model's own choice is a draw from p without d -- so every token is drawn from the model's
         * distribution and sampled output is distributed as it is without the draft model. Greedy output equals
         * greedy output without it except where the top two logits are within the multi-token decode's rounding
         * (4.7, "Equal to decode").
         *
         * Every token is chosen on the device into the slot the next pass reads, so the host waits once a round. The
         * caches and the reuse history hold exactly the positions kept: the token at a round's position and the
         * drafts accepted after it. The first token is already enqueued into slot 0 (enqueueSampleNext).
         */
        GenerateStatus generateWithDraft(
            dim_t prompt_length,
            const std::unordered_set<std::int32_t>& stop_ids,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop )
        {
            auto& network = this->getNetwork();
            IExecutionContext* context = network.getExecutionContext();
            const dim_t draft = plan_.speculativeDecode()->draft_tokens;
            const SamplingParams& sampling = params.sampling;
            const int max_new = params.max_new_tokens.value_or( static_cast<int>( contextLength() ) );

            this->reserveSpeculativeSampler( draft + 1 );

            auto head = draft_tokens_device_.view( shape_t{ 1, 1 }, 0 );

            // The token at `position`: chosen, not yet in the caches.
            std::int32_t pending = this->awaitSampledToken();
            dim_t position = prompt_length;
            dim_t hidden_row = 0;
            int emitted = 0;

            // Emits one token; false when generation ends at it.
            GenerateStatus ended = GenerateStatus::Success;

            const auto emit = [&]( std::int32_t token ) -> bool
            {
                if ( stop_ids.contains( token ) )
                {
                    ended = GenerateStatus::Success;
                    return false;
                }

                on_token( token );

                if ( ++emitted >= max_new )
                {
                    ended = GenerateStatus::MaxNewTokensReached;
                    return false;
                }

                return true;
            };

            if ( !emit( pending ) )
                return ended;

            while ( true )
            {
                // A round's pause point: the token at `position` is in slot 0 and the row the draft continues from in
                // the network, both of which another conversation's passes write; kept, and put back after.
                if ( params.pause && params.pause->asked() )
                {
                    const auto row = network.keepDraftRow( hidden_row );

                    this->giveWay( *params.pause, [&]
                        {
                            this->putToken( pending, head );
                            network.restoreDraftRow( hidden_row, *row );
                        } );
                }

                if ( stop.stop_requested() )
                {
                    context->synchronize();

                    return GenerateStatus::ClientCancelled;
                }

                // A round writes the caches from `position` through the last draft, all within the context.
                if ( position >= contextLength() )
                {
                    context->synchronize();

                    return GenerateStatus::ContextOverflow;
                }

                const dim_t round_draft = std::min<dim_t>( draft, contextLength() - 1 - position );
                const dim_t rows = round_draft + 1;

                auto checked = draft_tokens_device_.view( shape_t{ 1, rows }, 0 );

                if ( round_draft > 0 )
                    network.draftTokens( checked, position, hidden_row );

                const TensorType& logits = network.decodeTokens( checked, position );

                // The speculative sampler draws every row and walks acceptance on the device, writing the next
                // token into slot 0 for the next round; the host waits once, for the kept tokens.
                this->enqueueSpeculativeRound( logits, checked, rows, sampling );

                const std::span<const std::int32_t> kept = this->awaitSpeculativeRound();
                const dim_t accepted = static_cast<dim_t>( kept.size() ) - 1;

                // Keep the token at `position` and the accepted drafts; the rejected drafts' rows are written over.
                kv_token_history_.push_back( pending );
                kv_token_history_.insert( kv_token_history_.end(), kept.begin(), kept.begin() + accepted );
                position += accepted + 1;
                hidden_row = accepted;

                if ( accepted < round_draft && !network.rewindKvCache( position ) )
                {
                    throw std::logic_error( std::format(
                        "GemmaModel::generate: the caches refused a rewind of {} drafted tokens", round_draft - accepted ) );
                }

                // The model's token after the last one kept starts the next round.
                pending = kept[ accepted ];

                bool more = true;

                for ( dim_t i = 0; more && i < accepted; ++i )
                    more = emit( kept[ i ] );

                if ( !more || !emit( pending ) )
                    return ended;
            }
        }

        dim_t maxSequenceLength() const noexcept override
        {
            return config_.getMaxSequenceLength();
        }

        dim_t vocabSize() const noexcept override
        {
            return config_.getVocabSize();
        }

    private:

        // FP4 group per chassis. The routed model's expert width (704) and dense-branch width (2112) are
        // not multiples of 128, which CudaLinearOp refuses; every Gemma 4 width is a multiple of 64.
        static constexpr int kDenseFp4GroupSize = 128;
        static constexpr int kRoutedFp4GroupSize = 64;

        static constexpr int fp4GroupSize( GemmaFeedForward feed_forward ) noexcept
        {
            return feed_forward == GemmaFeedForward::Routed ? kRoutedFp4GroupSize : kDenseFp4GroupSize;
        }

        explicit GemmaModel(
            std::unique_ptr<LanguageModelNetwork<TDeviceType, TPrecision>> network,
            const GemmaConfig& config,
            const Deployment::Plan& plan,
            const WeightsMetadata& source_metadata,
            int fp4_group_size,
            RuntimeMode runtime_mode )
            : ModelBase( std::move( network ), runtime_mode,
                source_metadata, plan.weightQuantization(), fp4_group_size )
            , config_( config )
            , model_config_( plan.modelConfig<GemmaModelConfig>() )
            , plan_( plan )
            , decode_token_device_( this->getDeviceId(), shape_t{ 1, 1 } )
            , draft_tokens_device_( this->getDeviceId(), shape_t{ 1, draftRows( plan ) } )
        {
            // Every load path builds the model here; a network built directly stays off (DecodeGraph.md 4.6).
            this->setDecodeReplay( true );
        }

        /// Rows a round checks: the draft and the token before it, or one when no draft model is selected.
        static dim_t draftRows( const Deployment::Plan& plan ) noexcept
        {
            return plan.speculativeDecode() ? plan.speculativeDecode()->draft_tokens + 1 : 1;
        }

        static bool isRoutedCheckpoint( const std::filesystem::path& path )
        {
            WeightsReader reader( path );

            return reader.getWeightsMetadata().num_experts > 0;
        }

        static DeviceId requireDevice( std::string_view caller, DeviceId device_id )
        {
            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format(
                    "{}: device type mismatch: expected {}, got {}", caller,
                    deviceTypeToString( TDeviceType ), deviceTypeToString( device_id.type ) ) );
            }

            return device_id;
        }

        /**
         * @brief Refuse weights whose tied token table is stored in a format this build does not read.
         *
         * The scheme a package declares names its body's format only, and the table's format followed from it
         * differently before 0.21.0-dev+31: the same "q4_0" weights carried the table as FP8 per row then and as
         * INT6 per 32 now. So the table is checked by its own stored dtype, before anything is allocated.
         */
        template<typename TTableQuantization>
        static void requireStoredTableMatches( std::string_view caller, const std::filesystem::path& path,
            const WeightsReader& reader )
        {
            const std::string table_name = "temb.wte";

            if constexpr ( TTableQuantization::kIsQuantized )
            {
                if ( !reader.hasTensor( table_name ) )
                {
                    return;
                }

                const TensorDataType stored = reader.getTensorDataType( table_name );

                if ( stored != TTableQuantization::kStorageDtype && stored != TPrecision )
                {
                    throw std::runtime_error( std::format(
                        "{}: weights '{}' store the token table as {}, a format this version of Mila no longer "
                        "reads; it stores the table as six-bit codes. Install the model again, or export these "
                        "weights again from their full-precision source",
                        caller, Core::utf8FromPath( path ), tensorDataTypeToString( stored ) ) );
                }
            }
        }

        /**
         * @brief The one runtime-to-compile-time bridge for planning, loading and the footprint.
         *
         * The feed-forward sublayer and its FP4 group are both the checkpoint's, so its geometry is read before
         * the dispatch. Every entry point reaches the identical instantiation through here, or a plan would price
         * a network the load does not build. A routed network is refused here, before it is instantiated, for a
         * policy its expert bank does not implement.
         */
        template<typename TResult, typename TAction>
        static TResult dispatchChassis(
            const std::filesystem::path& path, WeightQuantization weight_quantization,
            KvCacheCompression kv_cache_compression, std::string_view caller, TAction&& action )
        {
            const bool routed = isRoutedCheckpoint( path );

            // The request's KV setting reaches the global layers only; the sliding ring is BF16 whatever it asks,
            // because an FP8 ring failed the 26B-A4B's long-context gate (Quantization.md, KV decision 6).
            return dispatchKvCacheCompression<TDeviceType, TPrecision, TResult>( kv_cache_compression, caller,
                [&]<KvCachePolicy TGlobalKvCachePolicy>() -> TResult
                {
                    if ( routed )
                    {
                        // Unconstrained: MSVC loses the concept's name in a constrained lambda nested in another.
                        return dispatchWeightQuantization<TDeviceType, TPrecision, TResult, fp4GroupSize( GemmaFeedForward::Routed )>(
                            weight_quantization, caller,
                            [&]<typename TWeightQuantization>() -> TResult
                            {
                                if constexpr ( expertBankImplements<TWeightQuantization> )
                                {
                                    return action.template operator()<
                                        TWeightQuantization, TGlobalKvCachePolicy, GemmaFeedForward::Routed>();
                                }
                                else
                                {
                                    throw std::runtime_error( std::format(
                                        "{}: a mixture-of-experts Gemma cannot run {} weights; its expert bank "
                                        "implements unquantized, per-group FP4 and Q4_0 weights only", caller,
                                        weightQuantizationName( weight_quantization, kRoutedFp4GroupSize ) ) );
                                }
                            } );
                    }

                    return dispatchWeightQuantization<TDeviceType, TPrecision, TResult, fp4GroupSize( GemmaFeedForward::Dense )>(
                        weight_quantization, caller,
                        [&]<typename TWeightQuantization>() -> TResult
                        {
                            return action.template operator()<
                                TWeightQuantization, TGlobalKvCachePolicy, GemmaFeedForward::Dense>();
                        } );
                } );
        }

        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        using ChassisTransformer = GemmaTransformer<
            TDeviceType, TPrecision, TWeightQuantization, GemmaSlidingKvPolicy, kFeedForward, TGlobalKvCachePolicy>;

        /**
         * @brief The network a plan prices and a load builds: the package's, with the request's draft model and image
         *        embedder beside it.
         *
         * One construction for both, so what the planner priced is what the load builds (Deployment.md 2.1). A draft
         * is checked by a multi-token decode, so selecting one raises the network's decode tokens to the draft and the
         * token before it.
         *
         * @param placement Where a vision tower's weights wait between images. An image embedder's stay on the device.
         */
        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static std::unique_ptr<ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>> constructNetwork(
            std::string_view caller, const WeightsMetadata& metadata, DeviceId device_id,
            const std::optional<SpeculativeDecode>& speculative_decode,
            const std::optional<std::filesystem::path>& image_weights, ImageWeightsPlacement placement )
        {
            auto network = constructDecoder<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>(
                caller, metadata, device_id, speculative_decode );

            if ( !image_weights )
                return network;

            using Network = ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>;

            // The image weights say which of the two they are: the 12B's embedder, or the 26B-A4B's tower.
            const WeightsReader image_reader( *image_weights );
            const WeightsMetadata& image_metadata = image_reader.getWeightsMetadata();

            if constexpr ( Network::kVisionTowerRuns )
            {
                if ( image_metadata.architecture == GemmaVisionTowerConfig::kArchitecture )
                {
                    network->addVisionTower( GemmaVisionTowerConfig::fromMetadata( image_metadata ), placement );

                    return network;
                }
            }

            if constexpr ( Network::kImageEmbedderRuns )
            {
                if ( image_metadata.architecture == GemmaImageEmbedderConfig::kArchitecture )
                {
                    if ( placement == ImageWeightsPlacement::Host )
                    {
                        throw std::invalid_argument( std::format(
                            "{}: an image embedder's weights are kept on the device, and the request keeps them in host memory",
                            caller ) );
                    }

                    network->addImageEmbedder( GemmaImageEmbedderConfig::fromMetadata( image_metadata ) );

                    return network;
                }
            }

            throw std::invalid_argument( std::format( "{}: this model reads no images with '{}' weights on {} at {}", caller,
                image_metadata.architecture, deviceTypeToString( TDeviceType ), tensorDataTypeToString( TPrecision ) ) );
        }

        /// The package's network, with the request's draft model beside it.
        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static std::unique_ptr<ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>> constructDecoder(
            std::string_view caller, const WeightsMetadata& metadata, DeviceId device_id,
            const std::optional<SpeculativeDecode>& speculative_decode )
        {
            using Network = ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>;

            GemmaConfig network_config = configFromMetadata( metadata );

            if ( !speculative_decode )
            {
                return std::make_unique<Network>( metadata.model_name, network_config, device_id );
            }

            if constexpr ( !Network::kDraftModelRuns )
            {
                throw std::invalid_argument( std::format(
                    "{}: no draft model runs on {} at {}; one runs on CUDA at BF16 and on Metal at FP16 and BF16", caller,
                    deviceTypeToString( TDeviceType ), tensorDataTypeToString( TPrecision ) ) );
            }
            else
            {
                speculative_decode->validate();

                WeightsReader drafter_reader( speculative_decode->draft_model );
                const GemmaConfig drafter_config =
                    Network::DrafterType::configFromMetadata( drafter_reader.getWeightsMetadata(), network_config );

                network_config.withDecodeTokens( speculative_decode->draft_tokens + 1 );

                auto network = std::make_unique<Network>( metadata.model_name, network_config, device_id );
                network->addDrafter( drafter_config );

                return network;
            }
        }

        /// The better of the plans with a vision tower's weights in either place, where the request leaves that open.
        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static std::expected<Deployment::Plan, DeviceShortfall> planImpl(
            const std::filesystem::path& path,
            const Deployment::Request& request,
            DeviceId device_id,
            DeviceReadings& readings )
        {
            const auto planAt = [&]( ImageWeightsPlacement placement )
                {
                    return planWithImageWeightsAt<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>(
                        path, request, device_id, readings, placement );
                };

            const auto readsWithTower = [&]
                {
                    return WeightsReader( *request.getImageWeights() ).getWeightsMetadata().architecture
                        == GemmaVisionTowerConfig::kArchitecture;
                };

            if ( !request.getImageWeights() || request.getImageWeightsPlacement()
                || !ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>::kImageWeightsWaitInHost
                || !readsWithTower() )
            {
                return planAt( request.getImageWeightsPlacement().value_or( ImageWeightsPlacement::Device ) );
            }

            // Host memory first: where neither fits, its refusal says the least that would.
            auto in_host = planAt( ImageWeightsPlacement::Host );
            auto on_device = planAt( ImageWeightsPlacement::Device );

            if ( on_device && ( !in_host || Deployment::PlanMerit::of( *on_device ) > Deployment::PlanMerit::of( *in_host ) ) )
                return on_device;

            return in_host;
        }

        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static std::expected<Deployment::Plan, DeviceShortfall> planWithImageWeightsAt(
            const std::filesystem::path& path,
            const Deployment::Request& request,
            DeviceId device_id,
            DeviceReadings& readings,
            ImageWeightsPlacement placement )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            requireStoredQuantizationMatches(
                "GemmaModel::planDeployment", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                request.getWeightQuantization(), fp4GroupSize( kFeedForward ) );

            requireStoredTableMatches<typename ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>::TableQuantizationPolicy>(
                "GemmaModel::planDeployment", path, reader );

            // Construction commits no device memory, but it creates the execution context, which holds some;
            // the reading is taken after it, as the load's build will find the device (Deployment.md 9).
            const auto network = constructNetwork<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>(
                "GemmaModel::planDeployment", metadata, device_id, request.getSpeculativeDecode(), request.getImageWeights(), placement );

            const DeviceReading reading = readings.of( device_id );
            const auto planned = planOnDevice( *network, request, reading,
                network->getConfig().getMaxSequenceLength(), metadata, reader.getWeightQuantization() );

            if ( !planned || !planned->imageWeights() )
                return planned;

            const Deployment::Plan plan = planned->withLargestImageTokens( Gemma::kMaximumImageTokens )
                .withImageWeightsPlacement( placement );
            std::vector<std::size_t> pinned = network->hostImageBlocks( plan.buildContext() );

            if ( pinned.empty() )
                return plan;

            // Beside them, the two buffers the load streams the largest file through. The tower's own file is not streamed.
            std::size_t load_staging = reader.getStreamStagingBytes();

            if ( request.getSpeculativeDecode() )
                load_staging = std::max( load_staging, WeightsReader( request.getSpeculativeDecode()->draft_model ).getStreamStagingBytes() );

            pinned.insert( pinned.end(), 2, load_staging / 2 );

            const std::size_t needed = PinnableHostMemoryInfo::required( pinned );
            const std::size_t available = hostBudget( request, reading );

            // A system that does not say what can be pinned leaves the device's memory to decide alone.
            if ( reading.reportsMemory() && reading.pinnable_host.total_bytes != 0 && needed > available )
            {
                return std::unexpected( DeviceShortfall::hostMemoryDoesNotFit(
                    reading, request.getHeadroom(), plan.contextLength(), plan.footprint(), needed, available ) );
            }

            return plan.withPinnedHostBlocks( std::move( pinned ) );
        }

        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static std::unique_ptr<GemmaModel<TDeviceType, TPrecision>> loadImpl(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();
            const int fp4_group_size = fp4GroupSize( kFeedForward );

            plan.requirePricedFor( "GemmaModel::load", Core::utf8FromPath( path ), metadata, reader.getWeightQuantization() );

            requireStoredQuantizationMatches(
                "GemmaModel::load", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                plan.weightQuantization(), fp4_group_size );

            requireStoredTableMatches<typename ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>::TableQuantizationPolicy>(
                "GemmaModel::load", path, reader );

            auto network = constructNetwork<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>(
                "GemmaModel::load", metadata, plan.device(), plan.speculativeDecode(), plan.imageWeights(), plan.imageWeightsPlacement() );

            network->build( plan.buildContext() );

            Logging::Logger::info( network->toString() );

            network->loadParameters( reader );

            if constexpr ( decltype( network )::element_type::kDraftModelRuns )
            {
                if ( plan.speculativeDecode() )
                {
                    WeightsReader drafter_reader( plan.speculativeDecode()->draft_model );
                    network->loadDrafterParameters( drafter_reader );
                }
            }

            if constexpr ( decltype( network )::element_type::kImagesRun )
            {
                if ( plan.imageWeights() )
                {
                    WeightsReader image_reader( *plan.imageWeights() );
                    network->loadImageParameters( image_reader );
                }
            }

            const GemmaConfig network_config = network->getConfig();

            return std::unique_ptr<GemmaModel<TDeviceType, TPrecision>>(
                new GemmaModel<TDeviceType, TPrecision>(
                    std::move( network ), network_config,
                    plan, metadata, fp4_group_size, RuntimeMode::Inference ) );
        }

        /**
         * @brief The footprint sibling of loadImpl: same prologue, stops before build().
         *
         * Everything above network->build() is shared with the load path deliberately -- the
         * artifact check, the geometry, and the context-length validation must be the ones a
         * real load would apply, or the reported figure describes a model that would not load.
         */
        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TGlobalKvCachePolicy, GemmaFeedForward kFeedForward>
        static DeploymentFootprint deploymentFootprintImpl(
            const std::filesystem::path& path,
            const GemmaModelConfig& model_config,
            DeviceId device_id )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            requireStoredQuantizationMatches(
                "GemmaModel::getDeploymentFootprint", Core::utf8FromPath( path ),
                reader.getWeightQuantization(), model_config.getWeightQuantization(),
                fp4GroupSize( kFeedForward ) );

            requireStoredTableMatches<typename ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>::TableQuantizationPolicy>(
                "GemmaModel::getDeploymentFootprint", path, reader );

            GemmaConfig network_config = configFromMetadata( metadata );

            if ( model_config.getContextLength() > network_config.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format(
                    "GemmaModel::getDeploymentFootprint: context_length {} exceeds trained max_seq_len {}",
                    model_config.getContextLength(),
                    network_config.getMaxSequenceLength() ) );
            }

            const dim_t context_length = static_cast<dim_t>( model_config.getContextLength() );

            // Construction commits no device memory -- that is the whole premise. The graph
            // exists, correctly shaped, and is then asked rather than built.
            auto network = std::make_unique<ChassisTransformer<TWeightQuantization, TGlobalKvCachePolicy, kFeedForward>>(
                metadata.model_name, network_config, device_id );

            // The one reading of the device this prediction takes, and the graph is priced at the
            // chunk chosen against it (Deployment.md section 4). Taken after construction, as the
            // load takes its own: the execution context construction creates holds device memory,
            // and a reading before it names a chunk no build can get.
            const BuildContext priced =
                BuildContext( shape_t{ 1, context_length }, RuntimeMode::Inference, false )
                .withAllocationGranularity( allocationGranularity( device_id ) );
            const std::size_t free_bytes = readFreeDeviceBytes( device_id );
            PrefillChunking prefill = choosePrefillChunk( *network, priced, free_bytes ).prefill;

            // After the chunk, from what it left: a block of score rows for the layers that prefill unfused.
            const BuildContext chunked = priced.withPrefillSize( prefill.chunk_rows );
            prefill.score_rows = choosePrefillScoreRows( *network, chunked, free_bytes );

            return DeploymentFootprint{
                network->getRequiredMemory( chunked.withPrefillScoreRows( prefill.score_rows ) ), prefill };
        }

        // Architecture config (from checkpoint metadata): the trained network geometry.
        GemmaConfig config_;


        // Deployment config this model was loaded with. The deployment context length
        // (model_config_.getContextLength(), exposed via contextLength()) is the KV-cache depth the
        // network was BUILT with -- it may be far below the architectural max
        // (config_.getMaxSequenceLength()), and the prompt check + decode loop bound against THIS,
        // not the architectural max, or the GQA op throws when a write position reaches the cache
        // size. Retained for diagnostics/provenance: the weight-quant / kv-compression were
        // previously discarded after the dispatch switch.
        GemmaModelConfig model_config_;

        // The plan this model executed; reported, never re-derived.
        Deployment::Plan plan_;

        // Device decode-input buffer: the sampler writes the next token here in place,
        // and decode() reads it directly -- no host staging round-trip.
        TokenIndexType decode_token_device_;

        // Speculative decode (Gemma4Mtp.md 4.2 b), one row when the plan selects no draft model: slot 0 the token at
        // a round's position, then the draft. The speculative sampler writes the next round's slot 0 (4.8).
        TokenIndexType draft_tokens_device_;

        // The token ids whose K/V the caches currently hold, in position order:
        // the last prefilled prompt plus every token fed through decode (appended
        // in lockstep with the decode call). Drives the transparent prompt-prefix
        // reuse in onGenerating (PromptCaching.md): host-side bookkeeping only,
        // bounded by the deployment context length.
        std::vector<std::int32_t> kv_token_history_;

        // The images among those tokens, which are alike whatever the image, in position order.
        std::vector<PlacedImage> cached_images_;

        // The length of the prompt whose end the network saved (savePosition), 0 when none: the prefix the next
        // generation returns to when a long reply has wrapped the sliding layers' rings past it.
        std::int64_t saved_prompt_length_{ 0 };

        // Gemma 4's stop set, as every checkpoint's generation_config.json declares it: <eos> = 1, <turn|> = 106, and
        // <|tool_response> = 50, which the model writes once it has made every call it means to make before seeing a
        // result. These are the MODEL defaults; the library does not parse the tokenizer -- a harness that owns the
        // tokenizer may override the stop set per call via GenerateParams::stop_tokens.
        static constexpr std::int32_t kEosToken = 1;
        static constexpr std::int32_t kEndOfTurnToken = 106;
        static constexpr std::int32_t kToolResponseToken = 50;

        std::int32_t eosToken() const noexcept override
        {
            return kEosToken;
        }

        std::unordered_set<std::int32_t> stopTokens() const override
        {
            return { kEosToken, kEndOfTurnToken, kToolResponseToken };
        }

        /**
         * @brief Gemma applies a final logit softcap (30 * tanh(logits / 30)) at the sampler.
         */
        float finalLogitSoftcap() const noexcept override
        {
            return config_.getFinalLogitSoftcapping();
        }

        // Gemma 4's image, audio and video markers, the same ids at every size (each checkpoint's config.json:
        // boi 255999, image 258880, eoi 258882, boa 256000, audio 258881, eoa 258883, video 258884). A reply is text
        // whatever the prompt held, so it never spends a token on one; the 12B has sampled `<image|>` mid-sentence when
        // nothing stopped it. The checkpoint's own suppress_tokens names two, 258882 and 258883.
        static constexpr std::int32_t kImageToken = 258880;
        static constexpr std::array<std::int32_t, 7> kModalityMarkerTokens = {
            255999, kImageToken, 258882, 256000, 258881, 258883, 258884 };

        // A reduced test vocabulary has none of the markers.
        std::vector<std::int32_t> suppressedTokens() const override
        {
            std::vector<std::int32_t> tokens;

            for ( const std::int32_t token : kModalityMarkerTokens )
            {
                if ( token < vocabSize() )
                    tokens.push_back( token );
            }

            return tokens;
        }

        // ====================================================================
        // Generation helpers
        // ====================================================================

        TokenIndexType makeTokenTensor( std::span<const std::int32_t> token_ids ) const
        {
            // REVIEW: The inference path data movement is suboptimal:
            // the token_ids vector is copied to a CPU tensor, then copied to the device tensor.
            // Ideally, we would construct the device tensor directly from the vector without an intermediate copy.

            shape_t shape = { 1, static_cast<std::int64_t>( token_ids.size() ) };
            TokenIndexType device_tensor( this->getDeviceId(), shape );

            Tensor<dtype_t::INT32, CpuMemoryResource> cpu_tensor( Device::Cpu(), shape );

            std::memcpy( cpu_tensor.data(), token_ids.data(), token_ids.size() * sizeof( std::int32_t ) );

            copy( cpu_tensor, device_tensor );

            return device_tensor;
        }
    };
}
