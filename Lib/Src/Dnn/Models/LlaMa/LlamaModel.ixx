/**
 * @file LlamaModel.ixx
 * @brief LLaMA inference model.
 *
 * Inference-only wrapper around a loaded LlamaTransformer network.
 */

export module Dnn.Models.LlamaModel;

import std;
import Core.FilePath;
import Dnn.Models.LlamaModelConfig;
import Dnn.LanguageModel;
import Dnn.LanguageModelConfig;
import Dnn.GenerateParams;
import Dnn.GenerationPause;
import Dnn.GenerateStatus;
import Dnn.GenerateResult;
import Dnn.PromptPrefixReuse;
import Dnn.LanguageModelNetwork;
import Dnn.Models.QuantizationDispatch;
import Deployment.PrefillChunkRule;
import Deployment.PrefillScoreRowsRule;
import Deployment.DeviceReading;
import Deployment.Request;
import Deployment.Plan;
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
import Dnn.Components.LlamaTransformer;
import Dnn.Components.RopeFrequencyScaling;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.DeviceTypeTraits.Cpu;
import Compute.CpuMemoryResource;
#ifdef MILA_HAS_CUDA
import Compute.DeviceTypeTraits.Cuda;
#endif
import Compute.ExecutionContextFactory;
import Serialization.WeightsReader;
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
     * @brief LLaMA 3 compatible inference model.
     *
     * Owns a loaded, built LlamaTransformer and exposes generate()
     * for autoregressive text generation. Supports the prefill + KV-cache
     * decode two-phase generation loop.
     *
     * Construction is only possible via load(). The network is always
     * in a built, weights-loaded, inference-mode state when generation is called.
     *
     * Thread safety: not thread-safe; external synchronization required if shared.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class LlamaModel : public LanguageModel<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using ModelBase = LanguageModel<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;

        LlamaModel( const LlamaModel& ) = delete;
        LlamaModel& operator=( const LlamaModel& ) = delete;
        LlamaModel( LlamaModel&& ) = default;
        LlamaModel& operator=( LlamaModel&& ) = default;

        ~LlamaModel() = default;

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
            if ( requested.getSpeculativeDecode() )
                throw std::invalid_argument( "LlamaModel::planDeployment: Llama has no draft model to decode with" );

            if ( requested.getImageWeights() )
                throw std::invalid_argument( "LlamaModel::planDeployment: Llama reads no images" );

            // After the checks the request answers alone, so a malformed one is refused before the package is read.
            const Deployment::Request request =
                requested.resolveWeightQuantization( WeightsReader( path ).getWeightQuantization() );

            return planOnAllowedDevices( request, TDeviceType, [&]( DeviceId device )
                {
                    return dispatchChassis<std::expected<Deployment::Plan, DeviceShortfall>>(
                        request.getWeightQuantization(), request.getKvCacheCompression(), "LlamaModel::planDeployment",
                        [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>()
                        {
                            return planImpl<TWeightQuantization, TKvCachePolicy>( path, request, device );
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
        static std::unique_ptr<LlamaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            requireDevice( "LlamaModel::load", plan.device() );

            return dispatchChassis<std::unique_ptr<LlamaModel<TDeviceType, TPrecision>>>(
                plan.weightQuantization(), plan.kvCacheCompression(), "LlamaModel::load",
                [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>()
                {
                    return loadImpl<TWeightQuantization, TKvCachePolicy>( path, plan );
                } );
        }

        /**
         * @brief Plan the request and load its best plan.
         *
         * @throws Deployment::RefusedError when nothing fits, carrying the refusal.
         */
        static std::unique_ptr<LlamaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Request& request )
        {
            const auto planned = planDeployment( path, request );

            if ( !planned )
            {
                throw Deployment::RefusedError( "LlamaModel::load", planned.error() );
            }

            return load( path, planned->best() );
        }

        /**
         * @brief Load Llama at a fixed context length: the request every value of which is fixed.
         *
         * The model_config carries the deployment decisions (context length, weight quantization, KV-cache
         * compression); every architectural parameter is read from the checkpoint metadata. A context length
         * that does not fit is refused rather than attempted (Deployment.md 12.2).
         *
         * @throws std::invalid_argument  on device type mismatch or zero context length.
         * @throws Deployment::RefusedError when the context length does not fit the device.
         * @throws std::runtime_error     on load failure or unsupported quantization.
         */
        static std::unique_ptr<LlamaModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const LlamaModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            requireDevice( "LlamaModel::load", device_id );

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument(
                    "LlamaModel::load: context_length must be greater than zero" );
            }

            return load( path, Deployment::Request::fromModelConfig( model_config ).withAllowedDevices( device_id ) );
        }

        /// The plan this model was loaded with: what it runs, not a second derivation of it.
        const Deployment::Plan& getDeploymentPlan() const noexcept
        {
            return plan_;
        }

        /// AnyPosition: every layer caches each position, so a prompt resumes after any prefix it shares.
        PromptPrefixReuse promptPrefixReuse() const noexcept
        {
            return PromptPrefixReuse::AnyPosition;
        }

        /**
         * @brief What loading this checkpoint at this context length would cost in VRAM.
         *
         * Reads the artifact header for geometry and constructs the graph, then reports what
         * build() would allocate -- without building it and without reading a weight.
         * Returns measurements only; the fits/does-not verdict is adaptor policy.
         * See Specifications/Dnn/Core/Components/MemoryFootprint.md.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or unsupported quantization.
         */
        static MemoryStats getRequiredMemory(
            const std::filesystem::path& path,
            const LlamaModelConfig& model_config,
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
         * cannot tell it: the scratch cost per chunk row carries a 2 * context_length term, so
         * a longer context buys a smaller chunk. See Specifications/Apps/Chat/ChatConfiguration.md
         * section 6.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or unsupported quantization.
         */
        static DeploymentFootprint getDeploymentFootprint(
            const std::filesystem::path& path,
            const LlamaModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format(
                    "LlamaModel::getDeploymentFootprint: device type mismatch: expected {}, got {}",
                    deviceTypeToString( TDeviceType ),
                    deviceTypeToString( device_id.type ) ) );
            }

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument(
                    "LlamaModel::getDeploymentFootprint: context_length must be greater than zero" );
            }

            // Same dispatcher as load, and deliberately so: the footprint path and
            // the load path must reach the identical template instantiation or a model reports
            // a figure it does not allocate.
            return dispatchChassis<DeploymentFootprint>(
                model_config.getWeightQuantization(),
                model_config.getKvCacheCompression(),
                "LlamaModel::getDeploymentFootprint",
                [&]<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>()
                {
                    return deploymentFootprintImpl<TWeightQuantization, TKvCachePolicy>(
                        path, model_config, device_id );
                } );
        }

        // ====================================================================
        // Accessors
        // ====================================================================

        const LlamaConfig& getConfig() const noexcept
        {
            return config_;
        }

        /**
         * @brief The network geometry a load of this file builds.
         *
         * Public so a caller that constructs the network itself uses the geometry a real load
         * would, rather than a second reading of the metadata.
         */
        static LlamaConfig configFromMetadata( const WeightsMetadata& metadata )
        {
            LlamaConfig config(
                static_cast<dim_t>(metadata.embedding_dim),
                static_cast<dim_t>(metadata.num_layers) );

            config.withVocabularyLength( static_cast<dim_t>(metadata.vocab_size) )
                .withMaxSequenceLength( static_cast<dim_t>(metadata.max_seq_length) )
                .withNumHeads( static_cast<dim_t>(metadata.num_heads) )
                .withNumKVHeads( static_cast<dim_t>(metadata.num_kv_heads) )
                .withHiddenDimension( static_cast<dim_t>(metadata.hidden_dim) )
                .withRoPETheta( metadata.rope_theta )
                .withRoPEFrequencyScaling( frequencyScalingFromMetadata( metadata ) )
                .withBias( metadata.use_bias );

            return config;
        }

        /**
         * @brief How the file says this model's rotary positions are scaled.
         *
         * @throws std::runtime_error when the file does not say, which is every Llama file written before it could:
         *         Llama 3.1 and 3.2 are wrong at every position without their scaling, so such a file is refused
         *         rather than run as if it had none.
         */
        static RopeFrequencyScaling frequencyScalingFromMetadata( const WeightsMetadata& metadata )
        {
            if ( metadata.rope_scaling == "none" )
            {
                return RopeFrequencyScaling{};
            }

            if ( metadata.rope_scaling == "llama3" )
            {
                return RopeFrequencyScaling{
                    metadata.rope_scaling_factor,
                    metadata.rope_low_frequency_factor,
                    metadata.rope_high_frequency_factor,
                    static_cast<dim_t>(metadata.rope_original_context_length) };
            }

            if ( metadata.rope_scaling.empty() )
            {
                throw std::runtime_error( std::format(
                    "'{}' was packaged by an earlier version of Mila, which did not record how the model's positions "
                    "are scaled. Install or convert it again.", metadata.model_name ) );
            }

            throw std::runtime_error( std::format(
                "'{}' scales its positions by the rule '{}', which Mila does not support.",
                metadata.model_name, metadata.rope_scaling ) );
        }

        // ====================================================================
        // Diagnostics
        // ====================================================================

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "LlamaModel\n";
            oss << "Device: " << this->getDeviceId().toString() << "\n";
            oss << "Vocabulary: " << config_.getVocabSize() << " tokens\n";

            // Two different numbers, and only the first bounds generation: the session was
            // built for context_length_, while config_ carries the maximum the checkpoint
            // declares. Reporting only the latter overstates the usable window.
            oss << "Context length: " << context_length_ << " tokens\n";
            oss << "Architectural maximum: " << config_.getMaxSequenceLength() << " tokens\n";
            oss << "Embedding dim: " << config_.getModelDim() << "\n";
            oss << "Layers: " << config_.getNumLayers() << "\n";
            oss << "Heads: " << config_.getNumHeads() << "\n";
            oss << "KV heads: " << config_.getNumKVHeads() << "\n";
            oss << "MLP hidden dim: " << config_.getHiddenDimension() << "\n";
            oss << "RoPE theta: " << config_.getRoPETheta() << "\n";

            return oss.str();
        }

    protected:

        // ====================================================================
        // LanguageModel overrides
        // ====================================================================

        void forgetCachedPrompt() noexcept override
        {
            kv_token_history_.clear();
        }

        /// The tokens the caches hold; Llama's positional caches need no saved prompt.
        void onSaveState( ModelState& state ) override
        {
            state.cached_tokens = kv_token_history_;
            state.saved_prompt.clear();
        }

        void onRestoreState( const ModelState& state ) override
        {
            kv_token_history_ = state.cached_tokens;
        }

        /**
         * @brief Prefill + KV-cache decode loop with per-token streaming.
         *
         * Phase 1 (prefill): runs the full prompt through prefill() to populate
         * the KV cache and samples the first new token from the last position.
         * Phase 2 (decode): iterates one token at a time until max_new_tokens
         * is reached, a stop token is sampled, or stop is requested.
         *
         * on_token is called for every generated token except a stop token.
         *
         * @param prompt_tokens  Input token ids; refused if they exceed the deployment context.
         * @param on_token       Callback invoked once per generated token (not a stop token).
         * @param params         Per-call generation parameters (loop bound + sampling).
         * @param stop           Stop token for cooperative cancellation.
         * @return               Why generation stopped, and the prompt tokens reused.
         */
        GenerateResult onGenerating(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop ) override
        {
            if ( prompt_tokens.size() > static_cast<std::size_t>( context_length_ ) )
            {
                throw std::invalid_argument( std::format(
                    "LlamaModel::onGenerating: prompt length {} exceeds deployment context length {}",
                    prompt_tokens.size(), context_length_ ) );
            }

            // Stop set: model defaults, or the caller's per-call override.
            std::unordered_set<std::int32_t> stop_ids;

            if ( params.stop_tokens.empty() )
                stop_ids = stopTokens();
            else
                for ( auto id : params.stop_tokens )
                    stop_ids.insert( static_cast<std::int32_t>( id ) );

            const std::int64_t seq_len = static_cast<std::int64_t>( prompt_tokens.size() );
            auto prefill_input = makeTokenTensor( prompt_tokens );

            // Transparent KV prefix reuse (PromptCaching.md): cache positions [0, n) are a deterministic
            // function of the first n tokens, so exact token equality against what the caches hold is the
            // sole validity test. The reused prompt rounds differently from a whole one, so a caller that
            // needs the reply independent of earlier calls turns reuse off. Capped at seq_len - 1 so the final
            // position prefills and the sampled logits are fresh; a refused rewind falls back to the full
            // prefill, which positionally overwrites regardless of cache state.
            std::int64_t common = 0;
            const std::int64_t comparable = std::min( seq_len, static_cast<std::int64_t>( kv_token_history_.size() ) );

            while ( common < comparable && kv_token_history_[ static_cast<std::size_t>( common ) ] == prompt_tokens[ static_cast<std::size_t>( common ) ] )
                ++common;

            const std::int64_t reuse = std::min( common, seq_len - 1 );

            const bool reused = params.reuse_kv_prefix && reuse > 0
                && this->getNetwork().rewindKvCache( reuse );

            const dim_t reused_prompt_tokens = reused ? reuse : 0;

            auto& logits = this->prefillPausing( prefill_input, reused_prompt_tokens, plan_.prefillChunkRows(), params.pause );

            if ( reused )
                Logging::Logger::info( std::format(
                    "LlamaModel: KV prefix reuse -- skipped {} of {} prompt tokens", reuse, seq_len ) );

            // The caches now hold exactly the prompt; decode appends below in lockstep.
            kv_token_history_.assign( prompt_tokens.begin(), prompt_tokens.end() );

            // Decode-ahead pipeline: the sampler runs on the network stream (ordered after the
            // forward that produced the logits) and writes the sampled token into
            // decode_token_device_ in place, so the NEXT forward is enqueued before the host has
            // read the token id back and the host's per-token work overlaps the GPU's.
            this->enqueueSampleNext( logits, decode_token_device_, params.sampling );

            dim_t position = seq_len;
            int emitted = 0;

            // nullopt max_new_tokens => run to a stop token / the context bound (the guard below).
            const int max_new = params.max_new_tokens.value_or( static_cast<int>( context_length_ ) );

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

                    return { GenerateStatus::ClientCancelled, reused_prompt_tokens };
                }

                // Decode ahead only when another step could consume its logits: within the
                // per-call token budget, and with KV-cache room. RoPE is computed rather than
                // looked up, so a decode past the context length would overrun the cache quietly
                // instead of failing.
                const bool more_steps_allowed = emitted + 1 < max_new;
                const bool cache_has_room = position < context_length_;

                TensorType* decode_logits = nullptr;

                if ( more_steps_allowed && cache_has_room )
                    decode_logits = &this->getNetwork().decode( decode_token_device_, position );

                const std::int32_t token = sampled ? *std::exchange( sampled, std::nullopt ) : this->awaitSampledToken();

                if ( decode_logits )
                {
                    // The ahead-decode entered this token into the KV cache at `position`, whatever it
                    // turns out to be; the reuse history records it in lockstep.
                    kv_token_history_.push_back( token );
                    ++position;
                }

                if ( stop_ids.contains( token ) )
                {
                    // The ahead-decode of the stop token may still be in flight.
                    this->getNetwork().synchronize();

                    return { GenerateStatus::Success, reused_prompt_tokens };
                }

                on_token( token );
                ++emitted;

                if ( !decode_logits )
                {
                    // No ahead-decode was enqueued, so the stream drained at the await above.
                    // Token budget takes precedence over the context bound.
                    return { more_steps_allowed
                        ? GenerateStatus::ContextOverflow
                        : GenerateStatus::MaxNewTokensReached, reused_prompt_tokens };
                }

                this->enqueueSampleNext( *decode_logits, decode_token_device_, params.sampling );
            }
        }

        /**
         * @brief Training loop -- not yet implemented for LlamaModel.
         *
         * @throws std::runtime_error always.
         */
        void onTraining() override
        {
            throw std::runtime_error(
                "LlamaModel::onTraining: training not yet implemented" );
        }

        /**
         * @brief Maximum sequence length from LLaMA config.
         */
        dim_t maxSequenceLength() const noexcept override
        {
            return config_.getMaxSequenceLength();
        }

        /**
         * @brief Vocabulary size from LLaMA config.
         */
        dim_t vocabSize() const noexcept override
        {
            return config_.getVocabSize();
        }

    private:

        explicit LlamaModel(
            std::unique_ptr<LanguageModelNetwork<TDeviceType, TPrecision>> network,
            const LlamaConfig& config,
            const Deployment::Plan& plan,
            RuntimeMode runtime_mode,
            Serialization::WeightsMetadata source_metadata )
            : ModelBase( std::move( network ), runtime_mode,
                std::move( source_metadata ), plan.weightQuantization() )
            , config_( config ), context_length_( plan.contextLength() ), plan_( plan )
            , decode_token_device_( this->getDeviceId(), shape_t{ 1, 1 } )
        {
            // Every load path builds the model here; a network built directly stays off (DecodeGraph.md 4.6).
            this->setDecodeReplay( true );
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
         * @brief The one runtime-to-compile-time bridge for planning, loading and the footprint.
         *
         * Every Llama layer attends the full context, so the request's KV setting is every layer's cache. Every
         * entry point reaches the identical instantiation through here, or a plan would price a network the load
         * does not build.
         */
        template<typename TResult, typename TAction>
        static TResult dispatchChassis(
            WeightQuantization weight_quantization, KvCacheCompression kv_cache_compression,
            std::string_view caller, TAction&& action )
        {
            return dispatchKvCacheCompression<TDeviceType, TPrecision, TResult>( kv_cache_compression, caller,
                [&]<KvCachePolicy TKvCachePolicy>() -> TResult
                {
                    // Unconstrained: MSVC loses the concept's name in a constrained lambda nested in another.
                    return dispatchWeightQuantization<TDeviceType, TPrecision, TResult>( weight_quantization, caller,
                        [&]<typename TWeightQuantization>() -> TResult
                        {
                            return action.template operator()<TWeightQuantization, TKvCachePolicy>();
                        } );
                } );
        }

        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>
        static std::expected<Deployment::Plan, DeviceShortfall> planImpl(
            const std::filesystem::path& path,
            const Deployment::Request& request,
            DeviceId device_id )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            requireStoredQuantizationMatches(
                "LlamaModel::planDeployment", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                request.getWeightQuantization() );

            const LlamaConfig network_config = configFromMetadata( metadata );

            // Construction commits no device memory, but it creates the execution context, which holds some;
            // the reading is taken after it, as the load's build will find the device (Deployment.md 9).
            const LlamaTransformer<TDeviceType, TPrecision, TWeightQuantization, TKvCachePolicy> network(
                metadata.model_name, network_config, device_id );

            return planOnDevice( network, request, DeviceReading::take( device_id ),
                network_config.getMaxSequenceLength(), metadata, reader.getWeightQuantization() );
        }

        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>
        static std::unique_ptr<LlamaModel<TDeviceType, TPrecision>> loadImpl(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            plan.requirePricedFor( "LlamaModel::load", Core::utf8FromPath( path ), metadata, reader.getWeightQuantization() );

            requireStoredQuantizationMatches(
                "LlamaModel::load", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                plan.weightQuantization() );

            const LlamaConfig network_config = configFromMetadata( metadata );

            using ConcreteTransformerType = LlamaTransformer<TDeviceType, TPrecision, TWeightQuantization, TKvCachePolicy>;
            auto network = std::make_unique<ConcreteTransformerType>( metadata.model_name, network_config, plan.device() );

            network->build( plan.buildContext() );

            Logging::Logger::info( network->toString() );

            network->loadParameters( reader );

            return std::unique_ptr<LlamaModel<TDeviceType, TPrecision>>(
                new LlamaModel<TDeviceType, TPrecision>(
                    std::move( network ), network_config, plan, RuntimeMode::Inference, metadata ) );
        }

        /**
         * @brief The footprint sibling of loadImpl: same prologue, stops before build().
         */
        template<WeightQuantPolicy TWeightQuantization, KvCachePolicy TKvCachePolicy>
        static DeploymentFootprint deploymentFootprintImpl(
            const std::filesystem::path& path,
            const LlamaModelConfig& model_config,
            DeviceId device_id )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            requireStoredQuantizationMatches(
                "LlamaModel::getDeploymentFootprint", Core::utf8FromPath( path ),
                reader.getWeightQuantization(), model_config.getWeightQuantization() );

            LlamaConfig network_config = configFromMetadata( metadata );

            if ( model_config.getContextLength() > network_config.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format(
                    "LlamaModel::getDeploymentFootprint: context_length {} exceeds max_seq_len {}",
                    model_config.getContextLength(),
                    network_config.getMaxSequenceLength() ) );
            }

            using ConcreteTransformerType =
                LlamaTransformer<TDeviceType, TPrecision, TWeightQuantization, TKvCachePolicy>;

            // Construction commits no device memory -- the graph exists and is asked, not built.
            auto network = std::make_unique<ConcreteTransformerType>(
                metadata.model_name, network_config, device_id );

            const dim_t context_length = static_cast<dim_t>( model_config.getContextLength() );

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

        LlamaConfig config_;
        std::int64_t context_length_;

        // The plan this model executed; reported, never re-derived.
        Deployment::Plan plan_;

        // The sampled token, written in place by the sampler and read by the next decode.
        TokenIndexType decode_token_device_;

        // The token ids whose K/V the caches hold, in position order: the last prefilled prompt plus every
        // token fed through decode. Drives the prefix reuse in onGenerating; host-side bookkeeping only,
        // bounded by the deployment context length.
        std::vector<std::int32_t> kv_token_history_;

        /**
         * @brief LLaMA 3.x end-of-sequence token.
         * <|end_of_text|> = 128001.
         */
        std::int32_t eosToken() const noexcept override
        {
            return 128001;
        }

        /**
         * @brief Llama 3.x generation stop tokens.
         *
         * Halts on <|end_of_text|> (128001), <|eot_id|> (128009),
         * and <|eom_id|> (128008). The latter two are the primary
         * turn and tool-call boundaries in instruct-format generation.
         */
        std::unordered_set<std::int32_t> stopTokens() const override
        {
            return { 128001, 128009, 128008 };
        }

        // ====================================================================
        // Generation helpers
        // ====================================================================

        TokenIndexType makeTokenTensor( std::span<const std::int32_t> token_ids ) const
        {
            shape_t shape = { 1, static_cast<std::int64_t>(token_ids.size()) };
            TokenIndexType device_tensor( this->getDeviceId(), shape );

            Tensor<dtype_t::INT32, CpuMemoryResource> cpu_tensor( Device::Cpu(), shape );

            std::memcpy( cpu_tensor.data(), token_ids.data(), token_ids.size() * sizeof( std::int32_t ) );

            copy( cpu_tensor, device_tensor );

            return device_tensor;
        }
    };
}
