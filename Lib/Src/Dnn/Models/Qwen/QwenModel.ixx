/**
 * @file QwenModel.ixx
 * @brief Qwen 3.8 inference model.
 *
 * Inference-only wrapper around a loaded QwenTransformer network. Follows GemmaModel,
 * which is the family this one is modelled on -- both drive a heterogeneous layer stack --
 * with two deliberate divergences, each forced by the Gated DeltaNet mixer:
 *
 *  - PREFIX REUSE ONLY FROM A SAVED POSITION. A recurrent state is a lossy summary of every
 *    position it has seen, so it cannot be rewound to an arbitrary position. Each generation
 *    saves the state at the end of its prompt, and the next resumes there when its prompt
 *    extends that one. See Qwen3.8.md section 7.
 *
 *  - THE MIXER STATE IS SELF-CLEANING AT PREFILL, not reset by a call. `prefill` at
 *    position 0 zeroes the recurrent state and starts the convolution window cold
 *    (`GatedDeltaRule::prefill`, `CausalConv1d::prefill`), so a fresh generation cannot
 *    inherit the previous one's state. That is also why `prefillFrom` at a non-zero offset
 *    is reached only after a rewind to the saved position put the matching state back.
 */

export module Dnn.Models.QwenModel;

import std;
import Core.FilePath;
import Dnn.Models.QwenModelConfig;
import Dnn.LanguageModel;
import Dnn.LanguageModelConfig;
import Dnn.LanguageModelNetwork;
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
import Dnn.Models.QuantizationDispatch;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.RuntimeMode;
import Dnn.Components.QwenTransformer;
import Dnn.Components.QwenConfig;
import Dnn.Components.QwenPrecisionPlan;
import Dnn.Components.QwenFp4Codebook3PrecisionPlan;
import Dnn.GenerateParams;
import Dnn.GenerationPause;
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
import Compute.CudaPinnedMemoryResource;
#endif
import Compute.ExecutionContextFactory;
import Compute.OperationTraits;
import Compute.OperationType;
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
     * @brief Qwen 3.8 compatible inference model.
     *
     * Owns a loaded, built QwenTransformer and drives the prefill + decode loop.
     * Construction is only possible via load().
     *
     * Thread safety: not thread-safe; external synchronization required if shared.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class QwenModel : public LanguageModel<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using ModelBase = LanguageModel<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;

        QwenModel( const QwenModel& ) = delete;
        QwenModel& operator=( const QwenModel& ) = delete;
        QwenModel( QwenModel&& ) = default;
        QwenModel& operator=( QwenModel&& ) = default;

        ~QwenModel() = default;

        /**
         * @brief Decide how this package would run on the devices the request allows, allocating nothing.
         *
         * Reads the weights header and, for each allowed device, constructs the graph there, takes one reading and
         * plans against it (Specifications/Deployment/Deployment.md). Nothing fitting is an answer, not an error: the refusal
         * names why for each device, and the devices not allowed.
         *
         * @throws std::invalid_argument on a device type mismatch, or a context length past the trained maximum.
         * @throws std::runtime_error    on an unreadable package or a quantization mode this chassis does not
         *                               carry.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const Deployment::Request& requested )
        {
            if ( requested.getSpeculativeDecode() )
                throw std::invalid_argument( "QwenModel::planDeployment: Qwen has no draft model to decode with" );

            if ( requested.getImageWeights() )
                throw std::invalid_argument( "QwenModel::planDeployment: Qwen reads no images" );

            // After the checks the request answers alone, so a malformed one is refused before the package is read.
            const Deployment::Request request =
                requested.resolveWeightQuantization( WeightsReader( path ).getWeightQuantization() );

            return planOnAllowedDevices( request, TDeviceType, [&]( DeviceId device )
                {
                    return dispatchChassis<std::expected<Deployment::Plan, DeviceShortfall>>(
                        request.getWeightQuantization(), request.getKvCacheCompression(), "QwenModel::planDeployment",
                        [&]<typename TWeightPlan, KvCachePolicy TKvCachePolicy>()
                        {
                            return planImpl<TWeightPlan, TKvCachePolicy>( path, request, device );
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
        static std::unique_ptr<QwenModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            validateDeployment( "QwenModel::load", plan.device() );

            return dispatchChassis<std::unique_ptr<QwenModel<TDeviceType, TPrecision>>>(
                plan.weightQuantization(), plan.kvCacheCompression(), "QwenModel::load",
                [&]<typename TWeightPlan, KvCachePolicy TKvCachePolicy>()
                {
                    return loadImpl<TWeightPlan, TKvCachePolicy>( path, plan );
                } );
        }

        /**
         * @brief Plan the request and load its best plan.
         *
         * @throws Deployment::RefusedError when nothing fits, carrying the refusal.
         */
        static std::unique_ptr<QwenModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Request& request )
        {
            const auto planned = planDeployment( path, request );

            if ( !planned )
            {
                throw Deployment::RefusedError( "QwenModel::load", planned.error() );
            }

            return load( path, planned->best() );
        }

        /**
         * @brief Load Qwen 3.8 at a fixed context length: the request every value of which is fixed.
         *
         * The model_config carries the deployment decisions (context length, weight quantization, KV-cache
         * compression); every architectural parameter is read from the checkpoint metadata. A context length
         * that does not fit is refused rather than attempted (Deployment.md 12.2).
         *
         * @throws std::invalid_argument  on device type mismatch or zero context length.
         * @throws Deployment::RefusedError when the context length does not fit the device.
         * @throws std::runtime_error     on load failure or a quantization mode this chassis does not carry.
         */
        static std::unique_ptr<QwenModel<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const QwenModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            validateRequest( "QwenModel::load", model_config, device_id );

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
         * therefore without needing the device to have room.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or an unsupported mode.
         */
        static MemoryStats getRequiredMemory(
            const std::filesystem::path& path,
            const QwenModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            return getDeploymentFootprint( path, model_config, device_id ).memory;
        }

        /**
         * @brief The same prediction, plus how this deployment would chunk its prefill.
         *
         * Everything before the build is shared with load deliberately: the
         * artifact check, the geometry and the context-length validation must be the ones a
         * real load would apply, or the reported figure describes a model that would not load.
         *
         * @throws std::invalid_argument on device type mismatch or zero context length.
         * @throws std::runtime_error    on an unreadable artifact or an unsupported mode.
         */
        static DeploymentFootprint getDeploymentFootprint(
            const std::filesystem::path& path,
            const QwenModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            validateRequest( "QwenModel::getDeploymentFootprint", model_config, device_id );

            // The same dispatcher as load, deliberately: the footprint path and the
            // load path must reach the identical instantiation, or a model reports a figure it
            // does not allocate. At 2.90 bits against BF16 that error would be a factor of six.
            return dispatchChassis<DeploymentFootprint>(
                model_config.getWeightQuantization(), model_config.getKvCacheCompression(),
                "QwenModel::getDeploymentFootprint",
                [&]<typename TWeightPlan, KvCachePolicy TKvCachePolicy>()
                {
                    return deploymentFootprintImpl<TWeightPlan, TKvCachePolicy>(
                        path, model_config, device_id );
                } );
        }

        // ====================================================================
        // Accessors
        // ====================================================================

        /// Architecture/network configuration (read from the checkpoint metadata).
        const QwenConfig& getNetworkConfig() const noexcept
        {
            return config_;
        }

        /// Deployment configuration this model was loaded with.
        const QwenModelConfig& getModelConfig() const noexcept
        {
            return model_config_;
        }

        /// Deployment context length: the KV-cache depth the network was built with.
        dim_t contextLength() const noexcept
        {
            return static_cast<dim_t>( model_config_.getContextLength() );
        }

        /**
         * @brief SavedPosition: a conversation resumes only from the end of the previous prompt.
         *
         * Stated as a model property rather than left for a caller to discover through a
         * refused rewind, because the reason is architectural and permanent -- 48 of the 64
         * layers hold a recurrent state, and a lossy summary cannot be rolled back.
         */
        PromptPrefixReuse promptPrefixReuse() const noexcept
        {
            return PromptPrefixReuse::SavedPosition;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "QwenModel" << std::endl;
            oss << "  Device: " << this->getDeviceId().toString() << std::endl;
            oss << "  Context length: " << contextLength() << std::endl;
            oss << config_.toString();

            return oss.str();
        }

        dim_t maxSequenceLength() const noexcept override
        {
            return config_.getMaxSequenceLength();
        }

        dim_t vocabSize() const noexcept override
        {
            return config_.getVocabSize();
        }

        /**
         * @brief The network geometry an artifact's metadata declares.
         *
         * Public because loading the model is not the only way to drive it. The Phase 4
         * parity harness streams the 50 GiB artifact one layer at a time and never
         * constructs a QwenModel, but it must build its blocks from the SAME geometry a
         * real load would -- a second reading of these twenty fields would agree until one
         * of them changed, and then measure a different model than the one it is checking.
         */
        static QwenConfig configFromMetadata( const WeightsMetadata& metadata )
        {
            QwenConfig config(
                static_cast<dim_t>(metadata.embedding_dim),
                static_cast<dim_t>(metadata.num_layers) );

            config.withVocabularyLength( static_cast<dim_t>(metadata.vocab_size) )
                .withMaxSequenceLength( static_cast<dim_t>(metadata.max_seq_length) )
                .withNumHeads( static_cast<dim_t>(metadata.num_heads) )
                .withNumKVHeads( static_cast<dim_t>(metadata.num_kv_heads) )
                .withHeadDim( static_cast<dim_t>(metadata.head_dim) )
                .withAttentionOutputGate( metadata.attention_output_gate )
                .withHiddenDimension( static_cast<dim_t>(metadata.hidden_dim) )
                .withRMSNormEpsilon( metadata.norm_epsilon )
                .withRoPETheta( metadata.rope_theta )
                .withPartialRotaryFactor( metadata.partial_rotary_factor )
                .withFullAttentionInterval( static_cast<dim_t>(metadata.full_attention_interval) )
                .withTieWordEmbeddings( metadata.tie_word_embeddings )
                .withLinearNumKeyHeads( static_cast<dim_t>(metadata.linear_num_key_heads) )
                .withLinearNumValueHeads( static_cast<dim_t>(metadata.linear_num_value_heads) )
                .withLinearHeadDim( static_cast<dim_t>(metadata.linear_head_dim) )
                .withLinearConvKernelDim( static_cast<dim_t>(metadata.linear_conv_kernel_dim) );

            return config;
        }

    protected:

        void forgetCachedPrompt() noexcept override
        {
            live_tokens_.clear();
            saved_prompt_.clear();
            shared_prefix_.clear();
        }

        /// The tokens the state holds, and the prompt whose end the network saved, which moved into the state with it.
        void onSaveState( ModelState& state ) override
        {
            state.cached_tokens = live_tokens_;
            state.saved_prompt = std::move( saved_prompt_ );
            saved_prompt_.clear();
            state.shared_prefix = std::move( shared_prefix_ );
            shared_prefix_.clear();
        }

        void onRestoreState( const ModelState& state ) override
        {
            live_tokens_ = state.cached_tokens;
            saved_prompt_ = state.saved_prompt;
            shared_prefix_ = state.shared_prefix;
        }

        GenerateResult onGenerating(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop ) override
        {
            // The prompt must fit the deployment context (the KV-cache depth the network was
            // built with). Context management is the caller's concern; reject rather than
            // silently truncate.
            if ( prompt_tokens.size() > static_cast<std::size_t>( contextLength() ) )
            {
                throw std::invalid_argument( std::format(
                    "QwenModel::onGenerating: prompt length {} exceeds deployment context length {}",
                    prompt_tokens.size(), contextLength() ) );
            }

            std::unordered_set<std::int32_t> stop_ids;

            if ( params.stop_tokens.empty() )
                stop_ids = stopTokens();
            else
                for ( auto id : params.stop_tokens )
                    stop_ids.insert( static_cast<std::int32_t>( id ) );

            const std::int64_t seq_len = static_cast<std::int64_t>( prompt_tokens.size() );
            auto prefill_input = makeTokenTensor( prompt_tokens );

            // Prefix reuse continues from the state as the last generation left it when this prompt
            // extends every token that state holds -- the reply it generated included -- and otherwise
            // returns to the position saved at the end of the previous prompt when this prompt extends
            // that. The saved position is at the end of the prompt rather than of the reply: a chat
            // template that drops a reply's reasoning from the history makes the next prompt diverge
            // inside the reply. A prompt that parts before that, another conversation's, returns to the end of
            // the shared prefix kept (GenerateParams::shared_prefix) when it begins with it. Otherwise, or when the caller turns reuse off for a reply independent
            // of earlier calls, a full prefill from position 0, which zeroes the recurrent state and
            // starts the convolution windows cold, so nothing carries over from what ran before.
            const auto extends = [&]( const std::vector<std::int32_t>& prefix )
            {
                return params.reuse_kv_prefix && !prefix.empty() && prefix.size() < prompt_tokens.size()
                    && std::equal( prefix.begin(), prefix.end(), prompt_tokens.begin() );
            };

            std::int64_t skipped = 0;

            if ( extends( live_tokens_ ) )
                skipped = static_cast<std::int64_t>( live_tokens_.size() );
            else if ( extends( saved_prompt_ ) && this->getNetwork().rewindKvCache( static_cast<dim_t>( saved_prompt_.size() ) ) )
                skipped = static_cast<std::int64_t>( saved_prompt_.size() );
            else if ( extends( shared_prefix_ ) && this->getNetwork().rewindKvCache( static_cast<dim_t>( shared_prefix_.size() ) ) )
                skipped = static_cast<std::int64_t>( shared_prefix_.size() );

            // Cleared first, so a prefill that throws leaves no claim on the state it left.
            live_tokens_.clear();

            auto& logits = this->prefillPausing( prefill_input, skipped, plan_.prefillChunkRows(), params.pause,
                params.reuse_kv_prefix ? params.shared_prefix : 0 );

            if ( skipped > 0 )
                Logging::Logger::info( std::format(
                    "QwenModel: KV prefix reuse -- skipped {} of {} prompt tokens", skipped, seq_len ) );

            // Decode-ahead pipeline: the sampler runs on the network stream (ordered after
            // the forward that produced the logits) and writes the sampled token into
            // decode_token_device_ in place, so the NEXT forward is enqueued before the host
            // has read the token id back.
            this->enqueueSampleNext( logits, decode_token_device_, params.sampling );

            // Stream-ordered after the prefill and before the first decode step changes the state.
            this->getNetwork().savePosition();
            saved_prompt_.assign( prompt_tokens.begin(), prompt_tokens.end() );
            shared_prefix_ = this->keptSharedPrefix( prompt_tokens );
            live_tokens_.assign( prompt_tokens.begin(), prompt_tokens.end() );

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

                    return { GenerateStatus::ClientCancelled, skipped };
                }

                // Decode ahead only when another step could consume its logits: within the
                // per-call token budget, and with KV-cache room -- decode cannot write at a
                // position past the deployment context length.
                const bool more_steps_allowed = emitted + 1 < max_new;
                const bool cache_has_room = position < contextLength();

                TensorType* decode_logits = nullptr;

                if ( more_steps_allowed && cache_has_room )
                    decode_logits = &this->getNetwork().decode( decode_token_device_, position );

                const std::int32_t token = sampled ? *std::exchange( sampled, std::nullopt ) : this->awaitSampledToken();

                if ( decode_logits )
                {
                    // The ahead-decode advanced the state by this token, whatever it turns out to be.
                    live_tokens_.push_back( token );
                    ++position;
                }

                if ( stop_ids.contains( token ) )
                {
                    // The ahead-decode of the stop token may still be in flight.
                    this->getNetwork().synchronize();

                    return { GenerateStatus::Success, skipped };
                }

                on_token( token );
                ++emitted;

                if ( !decode_logits )
                {
                    // No ahead-decode was enqueued, so the stream drained at the await above.
                    // Token budget takes precedence over the context bound.
                    return { more_steps_allowed
                        ? GenerateStatus::ContextOverflow
                        : GenerateStatus::MaxNewTokensReached, skipped };
                }

                this->enqueueSampleNext( *decode_logits, decode_token_device_, params.sampling );
            }
        }

        void onTraining() override
        {
            throw std::runtime_error( "QwenModel::onTraining: Qwen is inference-only" );
        }

        std::int32_t eosToken() const noexcept override
        {
            return kEndOfTurnToken;
        }

        std::unordered_set<std::int32_t> stopTokens() const override
        {
            return { kEndOfTurnToken, kEndOfTextToken };
        }

    private:

        explicit QwenModel(
            std::unique_ptr<LanguageModelNetwork<TDeviceType, TPrecision>> network,
            const QwenConfig& config,
            const Deployment::Plan& plan,
            const WeightsMetadata& source_metadata,
            RuntimeMode runtime_mode )
            : ModelBase( std::move( network ), runtime_mode,
                source_metadata, plan.weightQuantization() )
            , config_( config )
            , model_config_( plan.modelConfig<QwenModelConfig>() )
            , plan_( plan )
            , decode_token_device_( this->getDeviceId(), shape_t{ 1, 1 } )
        {
            // Every load path builds the model here; a network built directly stays off (DecodeGraph.md 4.6).
            this->setDecodeReplay( true );
        }

        // Architecture config (from checkpoint metadata): the trained network geometry.
        QwenConfig config_;

        // Deployment config this model was loaded with. The deployment context length is the
        // KV-cache depth the network was BUILT with -- it may be far below the architectural
        // max, and the prompt check and decode loop bound against THIS.
        QwenModelConfig model_config_;

        // The plan this model executed; reported, never re-derived.
        Deployment::Plan plan_;

        // Device decode-input buffer: the sampler writes the next token here in place, and
        // decode() reads it directly -- no host staging round-trip.
        TokenIndexType decode_token_device_;

        // The prompt whose end the network saved (savePosition): the prefix the next generation may resume from.
        std::vector<std::int32_t> saved_prompt_;

        // The first tokens of a prompt whose state the network saved for other prompts that begin with them too
        // (GenerateParams::shared_prefix): where another conversation resumes.
        std::vector<std::int32_t> shared_prefix_;

        // Every token the state has advanced by since its prefill: the prompt, and each token decoded after it.
        std::vector<std::int32_t> live_tokens_;

        // Qwen 3.8 instruct stop tokens, read from the checkpoint's own tokenizer_config and
        // generation_config: <|im_end|> is the conversational EOS and <|endoftext|> the
        // document terminator; generation_config lists both as eos_token_id. These are the
        // MODEL defaults -- a harness that owns the tokenizer may override the stop set per
        // call via GenerateParams::stop_tokens.
        static constexpr std::int32_t kEndOfTurnToken = 248046;  // <|im_end|>
        static constexpr std::int32_t kEndOfTextToken = 248044;  // <|endoftext|>

        /**
         * @brief Resolve a deployment's weight setting to one of this family's two plans.
         *
         * Qwen has its own dispatcher rather than using the shared `dispatchWeightQuantization`
         * for the reason `Qwen.PrecisionPlan.ixx` gives for its own lift: the shared one yields
         * a UNIFORM policy, and Section 5's allocation is a per-role plan whose roles include
         * two this family invented. Routing Qwen through it would either widen a shared table
         * with a family's types or silently build the wrong body.
         *
         * Three plans are reachable, and the third is a measurement rather than a deployment.
         * Uniform FP4 is not "Qwen at lower precision" in any sense the chassis is designed
         * around -- it spends 4.125 bits everywhere, 12.31 GiB of weights, and does not fit
         * the 12 GiB target card. It exists because Section 5's exit criterion is a RATIO:
         * the 2.82-bit allocation has to be measured against a near-lossless build of the
         * same weights on the same corpus, and that oracle is what the 16 GiB card is for
         * (Qwen3.8.md, "The 16 GiB oracle"). It loads from the reference BF16 blob and
         * quantizes on the way in, so no artifact needs to carry it.
         *
         * Uniform FP8 stays refused. Nothing measures against it and it fits no card here.
         *
         * A plan builds wherever every Linear it names exists on this device at this precision (`OperationSupported`),
         * as the shared dispatch builds a format, and is refused by name otherwise.
         */
        template<typename TResult, typename TAction>
        static TResult dispatchQwenWeightPlan(
            WeightQuantization weight_quantization,
            std::string_view caller,
            TAction&& action )
        {
            switch ( weight_quantization )
            {
                case WeightQuantization::None:
                    return action.template operator()<QwenReferencePrecisionPlan>();

                case WeightQuantization::FP4:
                    return planIfSupported<QwenOraclePrecisionPlan, TResult>( "the FP4 oracle", caller, action );

                case WeightQuantization::Plan:
                    return planIfSupported<QwenPrecisionPlan, TResult>( "the Section 5 allocation", caller, action );

                case WeightQuantization::Fp4Codebook3:
                    return planIfSupported<QwenFp4Codebook3PrecisionPlan, TResult>( "the fp4-cb3 allocation", caller, action );

                case WeightQuantization::Q4_0:
                    throw std::runtime_error( std::format(
                        "{}: Q4_0 is not available for Qwen models", caller ) );

                default:
                    throw std::runtime_error( std::format(
                        "{}: this chassis loads Qwen at reference precision, under its own "
                        "per-role plan, or at uniform FP4 as the Section 5 oracle. A uniform "
                        "FP8 body is a different allocation than Section 5's, nothing measures "
                        "against it, and no artifact carries it", caller ) );
            }
        }

        /// Whether every Linear a plan names has its operation on this device at this precision.
        template<typename TPlan>
        static constexpr bool kPlanSupported =
            OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::QkvProjection>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::OutputProjection>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::FeedForwardGateUp>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::FeedForwardDown>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::DeltaNetQueryKey>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::DeltaNetValueGateOutput>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::DeltaNetGating>
            && OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, typename TPlan::LanguageModelHead>;

        template<typename TPlan, typename TResult, typename TAction>
        static TResult planIfSupported( std::string_view plan_name, std::string_view caller, TAction& action )
        {
            if constexpr ( kPlanSupported<TPlan> )
            {
                return action.template operator()<TPlan>();
            }
            else
            {
                throw std::runtime_error( std::format(
                    "{}: {} needs a Linear operation that {} does not have at {} compute precision",
                    caller, plan_name, deviceTypeToString( TDeviceType ), tensorDataTypeToString( TPrecision ) ) );
            }
        }

        /**
         * @brief The one runtime-to-compile-time bridge for planning, loading and the footprint.
         *
         * Every cache-holding layer here attends the full context -- the 48 DeltaNet layers hold none -- so the
         * request's KV setting is every cached layer's. Every entry point reaches the identical instantiation
         * through here, or a plan would price a network the load does not build.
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
                    return dispatchQwenWeightPlan<TResult>( weight_quantization, caller,
                        [&]<typename TWeightPlan>() -> TResult
                        {
                            return action.template operator()<TWeightPlan, TKvCachePolicy>();
                        } );
                } );
        }

        /**
         * @brief The planning path, once the weight plan and the KV policy are types.
         */
        template<typename TWeightPlan, KvCachePolicy TKvCachePolicy>
        static std::expected<Deployment::Plan, DeviceShortfall> planImpl(
            const std::filesystem::path& path,
            const Deployment::Request& request,
            DeviceId device_id )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            const QwenConfig network_config = configFromMetadata( metadata );

            validateArtifact( "QwenModel::planDeployment", path, reader, request.getWeightQuantization(),
                request.isContextLengthAutomatic() ? 0 : request.getContextLength(), network_config );

            // Construction commits no device memory, but it creates the execution context, which holds some;
            // the reading is taken after it, as the load's build will find the device (Deployment.md 9).
            const QwenTransformer<TDeviceType, TPrecision, TWeightPlan, TKvCachePolicy> network(
                metadata.model_name, network_config, device_id );

            return planOnDevice( network, request, DeviceReading::take( device_id ),
                network_config.getMaxSequenceLength(), metadata, reader.getWeightQuantization() );
        }

        /**
         * @brief The load path, once the weight plan and the KV policy are types.
         */
        template<typename TWeightPlan, KvCachePolicy TKvCachePolicy>
        static std::unique_ptr<QwenModel<TDeviceType, TPrecision>> loadImpl(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            using ConcreteTransformerType =
                QwenTransformer<TDeviceType, TPrecision, TWeightPlan, TKvCachePolicy>;

            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            plan.requirePricedFor( "QwenModel::load", Core::utf8FromPath( path ), metadata, reader.getWeightQuantization() );

            const QwenConfig network_config = configFromMetadata( metadata );

            validateArtifact( "QwenModel::load", path, reader, plan.weightQuantization(),
                plan.contextLength(), network_config );

            auto network = std::make_unique<ConcreteTransformerType>(
                metadata.model_name, network_config, plan.device() );

            network->build( plan.buildContext() );

            Logging::Logger::info( network->toString() );

            network->loadParameters( reader );

            return std::unique_ptr<QwenModel<TDeviceType, TPrecision>>(
                new QwenModel<TDeviceType, TPrecision>(
                    std::move( network ), network_config,
                    plan, metadata, RuntimeMode::Inference ) );
        }

        /**
         * @brief The footprint sibling: the same prologue, stopping before build().
         *
         * Everything above `network->build()` is shared with the load path deliberately -- the
         * artifact check, the geometry and the context-length validation must be the ones a
         * real load would apply, or the reported figure describes a model that would not load.
         */
        template<typename TWeightPlan, KvCachePolicy TKvCachePolicy>
        static DeploymentFootprint deploymentFootprintImpl(
            const std::filesystem::path& path,
            const QwenModelConfig& model_config,
            DeviceId device_id )
        {
            using ConcreteTransformerType =
                QwenTransformer<TDeviceType, TPrecision, TWeightPlan, TKvCachePolicy>;

            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            const QwenConfig network_config = configFromMetadata( metadata );

            validateArtifact( "QwenModel::getDeploymentFootprint", path, reader,
                model_config.getWeightQuantization(), model_config.getContextLength(), network_config );

            // Construction commits no device memory -- that is the whole premise. The graph
            // exists, correctly shaped, and is then asked rather than built.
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

        static void validateRequest(
            std::string_view caller,
            const QwenModelConfig& model_config,
            DeviceId device_id )
        {
            validateDeployment( caller, device_id );

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument(
                    std::format( "{}: context_length must be greater than zero", caller ) );
            }
        }

        static void validateDeployment(
            std::string_view caller,
            DeviceId device_id )
        {
            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format(
                    "{}: device type mismatch: expected {}, got {}",
                    caller,
                    deviceTypeToString( TDeviceType ),
                    deviceTypeToString( device_id.type ) ) );
            }
        }

        /**
         * @brief Checks that must hold for both the load and the footprint path.
         *
         * The geometry check is the one that matters here: a Qwen artifact whose metadata
         * predates the Qwen fields parses as all-zero, and a zeroed interleave would build a
         * stack of the wrong block kinds. Caught against the artifact rather than left to
         * surface as a missing-tensor error 40 layers in.
         *
         * @param context_length The fixed context length, or zero when the planner chooses it.
         */
        static void validateArtifact(
            std::string_view caller,
            const std::filesystem::path& path,
            const WeightsReader& reader,
            WeightQuantization weight_quantization,
            dim_t context_length,
            const QwenConfig& network_config )
        {
            // This family is the one that most needs the derivable-format asymmetry: the
            // Phase 5 FP4 oracle is uniform PerGroupFp4 over the reference blob, and refusing
            // it would put that behind a repack reproducing what the load does anyway.
            requireStoredQuantizationMatches(
                caller, Core::utf8FromPath( path ), reader.getWeightQuantization(), weight_quantization );

            const auto& metadata = reader.getWeightsMetadata();

            if ( metadata.full_attention_interval == 0 )
            {
                throw std::runtime_error( std::format(
                    "{}: artifact '{}' carries no full_attention_interval -- it was written "
                    "before the converter emitted the Qwen geometry, and the mixer interleave "
                    "cannot be guessed", caller, Core::utf8FromPath( path ) ) );
            }

            if ( context_length > network_config.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format(
                    "{}: context_length {} exceeds trained max_seq_len {}",
                    caller, context_length, network_config.getMaxSequenceLength() ) );
            }
        }

        TokenIndexType makeTokenTensor( std::span<const std::int32_t> token_ids ) const
        {
            shape_t shape = { 1, static_cast<std::int64_t>( token_ids.size() ) };
            TokenIndexType device_tensor( this->getDeviceId(), shape );

            Tensor<dtype_t::INT32, CpuMemoryResource> cpu_tensor( Device::Cpu(), shape );

            std::memcpy( cpu_tensor.data(), token_ids.data(), token_ids.size() * sizeof( std::int32_t ) );

            copy( cpu_tensor, device_tensor );

            return device_tensor;
        }

    };
}
