/**
 * @file Qwen4Model.ixx
 * @brief Qwen 4 inference model: plans and loads a Qwen4Transformer from a weights file and runs its generation loop.
 *
 * Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase C step 7.
 */

export module Dnn.Models.Qwen4Model;

import std;
import Core.FilePath;
import Dnn.Models.Qwen4ModelConfig;
import Dnn.LanguageModel;
import Dnn.LanguageModelConfig;
import Dnn.LanguageModelNetwork;
import Dnn.Component;
import Deployment.DeviceReading;
import Deployment.DeviceReadings;
import Deployment.Request;
import Deployment.Plan;
import Deployment.PlanMerit;
import Deployment.Plans;
import Deployment.Refusal;
import Deployment.RefusedError;
import Deployment.DeploymentPlanner;
import Deployment.SpeculativeDecode;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;
import Dnn.Models.QuantizationDispatch;
import Dnn.Models.Qwen4ImagePreparation;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.RuntimeMode;
import Dnn.Components.Qwen4Transformer;
import Dnn.Components.Qwen4Config;
import Dnn.Components.Qwen4VisionTowerConfig;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.SamplingParams;
import Dnn.GenerateParams;
import Dnn.GenerateStatus;
import Dnn.GenerateResult;
import Dnn.GenerationPause;
import Dnn.ModelState;
import Dnn.PromptPrefixReuse;
import Dnn.DecodedImage;
import Dnn.ImageWeightsPlacement;
import Dnn.PreparedImage;
import Dnn.PlacedImage;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.CpuMemoryResource;
import Compute.OperationTraits;
import Compute.PinnableHostMemoryInfo;
import Compute.IExecutionContext;
import Serialization.WeightsReader;
import Serialization.PackageFiles;
import Logging.Logger;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    /**
     * @brief Qwen 4 inference model. Construction is only through load().
     *
     * Where the n-gram tables are held is read from the package, not requested: on the device when the weights carry
     * them, each in its own file beside the weights when they do not (the converter's --ngram-table-files). A table in a
     * file is read a few rows a token, so a 35B-A3B's 19 GiB table never takes device memory.
     *
     * The routed experts load at the activation precision or as Q4_0. Q4_0 experts are split on CUDA: the plan holds as
     * many in device memory as the memory its context left fits, and the rest in pinned host memory, which the device
     * reads in place (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F step 1). Which ones is read from expert_ranking.safetensors beside
     * the weights when it is there, and is otherwise the lowest-numbered; it changes the decode rate, never a reply.
     * As a generation decodes, the experts it uses most move onto the device in exchange for ones it uses less.
     *
     * The KV cache holds BF16, or FP8 codes with a scale a row when the request asks for it (KvCacheCompression::FP8),
     * at half the memory; the indexer's keys stay at the activation precision (Dnn/Models/Qwen4/Qwen4-MoE.md 9.9).
     *
     * A generation reuses the prompt prefix the last one left, as Qwen 3.8's does: from the state as it stands when
     * the prompt extends every token it holds, or from the position saved at the end of the last prompt or of the prefix
     * it shares with others (GenerateParams::shared_prefix).
     *
     * With the checkpoint's draft head (Deployment::Request::withSpeculativeDecode, Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7) a
     * reply is written several tokens a pass: the head proposes tokens for as long as it is sure of them, one pass checks
     * them, and the ones the model would have chosen itself stay. The reply is drawn from the model's own distribution.
     *
     * With the checkpoint's vision tower (Deployment::Request::withImageWeights, Dnn/Models/Qwen4/Qwen4-MoE.md 2.1) a prompt may
     * hold pictures: GenerateParams::images, each prepared by prepareImage() and given a run of image tokens in the prompt. A
     * prefix is reused only up to a picture the state does not hold.
     *
     * Thread safety: not thread-safe; external synchronization required if shared.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Qwen4Model : public LanguageModel<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using ModelBase = LanguageModel<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<dtype_t::INT32, MR>;

        Qwen4Model( const Qwen4Model& ) = delete;
        Qwen4Model& operator=( const Qwen4Model& ) = delete;
        Qwen4Model( Qwen4Model&& ) = default;
        Qwen4Model& operator=( Qwen4Model&& ) = default;

        ~Qwen4Model() = default;

        /// Whether a model of this family reads images on this device, at this precision, with image weights of this architecture.
        [[nodiscard]] static constexpr bool readsImageWeights( std::string_view image_architecture ) noexcept
        {
            return Qwen4Transformer<TDeviceType, TPrecision>::kImagesRun
                && image_architecture == Qwen4VisionTowerConfig::kArchitecture;
        }

        [[nodiscard]] bool readsImages() const noexcept override
        {
            return plan_.imageWeights().has_value();
        }

        [[nodiscard]] PreparedImage prepareImage( const DecodedImage& image ) const override
        {
            if ( !readsImages() )
                throw std::logic_error( "Qwen4Model::prepareImage: the model was loaded for text alone" );

            return Qwen4::prepareImage( image, plan_.largestImageTokens() );
        }

        /**
         * @brief Decide how this package would run on the devices the request allows, allocating nothing.
         *
         * Reads the weights' header and, for each allowed device, constructs the graph there, takes one reading and
         * plans against it (Specifications/Deployment/Deployment.md). Nothing fitting is an answer, not an error.
         *
         * @throws std::invalid_argument on a device type mismatch, a speculative decode or images this device does not
         *                               run, or a context length past the trained maximum.
         * @throws std::runtime_error    on an unreadable package, settings this network does not build, or a weight
         *                               or KV-cache setting this model does not carry.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const Deployment::Request& requested )
        {
            return planDeployment( path, PackageFiles::besideWeights( path ), requested );
        }

        /**
         * @brief Plan a package whose other files are not beside its weights, as the model store keeps them.
         *
         * @param path      The weights.
         * @param files     The package's n-gram tables and expert ranking, found by name.
         * @param requested The deployment asked for.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const PackageFiles& files,
            const Deployment::Request& requested )
        {
            DeviceReadings readings;

            return planDeployment( path, files, requested, readings );
        }

        /**
         * @brief Plan against the readings given: free memory as it is now for a device they do not hold.
         *
         * @param path      The weights.
         * @param files     The package's n-gram tables and expert ranking, found by name.
         * @param requested The deployment asked for.
         * @param readings  The devices' readings, shared by plans that are compared with each other.
         */
        static std::expected<Deployment::Plans, Deployment::Refusal> planDeployment(
            const std::filesystem::path& path,
            const PackageFiles& files,
            const Deployment::Request& requested,
            DeviceReadings& readings )
        {
            const Deployment::Request request =
                requested.resolveWeightQuantization( WeightsReader( path ).getWeightQuantization() );

            return planOnAllowedDevices( request, TDeviceType, [&]( DeviceId device )
                {
                    return dispatchChassis<std::expected<Deployment::Plan, DeviceShortfall>>( path, files,
                        request.getWeightQuantization(), request.getKvCacheCompression(), "Qwen4Model::planDeployment",
                        [&]<typename TNetwork>()
                        {
                            return planImpl<TNetwork>( path, request, device, readings );
                        } );
                } );
        }

        /**
         * @brief Load exactly this plan: its device, context length and prefill chunk, decided nowhere else.
         *
         * @throws std::invalid_argument when the package is not the one the plan was priced for.
         * @throws std::runtime_error    on load failure, including an allocation that free memory no longer covers.
         */
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Plan& plan )
        {
            return load( path, PackageFiles::besideWeights( path ), plan );
        }

        /**
         * @brief Load exactly this plan, from a package whose other files are not beside its weights.
         *
         * @param path  The weights.
         * @param files The package's n-gram tables and expert ranking, found by name.
         * @param plan  The plan to load.
         */
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const PackageFiles& files,
            const Deployment::Plan& plan )
        {
            validateDeviceType( "Qwen4Model::load", plan.device() );

            return dispatchChassis<std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>>>( path, files,
                plan.weightQuantization(), plan.kvCacheCompression(), "Qwen4Model::load",
                [&]<typename TNetwork>()
                {
                    return loadImpl<TNetwork>( path, files, plan );
                } );
        }

        /**
         * @brief Plan the request and load its best plan.
         *
         * @throws Deployment::RefusedError when nothing fits, carrying the refusal.
         */
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Deployment::Request& request )
        {
            return load( path, PackageFiles::besideWeights( path ), request );
        }

        /**
         * @brief Plan the request and load its best plan, from a package whose other files are not beside its weights.
         *
         * @param path    The weights.
         * @param files   The package's n-gram tables and expert ranking, found by name.
         * @param request The deployment asked for.
         * @throws Deployment::RefusedError when nothing fits, carrying the refusal.
         */
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const PackageFiles& files,
            const Deployment::Request& request )
        {
            const auto planned = planDeployment( path, files, request );

            if ( !planned )
            {
                throw Deployment::RefusedError( "Qwen4Model::load", planned.error() );
            }

            return load( path, files, planned->best() );
        }

        /**
         * @brief Load at a fixed context length on one device: the request every value of which is fixed.
         *
         * @throws std::invalid_argument  on a device type mismatch or a zero context length.
         * @throws Deployment::RefusedError when the context length does not fit the device.
         */
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> load(
            const std::filesystem::path& path,
            const Qwen4ModelConfig& model_config,
            DeviceId device_id = DeviceId{ TDeviceType, 0 } )
        {
            validateDeviceType( "Qwen4Model::load", device_id );

            if ( model_config.getContextLength() == 0 )
            {
                throw std::invalid_argument( "Qwen4Model::load: context_length must be greater than zero" );
            }

            return load( path, Deployment::Request::fromModelConfig( model_config ).withAllowedDevices( device_id ) );
        }

        /// The plan this model was loaded with: what it runs, not a second derivation of it.
        const Deployment::Plan& getDeploymentPlan() const noexcept
        {
            return plan_;
        }

        /// The network's geometry, read from the weights' settings.
        const Qwen4Config& getNetworkConfig() const noexcept
        {
            return config_;
        }

        /// Deployment context length: the KV-cache depth the network was built with.
        dim_t contextLength() const noexcept
        {
            return plan_.contextLength();
        }

        /**
         * @brief SavedPosition: a conversation resumes only from the end of the previous prompt, or of the shared prefix.
         *
         * Thirty of its forty layers are linear attention, whose recurrent state is a lossy summary that cannot be rolled
         * back to an arbitrary token, so only a position the network saved can be returned to.
         */
        PromptPrefixReuse promptPrefixReuse() const noexcept
        {
            return PromptPrefixReuse::SavedPosition;
        }

        /// Whether the n-gram tables are read from their files rather than held on the device.
        bool readsNgramTablesFromFiles() const noexcept
        {
            return tables_in_files_;
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "Qwen4Model" << std::endl;
            oss << "  Device: " << this->getDeviceId().toString() << std::endl;
            oss << "  Context length: " << contextLength() << std::endl;
            oss << "  N-gram tables: " << ( tables_in_files_ ? "in their files" : "on the device" ) << std::endl;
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
         * @brief Where the package holds its n-gram tables: on the device when the weights carry every table, in files
         * of their own when they carry none and the package has every file.
         *
         * @param path   The weights, named in a refusal.
         * @param files  The package's files, found by name.
         * @param reader The weights' reader.
         * @param config The network's configuration, which names the layers with a table.
         *
         * @throws std::runtime_error on a package that holds some tables in the weights and not others, or is missing a
         *         table file.
         */
        static EmbeddingTableResidency tableResidency( const std::filesystem::path& path, const PackageFiles& files,
            const WeightsReader& reader, const Qwen4Config& config )
        {
            std::size_t in_weights = 0;
            std::vector<std::string> missing_files;

            for ( const dim_t layer : config.getPerLayerEmbeddingLayers() )
            {
                if ( reader.hasTensor( std::format( "tf_layer_{}.ple.ngram.weight", layer ) ) )
                {
                    ++in_weights;
                }
                else if ( !files.has( NetworkFor<Q4_0, EmbeddingTableResidency::File>::ngramTableFileName( layer ) ) )
                {
                    missing_files.push_back( NetworkFor<Q4_0, EmbeddingTableResidency::File>::ngramTableFileName( layer ) );
                }
            }

            const std::size_t layers = config.getPerLayerEmbeddingLayers().size();

            if ( in_weights == layers )
                return EmbeddingTableResidency::Device;

            if ( in_weights == 0 && missing_files.empty() )
                return EmbeddingTableResidency::File;

            if ( in_weights > 0 )
            {
                throw std::runtime_error( std::format(
                    "Qwen4Model: '{}' holds {} of its {} n-gram tables; a package holds all of them or none",
                    Core::utf8FromPath( path ), in_weights, layers ) );
            }

            throw std::runtime_error( std::format( "Qwen4Model: '{}' has no n-gram table '{}' in {}",
                Core::utf8FromPath( path ), missing_files.front(), files.describe() ) );
        }

    protected:

        void forgetCachedPrompt() noexcept override
        {
            live_tokens_.clear();
            saved_prompt_.clear();
            shared_prefix_.clear();
            cached_images_.clear();
        }

        /// A picture's tokens attend the tokens before them, as text's do.
        [[nodiscard]] bool imagesMayBeCut() const noexcept override
        {
            return true;
        }

        /// The tokens the state holds, and the prompt whose end the network saved, which moved into the state with it.
        void onSaveState( ModelState& state ) override
        {
            state.cached_tokens = live_tokens_;
            state.cached_images = cached_images_;
            state.saved_prompt = std::move( saved_prompt_ );
            saved_prompt_.clear();
            state.shared_prefix = std::move( shared_prefix_ );
            shared_prefix_.clear();
        }

        void onRestoreState( const ModelState& state ) override
        {
            live_tokens_ = state.cached_tokens;
            cached_images_ = state.cached_images;
            saved_prompt_ = state.saved_prompt;
            shared_prefix_ = state.shared_prefix;
        }

        GenerateResult onGenerating(
            std::span<const std::int32_t> prompt_tokens,
            const std::function<void( std::int32_t )>& on_token,
            const GenerateParams& params,
            std::stop_token stop ) override
        {
            if ( prompt_tokens.empty() )
            {
                throw std::invalid_argument( "Qwen4Model::onGenerating: the prompt is empty" );
            }

            if ( prompt_tokens.size() > static_cast<std::size_t>( contextLength() ) )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4Model::onGenerating: prompt length {} exceeds deployment context length {}",
                    prompt_tokens.size(), contextLength() ) );
            }

            std::unordered_set<std::int32_t> stop_ids;

            if ( params.stop_tokens.empty() )
                stop_ids = stopTokens();
            else
                for ( auto id : params.stop_tokens )
                    stop_ids.insert( static_cast<std::int32_t>( id ) );

            const std::vector<PlacedImage> images = placeImages( prompt_tokens, kImageToken, params.images );

            const auto seq_len = static_cast<std::int64_t>( prompt_tokens.size() );
            const auto prefill_input = makeTokenTensor( prompt_tokens );

            // Prefix reuse continues from the state as the last generation left it when this prompt extends every
            // token it holds, the reply included, and otherwise returns to the position saved at the end of the last
            // prompt when this prompt extends that: a template that drops a reply's reasoning from the history makes
            // the next prompt part inside the reply. Another conversation's prompt returns to the end of the shared
            // prefix kept (GenerateParams::shared_prefix). Otherwise, or with reuse off, a prefill from position 0, which
            // starts every carried state anew: the KV caches, the DeltaNet states, the convolution windows, the n-gram
            // history and the indexers' keys. Every picture's tokens are alike, so the pictures are compared too.
            const auto extends = [&]( const std::vector<std::int32_t>& prefix )
            {
                return params.reuse_kv_prefix && !prefix.empty() && prefix.size() < prompt_tokens.size()
                    && std::equal( prefix.begin(), prefix.end(), prompt_tokens.begin() )
                    && sharedWithImages( std::ssize( prefix ), images, cached_images_ ) == std::ssize( prefix );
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
                params.reuse_kv_prefix ? params.shared_prefix : 0, images );

            if ( skipped > 0 )
            {
                Logging::Logger::info( std::format(
                    "Qwen4Model: KV prefix reuse -- skipped {} of {} prompt tokens", skipped, seq_len ) );
            }

            // Decode ahead: the sampler writes the next token into decode_token_device_ in place, so the next step is
            // enqueued before the host has read the token back. A drafted reply reads its first token from slot 0 of
            // its round. Either is enqueued before the save, so the reply begins without waiting for the copy.
            auto first_token = plan_.speculativeDecode()
                ? draft_tokens_device_.view( shape_t{ 1, 1 }, 0 )
                : decode_token_device_.view( shape_t{ 1, 1 }, 0 );

            this->enqueueSampleNext( logits, first_token, params.sampling );

            // Ordered on the stream after the prefill and before the first decode step changes the state.
            this->getNetwork().savePosition();
            saved_prompt_.assign( prompt_tokens.begin(), prompt_tokens.end() );
            shared_prefix_ = this->keptSharedPrefix( prompt_tokens );
            live_tokens_.assign( prompt_tokens.begin(), prompt_tokens.end() );
            cached_images_ = images;

            if ( plan_.speculativeDecode() )
                return { generateWithDraft( static_cast<dim_t>( seq_len ), stop_ids, on_token, params, stop ), skipped };

            dim_t position = static_cast<dim_t>( seq_len );
            int emitted = 0;
            const int max_new = params.max_new_tokens.value_or( static_cast<int>( contextLength() ) );

            // The token a pause point read back, which the step takes in place of the await.
            std::optional<std::int32_t> sampled;

            while ( true )
            {
                if ( params.pause && params.pause->asked() )
                    sampled = this->giveWayBeforeDecode( *params.pause, decode_token_device_ );

                if ( stop.stop_requested() )
                {
                    this->getNetwork().synchronize();

                    return { GenerateStatus::ClientCancelled, skipped };
                }

                const bool more_steps_allowed = emitted + 1 < max_new;
                const bool cache_has_room = position < contextLength();

                TensorType* decode_logits = nullptr;

                if ( more_steps_allowed && cache_has_room )
                {
                    // Between two steps, so the experts the reply uses move onto the device as it goes.
                    tradeExpertsAfter( 1 );

                    decode_logits = &this->getNetwork().decode( decode_token_device_, position );
                }

                const std::int32_t token = sampled ? *std::exchange( sampled, std::nullopt ) : this->awaitSampledToken();

                if ( decode_logits )
                {
                    // The ahead decode advanced the state by this token, whatever it turns out to be.
                    live_tokens_.push_back( token );
                    ++position;
                }

                if ( stop_ids.contains( token ) )
                {
                    this->getNetwork().synchronize();

                    return { GenerateStatus::Success, skipped };
                }

                on_token( token );
                ++emitted;

                if ( !decode_logits )
                {
                    return { more_steps_allowed ? GenerateStatus::ContextOverflow : GenerateStatus::MaxNewTokensReached, skipped };
                }

                this->enqueueSampleNext( *decode_logits, decode_token_device_, params.sampling );
            }
        }

        /**
         * @brief Generation with the draft head (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7): each round the head proposes tokens
         *        after the one at `position` until it is unsure of one, one decodeTokens() checks them, and the round keeps
         *        the drafts the model agrees with and the model's own token after them.
         *
         * GemmaModel's loop and acceptance rule (Gemma4Mtp.md 4.4), with a draft whose length the head decides: the model
         * chooses at every checked row with the caller's sampling, and a draft stays while it is the token chosen, so
         * sampled output is distributed as it is without the head. A round the head is unsure of from the start is one
         * token's decode. The carried states hold exactly the tokens kept, which live_tokens_ records.
         * The first token is already enqueued into slot 0 (enqueueSampleNext).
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

            auto first = draft_tokens_device_.view( shape_t{ 1, 1 }, 0 );

            // The token at `position`: chosen, not yet in the carried states.
            std::int32_t pending = this->awaitSampledToken();
            dim_t position = prompt_length;
            int emitted = 0;
            dim_t untraded = 0;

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
                // The token at `position` is in slot 0, which another conversation's rounds write; what the head continues
                // from is in the network's saved state.
                if ( params.pause && params.pause->asked() )
                    this->giveWay( *params.pause, [&] { this->putToken( pending, first ); } );

                if ( stop.stop_requested() )
                {
                    context->synchronize();

                    return GenerateStatus::ClientCancelled;
                }

                if ( position >= contextLength() )
                {
                    context->synchronize();

                    return GenerateStatus::ContextOverflow;
                }

                // Never a draft past the context or past the tokens asked for.
                const dim_t most = std::min<dim_t>( { draft, contextLength() - 1 - position, static_cast<dim_t>( max_new - emitted ) - 1 } );
                dim_t drafted = 0;

                // For the last round's tokens; its host time is the device's to draft in.
                const auto trade = [&] { tradeExpertsAfter( std::exchange( untraded, 0 ) ); };

                if ( most > 0 )
                {
                    auto slots = draft_tokens_device_.view( shape_t{ 1, most + 1 }, 0 );

                    std::vector<std::int32_t> conversation( live_tokens_.end() - std::min( std::ssize( live_tokens_ ), kDraftsLookBack ), live_tokens_.end() );
                    conversation.push_back( pending );

                    drafted = network.draftTokensWhileSure( slots, position, kSureToKeep, kSureToGoOn, conversation, trade );
                }
                else
                {
                    trade();
                }

                const dim_t rows = drafted + 1;
                auto checked = draft_tokens_device_.view( shape_t{ 1, rows }, 0 );
                const TensorType& logits = network.decodeTokens( checked, position );

                // Writes the model's token after the last one kept into slot 0, for the next round.
                this->enqueueSpeculativeRound( logits, checked, rows, sampling );

                const std::span<const std::int32_t> kept = this->awaitSpeculativeRound();
                const dim_t accepted = static_cast<dim_t>( kept.size() ) - 1;

                live_tokens_.push_back( pending );
                live_tokens_.insert( live_tokens_.end(), kept.begin(), kept.begin() + accepted );
                position += accepted + 1;

                if ( accepted < drafted && !network.rewindKvCache( position ) )
                {
                    throw std::logic_error( std::format(
                        "Qwen4Model::generate: the network refused to drop {} drafted tokens", drafted - accepted ) );
                }

                pending = kept[ accepted ];

                bool more = true;

                for ( dim_t i = 0; more && i < accepted; ++i )
                    more = emit( kept[ i ] );

                if ( !more || !emit( pending ) )
                    return ended;

                untraded = accepted + 1;
            }
        }

        void onTraining() override
        {
            throw std::runtime_error( "Qwen4Model::onTraining: Qwen 4 is inference-only" );
        }

        std::int32_t eosToken() const noexcept override
        {
            return kEndOfTurnToken;
        }

        std::unordered_set<std::int32_t> stopTokens() const override
        {
            return { kEndOfTurnToken, kEndOfTextToken };
        }

        // A reduced test vocabulary has none of the markers.
        std::vector<std::int32_t> suppressedTokens() const override
        {
            std::vector<std::int32_t> tokens;

            for ( const std::int32_t token : kVisionMarkerTokens )
            {
                if ( token < vocabSize() )
                    tokens.push_back( token );
            }

            return tokens;
        }

    private:

        Qwen4Model(
            std::unique_ptr<LanguageModelNetwork<TDeviceType, TPrecision>> network,
            const Qwen4Config& config,
            const Deployment::Plan& plan,
            const WeightsMetadata& source_metadata,
            bool tables_in_files )
            : ModelBase( std::move( network ), RuntimeMode::Inference, source_metadata, plan.weightQuantization() )
            , config_( config )
            , plan_( plan )
            , tables_in_files_( tables_in_files )
            , decode_token_device_( this->getDeviceId(), shape_t{ 1, 1 } )
            , draft_tokens_device_( this->getDeviceId(),
                shape_t{ 1, plan.speculativeDecode() ? plan.speculativeDecode()->draft_tokens + 1 : 1 } )
        {
            // Every load path builds the model here; a network built directly stays off (DecodeGraph.md 4.6).
            this->setDecodeReplay( true );
        }

        Qwen4Config config_;
        Deployment::Plan plan_;
        bool tables_in_files_{ false };

        // The sampler writes the next token here and decode() reads it, with no host round trip.
        TokenIndexType decode_token_device_;

        // A round's tokens with a draft head: the one the round starts at, then the drafts after it.
        TokenIndexType draft_tokens_device_;

        // How sure the head is of a draft for its last token to be checked, and for another to be drafted: the best of the
        // rules priced on recorded replies (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7). The rate is flat for a tenth around each.
        static constexpr float kSureToKeep = 0.4f;
        static constexpr float kSureToGoOn = 0.8f;

        // The last tokens a draft is given of the conversation it goes on from.
        static constexpr std::ptrdiff_t kDraftsLookBack = 63;

        // Moves a split bank's experts as tokens are decoded (Qwen4Transformer::tradeExperts), empty when every expert is on
        // the device. The placement carries from one generation to the next.
        std::function<void( dim_t )> trade_experts_;

        /// Count @p tokens decoded, and move experts in the background; between two passes.
        void tradeExpertsAfter( dim_t tokens )
        {
            if ( trade_experts_ )
                trade_experts_( tokens );
        }

        // The prompt whose end the network saved (savePosition): the prefix the next generation may resume from.
        std::vector<std::int32_t> saved_prompt_;

        // The first tokens of a prompt whose state the network saved for other prompts that begin with them too
        // (GenerateParams::shared_prefix): where another conversation resumes.
        std::vector<std::int32_t> shared_prefix_;

        // Every token the state has advanced by since its prefill: the prompt, and each token decoded after it.
        std::vector<std::int32_t> live_tokens_;

        // The pictures of the last prompt, whose beginning is any prefix above, in position order.
        std::vector<PlacedImage> cached_images_;

        // The 35B-A3B's generation_config: <|im_end|> ends a turn, <|endoftext|> a document; its tokenizer is Qwen 3.8's.
        // The model's defaults: a caller that owns the tokenizer may override them per call (GenerateParams::stop_tokens).
        static constexpr std::int32_t kEndOfTurnToken = 248046;  // <|im_end|>
        static constexpr std::int32_t kEndOfTextToken = 248044;  // <|endoftext|>

        // The checkpoint's config.json: vision_start 248053, vision_end 248054, image 248056, video 248057. A reply is text
        // whatever the prompt held, so it never spends a token on one.
        static constexpr std::int32_t kImageToken = 248056;
        static constexpr std::array<std::int32_t, 4> kVisionMarkerTokens = { 248053, 248054, kImageToken, 248057 };

        template<WeightQuantPolicy TExpertQuantization, EmbeddingTableResidency TTableResidency,
            KvCachePolicy TKvCachePolicy = NoKvCompression, WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        using NetworkFor = Qwen4Transformer<TDeviceType, TPrecision, TExpertQuantization, TTableResidency, TKvCachePolicy,
            TDenseQuantization>;

        // Q4_0 experts, and Q8_0 for the dense projections, quantized on load from BF16 or read as stored.
        using Q4_0 = PerGroupInt4<32>;
        using Q8_0 = PerGroupInt8<32>;

        /**
         * @brief The one bridge from the package and the request to the network type, for planning and loading alike.
         *
         * The tables' residency is the package's; the routed experts load at the activation precision or as Q4_0 (not at
         * FP32), with Q4_0 experts the dense projections at the activation precision or as Q8_0, the KV cache as the request
         * names it, and any other request is refused by name.
         */
        template<typename TResult, typename TAction>
        static TResult dispatchChassis( const std::filesystem::path& path, const PackageFiles& files,
            WeightQuantization weight_quantization, KvCacheCompression kv_cache_compression, std::string_view caller,
            TAction&& action )
        {
            const bool q8_0_dense = weight_quantization == WeightQuantization::Q4_0Q8_0;
            const bool q4_0 = weight_quantization == WeightQuantization::Q4_0 || q8_0_dense;

            if ( weight_quantization != WeightQuantization::None && !q4_0 )
            {
                throw std::runtime_error( std::format( "{}: Qwen 4's experts load at {} or as Q4_0, not as {}",
                    caller, tensorDataTypeToString( TPrecision ), weightQuantizationName( weight_quantization ) ) );
            }

            const WeightsReader reader( path );
            const Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() );
            const bool tables_in_files = tableResidency( path, files, reader, config ) == EmbeddingTableResidency::File;

            return dispatchKvCacheCompression<TDeviceType, TPrecision, TResult>( kv_cache_compression, caller,
                [&]<KvCachePolicy TKvCachePolicy>() -> TResult
                {
                    if ( q4_0 )
                    {
                        if constexpr ( TPrecision != TensorDataType::FP32 )
                        {
                            if constexpr ( OperationSupported<OperationType::LinearOp, TDeviceType, TPrecision, Q8_0> )
                            {
                                if ( q8_0_dense && tables_in_files )
                                    return action.template operator()<NetworkFor<Q4_0, EmbeddingTableResidency::File, TKvCachePolicy, Q8_0>>();

                                if ( q8_0_dense )
                                    return action.template operator()<NetworkFor<Q4_0, EmbeddingTableResidency::Device, TKvCachePolicy, Q8_0>>();
                            }

                            if ( tables_in_files )
                                return action.template operator()<NetworkFor<Q4_0, EmbeddingTableResidency::File, TKvCachePolicy>>();

                            return action.template operator()<NetworkFor<Q4_0, EmbeddingTableResidency::Device, TKvCachePolicy>>();
                        }
                        else
                        {
                            throw std::runtime_error( std::format( "{}: Q4_0 experts run at BF16 or FP16, not {}",
                                caller, tensorDataTypeToString( TPrecision ) ) );
                        }
                    }

                    if ( tables_in_files )
                        return action.template operator()<NetworkFor<NoWeightQuant, EmbeddingTableResidency::File, TKvCachePolicy>>();

                    return action.template operator()<NetworkFor<NoWeightQuant, EmbeddingTableResidency::Device, TKvCachePolicy>>();
                } );
        }

        // The chunk a context length is decided at. A longer rung is taken only where that context leaves it room, since
        // its activations take memory from the experts, and so more of them are pinned.
        static constexpr dim_t kContextChunk = kFullPrefillChunk;

        // The longest context an automatic plan takes, a quarter of the trained 1,048,576. A longer one takes the memory
        // that holds experts on the device and the longer prefill chunk; a caller that wants it names it, or a ceiling.
        static constexpr dim_t kAutomaticContextCeiling = 262144;

        /// @p request with kAutomaticContextCeiling where it leaves the context to the planner and names no ceiling.
        static Deployment::Request withContextCeiling( Deployment::Request request )
        {
            if ( request.isContextLengthAutomatic() && request.getContextCeiling() == 0 )
            {
                const dim_t floor = request.getContextFloor();

                request.withAutomaticContextLength( floor, std::max( floor, kAutomaticContextCeiling ) );
            }

            return request;
        }

        // Experts a bank of this format can hold in pinned host memory: Q4_0 on CUDA.
        template<typename TNetwork>
        static constexpr bool kSplitsExperts =
            std::same_as<typename TNetwork::ExpertQuantization, Q4_0> && TDeviceType == DeviceType::Cuda;

        /**
         * @brief The plan with as many experts a layer on the device as the memory it left holds, the same number in
         *        every layer (Dnn/Models/Qwen4/Qwen4-MoE.md 8, phase F step 1). The plan was priced with every expert in host
         *        memory, so its context was decided first. A device that reports no memory holds every expert.
         *
         * @param load_staging What the load pins while it streams the weights, in two buffers.
         */
        template<typename TNetwork>
        static Deployment::Plan placeExperts( TNetwork& network, const Deployment::Plan& plan, const Deployment::Request& request,
            const Qwen4Config& config, std::size_t load_staging )
        {
            const dim_t experts = config.getNumExperts();
            const BuildContext context = plan.buildContext();

            const auto footprintWith = [&]( dim_t count )
            {
                network.placeExpertsOnDevice( count );

                return network.getRequiredMemory( context );
            };

            const auto planWith = [&]( dim_t count )
            {
                const MemoryStats footprint = footprintWith( count );
                const std::vector<std::size_t> experts_in_host = network.hostExpertBlocks();

                // What the footprint holds in host memory besides the experts: the token table, the n-gram rows on their way
                // from the file, a few small buffers counted as one, and the buffers the image weights pass through.
                const std::size_t token_table = footprint.host_parameter_bytes
                    - std::reduce( experts_in_host.begin(), experts_in_host.end(), std::size_t{ 0 } );

                std::vector<std::size_t> pinned{ token_table };
                pinned.insert( pinned.end(), experts_in_host.begin(), experts_in_host.end() );
                const std::vector<std::size_t> images = network.hostImageBlocks( context );
                pinned.push_back( footprint.host_state_bytes - std::reduce( images.begin(), images.end(), std::size_t{ 0 } ) );
                pinned.insert( pinned.end(), images.begin(), images.end() );
                pinned.insert( pinned.end(), 2, load_staging / 2 );
                std::erase( pinned, std::size_t{ 0 } );

                return plan.withExpertsOnDevice( count, footprint, std::move( pinned ) );
            };

            if ( !plan.reading().reportsMemory() )
                return planWith( experts );

            const std::size_t budget = deviceBudget( request, plan.reading() );

            // The largest count that fits: the footprint grows with it, so the search is a bisection.
            dim_t fits = 0;
            dim_t does_not_fit = experts + 1;

            while ( does_not_fit - fits > 1 )
            {
                const dim_t count = fits + ( does_not_fit - fits ) / 2;

                if ( footprintWith( count ).totalDeviceBytes() <= budget )
                    fits = count;
                else
                    does_not_fit = count;
            }

            return planWith( fits );
        }

        /**
         * @brief The plan @p planAt makes for the request, at the longest prefill chunk that costs it no context, its
         *        context shortened until what its load pins can be pinned, or a refusal saying so (Deployment.md 3.7).
         *
         * A longer context leaves less device memory for experts, so its load never pins less, and an automatic context
         * is searched by bisection on the context grid.
         *
         * @param request The request as the caller made it.
         * @param reading The device reading every plan is priced against.
         * @param planAt  Plans a request within a longest chunk, the experts placed.
         */
        template<typename TPlanAt>
        static std::expected<Deployment::Plan, DeviceShortfall> planWithinHostMemory(
            const Deployment::Request& request, const DeviceReading& reading, const TPlanAt& planAt )
        {
            auto planned = planAt( request, kContextChunk );

            if ( !planned || !reading.reportsMemory() )
                return planned;

            const std::size_t budget = hostBudget( request, reading );

            // A system that does not say what can be pinned leaves the device's memory to decide alone.
            const auto fits = [&]( const Deployment::Plan& plan )
            {
                return reading.pinnable_host.total_bytes == 0
                    || PinnableHostMemoryInfo::required( plan.pinnedHostBlocks() ) <= budget;
            };

            const auto refusal = [&]( const Deployment::Plan& plan )
            {
                return std::unexpected( DeviceShortfall::hostMemoryDoesNotFit( reading, request.getHeadroom(),
                    plan.contextLength(), plan.footprint(), PinnableHostMemoryInfo::required( plan.pinnedHostBlocks() ), budget ) );
            };

            if ( fits( *planned ) )
            {
                for ( const Deployment::Plan& longer : withLongerChunks( request, *planned, planAt ) )
                {
                    if ( fits( longer ) )
                        return longer;
                }

                return planned;
            }

            if ( !request.isContextLengthAutomatic() )
                return refusal( *planned );

            const dim_t step = Deployment::Request::kContextStep;
            const dim_t floor = request.contextFloorWithin( planned->contextLength() );

            const auto planWithCeiling = [&]( dim_t ceiling )
            {
                Deployment::Request asked = request;
                asked.withAutomaticContextLength( floor, ceiling );

                return planAt( asked, kContextChunk );
            };

            auto best = planWithCeiling( floor );

            if ( !best )
                return best;

            if ( !fits( *best ) )
                return refusal( *best );

            // Ceilings in grid steps: the first can be pinned, the second cannot.
            dim_t pinned = floor / step;
            dim_t too_long = planned->contextLength() / step;

            while ( too_long - pinned > 1 )
            {
                const dim_t middle = pinned + ( too_long - pinned ) / 2;
                auto candidate = planWithCeiling( middle * step );

                if ( candidate && fits( *candidate ) )
                {
                    pinned = middle;
                    best = std::move( candidate );
                }
                else
                {
                    too_long = middle;
                }
            }

            return best->withContextLimitedBy( Deployment::Plan::ContextLimit::HostMemory );
        }

        /// @p planned again at each longer chunk its context leaves room for, the longest first.
        template<typename TPlanAt>
        static std::vector<Deployment::Plan> withLongerChunks( const Deployment::Request& request, const Deployment::Plan& planned,
            const TPlanAt& planAt )
        {
            Deployment::Request asked = request;
            asked.withContextLength( planned.contextLength() );

            std::vector<Deployment::Plan> plans;
            dim_t longest = 0;

            while ( true )
            {
                const auto longer = planAt( asked, longest );

                if ( !longer || longer->prefillChunkRows() <= planned.prefillChunkRows() )
                    return plans;

                plans.push_back( longer->withContextLimitedBy( planned.contextLimitedBy() ) );
                longest = longer->prefillChunkRows() - 1;
            }
        }

        /**
         * @brief The network a plan prices and a load builds: the package's, with the request's draft head and vision tower
         *        beside it.
         *
         * One construction for both, so what the planner priced is what the load builds (Deployment.md 2.1). A draft is
         * checked by a multi-token decode, so a head raises the network's decode tokens to the draft and the token before.
         *
         * @param largest_image_tokens The most positions of a prompt a picture takes, which the tower's working memory is for.
         * @param placement            Where the tower's weights wait between pictures.
         */
        template<typename TNetwork>
        static std::unique_ptr<TNetwork> constructNetwork( std::string_view caller, const std::string& name, const Qwen4Config& config,
            DeviceId device_id, const std::optional<SpeculativeDecode>& speculative_decode,
            const std::optional<std::filesystem::path>& image_weights, dim_t largest_image_tokens, ImageWeightsPlacement placement )
        {
            auto network = constructDecoder<TNetwork>( caller, name, config, device_id, speculative_decode );

            if ( !image_weights )
                return network;

            const WeightsReader image_reader( *image_weights );
            const WeightsMetadata& image_metadata = image_reader.getWeightsMetadata();

            if constexpr ( TNetwork::kImagesRun )
            {
                if ( image_metadata.architecture == Qwen4VisionTowerConfig::kArchitecture )
                {
                    network->addVisionTower(
                        Qwen4VisionTowerConfig::fromMetadata( image_metadata ).withMaxTokens( largest_image_tokens ), placement );

                    return network;
                }
            }

            throw std::invalid_argument( std::format( "{}: this model reads no images with '{}' weights on {} at {}", caller,
                image_metadata.architecture, deviceTypeToString( TDeviceType ), tensorDataTypeToString( TPrecision ) ) );
        }

        /// The package's network, with the request's draft head beside it.
        template<typename TNetwork>
        static std::unique_ptr<TNetwork> constructDecoder( std::string_view caller, const std::string& name, Qwen4Config config,
            DeviceId device_id, const std::optional<SpeculativeDecode>& speculative_decode )
        {
            if ( !speculative_decode )
                return std::make_unique<TNetwork>( name, config, device_id );

            if constexpr ( !TNetwork::kDraftHeadRuns )
            {
                throw std::invalid_argument( std::format( "{}: Qwen 4's draft head runs on CUDA and Metal, not on {}", caller,
                    deviceTypeToString( TDeviceType ) ) );
            }
            else
            {
                speculative_decode->validate();

                auto network = std::make_unique<TNetwork>( name, config.withDecodeTokens( speculative_decode->draft_tokens + 1 ), device_id );
                network->addDraftHead();

                return network;
            }
        }

        /// The better of the plans with the image weights in either place, where the request leaves that open.
        template<typename TNetwork>
        static std::expected<Deployment::Plan, DeviceShortfall> planImpl(
            const std::filesystem::path& path,
            const Deployment::Request& request,
            DeviceId device_id,
            DeviceReadings& readings )
        {
            const auto planAt = [&]( ImageWeightsPlacement placement )
                {
                    return planWithImageWeightsAt<TNetwork>( path, request, device_id, readings, placement );
                };

            if ( !request.getImageWeights() || request.getImageWeightsPlacement() || !TNetwork::kImageWeightsWaitInHost )
                return planAt( request.getImageWeightsPlacement().value_or( ImageWeightsPlacement::Device ) );

            // Host memory first: where neither fits, its refusal says the least that would.
            auto in_host = planAt( ImageWeightsPlacement::Host );
            auto on_device = planAt( ImageWeightsPlacement::Device );

            if ( on_device && ( !in_host || Deployment::PlanMerit::of( *on_device ) > Deployment::PlanMerit::of( *in_host ) ) )
                return on_device;

            return in_host;
        }

        template<typename TNetwork>
        static std::expected<Deployment::Plan, DeviceShortfall> planWithImageWeightsAt(
            const std::filesystem::path& path,
            const Deployment::Request& requested,
            DeviceId device_id,
            DeviceReadings& readings,
            ImageWeightsPlacement placement )
        {
            const Deployment::Request request = withContextCeiling( requested );
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            const Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() );

            requireStoredQuantizationMatches( "Qwen4Model::planDeployment", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                request.getWeightQuantization() );
            requireContextFits( "Qwen4Model::planDeployment", request.isContextLengthAutomatic() ? 0 : request.getContextLength(),
                config );

            // Construction commits no device memory, but creates the execution context, which holds some; the reading
            // is taken after it, as the load's build will find the device (Deployment.md 9).
            const auto constructed = constructNetwork<TNetwork>( "Qwen4Model::planDeployment", metadata.model_name, config, device_id,
                request.getSpeculativeDecode(), request.getImageWeights(), Qwen4::kNormalImageTokens, placement );
            TNetwork& network = *constructed;

            // The files are streamed one after the other.
            std::size_t load_staging = reader.getStreamStagingBytes();

            if ( request.getImageWeights() )
                load_staging = std::max( load_staging, WeightsReader( *request.getImageWeights() ).getStreamStagingBytes() );

            if ( request.getSpeculativeDecode() )
            {
                const std::filesystem::path& head_path = request.getSpeculativeDecode()->draft_model;
                const WeightsReader head( head_path );

                if constexpr ( TNetwork::kDraftHeadRuns )
                    TNetwork::DraftHeadType::requireLoadable( head, Core::utf8FromPath( head_path ) );

                load_staging = std::max( load_staging, head.getStreamStagingBytes() );
            }

            const DeviceReading reading = readings.of( device_id );
            const auto withImages = [placement]( const Deployment::Plan& plan )
            {
                return plan.withLargestImageTokens( plan.imageWeights() ? Qwen4::kNormalImageTokens : 0 )
                    .withImageWeightsPlacement( placement );
            };

            if constexpr ( kSplitsExperts<TNetwork> )
            {
                const auto planAt = [&]( const Deployment::Request& asked, dim_t longest_chunk )
                    -> std::expected<Deployment::Plan, DeviceShortfall>
                {
                    network.placeExpertsOnDevice( 0 );

                    auto planned = planOnDevice( network, asked, reading, config.getMaxSequenceLength(), metadata,
                        reader.getWeightQuantization(), longest_chunk );

                    if ( !planned )
                        return planned;

                    return placeExperts( network, *planned, asked, config, load_staging );
                };

                return planWithinHostMemory( request, reading, planAt ).transform( withImages );
            }
            else
            {
                const auto planAt = [&]( const Deployment::Request& asked, dim_t longest_chunk )
                {
                    return planOnDevice( network, asked, reading, config.getMaxSequenceLength(), metadata,
                        reader.getWeightQuantization(), longest_chunk );
                };

                auto planned = planAt( request, kContextChunk );

                if ( !planned || !reading.reportsMemory() )
                    return planned.transform( withImages );

                if ( const auto longer = withLongerChunks( request, *planned, planAt ); !longer.empty() )
                    return withImages( longer.front() );

                return planned.transform( withImages );
            }
        }

        template<typename TNetwork>
        static std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>> loadImpl(
            const std::filesystem::path& path,
            const PackageFiles& files,
            const Deployment::Plan& plan )
        {
            WeightsReader reader( path );
            const auto& metadata = reader.getWeightsMetadata();

            plan.requirePricedFor( "Qwen4Model::load", Core::utf8FromPath( path ), metadata, reader.getWeightQuantization() );

            const Qwen4Config config = Qwen4Config::fromModelSettings( reader.getModelSettings() );

            requireStoredQuantizationMatches( "Qwen4Model::load", Core::utf8FromPath( path ), reader.getWeightQuantization(),
                plan.weightQuantization() );
            requireContextFits( "Qwen4Model::load", plan.contextLength(), config );

            auto network = constructNetwork<TNetwork>( "Qwen4Model::load", metadata.model_name, config, plan.device(),
                plan.speculativeDecode(), plan.imageWeights(), plan.largestImageTokens(), plan.imageWeightsPlacement() );

            if ( plan.expertsOnDevice() )
            {
                if constexpr ( kSplitsExperts<TNetwork> )
                {
                    network->placeExpertsOnDevice( *plan.expertsOnDevice(), readExpertRanking( files, config ) );
                }
                else
                {
                    throw std::invalid_argument( "Qwen4Model::load: the plan places experts this network holds on the device" );
                }
            }

            network->build( plan.buildContext() );

            Logging::Logger::info( network->toString() );

            network->loadParameters( reader );

            if ( network->hasDraftHead() )
            {
                WeightsReader head( plan.speculativeDecode()->draft_model );
                network->loadDraftHeadParameters( head );
            }

            if constexpr ( TNetwork::kImagesRun )
            {
                if ( plan.imageWeights() )
                {
                    WeightsReader image_reader( *plan.imageWeights() );
                    network->loadImageParameters( image_reader );
                }
            }

            if constexpr ( TNetwork::kTablesInFiles )
                network->mapNgramTables( files );

            TNetwork* built = network.get();

            auto model = std::unique_ptr<Qwen4Model<TDeviceType, TPrecision>>( new Qwen4Model<TDeviceType, TPrecision>(
                std::move( network ), config, plan, metadata, TNetwork::kTablesInFiles ) );

            if constexpr ( kSplitsExperts<TNetwork> )
            {
                if ( plan.expertsOnDevice() && *plan.expertsOnDevice() < config.getNumExperts() )
                    model->trade_experts_ = [built]( dim_t tokens ) { built->tradeExperts( tokens ); };
            }

            return model;
        }

        /**
         * @brief The ranking of each layer's experts in the package, and of a draft head's where it has a row more, or an
         *        empty one when the package has none.
         *
         * @param files  The package's files, found by name.
         * @param config The network's configuration, which gives the ranking's shape.
         *
         * @throws std::runtime_error when the file is there and does not rank this model's experts.
         */
        static std::vector<std::int32_t> readExpertRanking( const PackageFiles& files, const Qwen4Config& config )
        {
            const std::optional<std::filesystem::path> found =
                files.find( NetworkFor<Q4_0, EmbeddingTableResidency::File>::kExpertRankingFileName );

            if ( !found )
                return {};

            const std::filesystem::path& file = *found;

            WeightsReader reader( file );
            const shape_t expected{ config.getNumLayers(), config.getNumExperts() };
            const shape_t with_draft_head{ config.getNumLayers() + 1, config.getNumExperts() };
            const auto blob = reader.template readTensorBlob<CpuMemoryResource>( "expert_ranking" );

            const shape_t& stored = blob.getMetadata().shape;

            if ( blob.getMetadata().dtype != TensorDataType::INT32 || ( stored != expected && stored != with_draft_head ) )
            {
                throw std::runtime_error( std::format( "Qwen4Model: '{}' must rank the experts as INT32 {}, got {} {}",
                    Core::utf8FromPath( file ), shapeToString( expected ), tensorDataTypeToString( blob.getMetadata().dtype ),
                    shapeToString( blob.getMetadata().shape ) ) );
            }

            std::vector<std::int32_t> ranking( static_cast<std::size_t>( stored[ 0 ] * stored[ 1 ] ) );
            std::memcpy( ranking.data(), blob.data(), ranking.size() * sizeof( std::int32_t ) );

            return ranking;
        }

        static void requireContextFits( std::string_view caller, dim_t context_length, const Qwen4Config& config )
        {
            if ( context_length > config.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format( "{}: context_length {} exceeds trained max_seq_len {}",
                    caller, context_length, config.getMaxSequenceLength() ) );
            }
        }

        static void validateDeviceType( std::string_view caller, DeviceId device_id )
        {
            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument( std::format( "{}: device type mismatch: expected {}, got {}", caller,
                    deviceTypeToString( TDeviceType ), deviceTypeToString( device_id.type ) ) );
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
