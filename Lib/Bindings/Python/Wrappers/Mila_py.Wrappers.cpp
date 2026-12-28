/**
 * @file Mila_py.Wrappers.cpp
 * @brief Implementation unit for Mila.Bindings: defines the PIMPL Impl structs
 *        and all wrapper member bodies.
 *
 * This is a module IMPLEMENTATION unit (`module Mila.Bindings;`, no export), so
 * `import Mila;` is safe here (the C2079 regression only affects ordinary,
 * non-module .cpp TUs). Because implementation-unit definitions are not
 * reachable to importers, the Impl structs and the Mila types they hold stay
 * invisible to Mila_py.cpp. See [[feedback-build-in-vs]].
 */

module Mila.Bindings;

import std;
import Mila;

namespace Mila::Bindings
{
    using namespace Mila::Data;
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;

    using LlamaCudaBf16 = LlamaModel<DeviceType::Cuda, TensorDataType::BF16>;
    using GemmaCudaBf16 = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
    using QwenCudaBf16 = QwenModel<DeviceType::Cuda, TensorDataType::BF16>;
    using Qwen4CudaBf16 = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;

    void initialize( const std::string& log_level )
    {
        static const std::unordered_map<std::string, Mila::Logging::LogLevel> level_map = {
            { "trace",   Mila::Logging::LogLevel::Trace   },
            { "info",    Mila::Logging::LogLevel::Info    },
            { "warning", Mila::Logging::LogLevel::Warning },
            { "error",   Mila::Logging::LogLevel::Error   },
        };

        const auto it = level_map.find( log_level );
        const auto resolved = (it != level_map.end()) ? it->second : Mila::Logging::LogLevel::Warning;

        auto sink = std::make_shared<Mila::Logging::ConsoleSink>( resolved );
        Mila::initialize( 0, std::move( sink ) );
    }

    // ---- Chat protocol ------------------------------------------------------

    namespace
    {
        /// The four roles a conversation has, named as every wire protocol names them.
        Conversation::Role roleFromString( const std::string& role )
        {
            if ( role == "system" )    return Conversation::Role::System;
            if ( role == "user" )      return Conversation::Role::User;
            if ( role == "assistant" ) return Conversation::Role::Assistant;
            if ( role == "tool" )      return Conversation::Role::Tool;

            throw std::runtime_error( std::format(
                "'{}' is not a conversation role. Expected system, user, assistant or tool.",
                role ) );
        }

        std::vector<Conversation::Turn> toConversationTurns( const std::vector<TurnInfo>& history )
        {
            std::vector<Conversation::Turn> turns;
            turns.reserve( history.size() );

            for ( const auto& turn : history )
            {
                Conversation::Turn converted;
                converted.role = roleFromString( turn.role );
                converted.content = turn.content;

                for ( const auto& call : turn.tool_calls )
                {
                    converted.tool_calls.push_back( { call.name, call.arguments } );
                }

                turns.push_back( std::move( converted ) );
            }

            return turns;
        }
    }

    std::string qwenFormatPrompt(
        const std::vector<TurnInfo>& history,
        bool enable_thinking,
        int reasoning_effort_scale,
        const std::string& tools_json )
    {
        const std::vector<Conversation::Turn> turns = toConversationTurns( history );

        // std::invalid_argument, which formatPrompt throws for an empty or badly ordered
        // history, reaches Python as ValueError rather than as the RuntimeError this surface
        // documents. Translated here so one refusal shape covers the whole call.
        try
        {
            return Qwen::formatPrompt(
                turns,
                enable_thinking,
                Qwen::reasoningEffortFromScale( reasoning_effort_scale ),
                Qwen::serializeToolSignatures( tools_json ) );
        }
        catch ( const std::invalid_argument& error )
        {
            throw std::runtime_error( error.what() );
        }
    }

    std::optional<ToolCallInfo> qwenParseToolCall( const std::string& response )
    {
        const auto call = Qwen::parseToolCall( response );

        if ( !call.has_value() )
        {
            return std::nullopt;
        }

        return ToolCallInfo{ call->name, call->arguments };
    }

    ProtocolTokens qwenProtocolTokens()
    {
        return ProtocolTokens{
            .turn_open           = std::string( Qwen::kTurnOpen ),
            .turn_close          = std::string( Qwen::kTurnClose ),
            .reasoning_open      = std::string( Qwen::kThinkOpen ),
            .reasoning_close     = std::string( Qwen::kThinkClose ),
            .tool_call_open      = std::string( Qwen::kToolCallOpen ),
            .tool_call_close     = std::string( Qwen::kToolCallClose ),
            .tool_response_open  = std::string( Qwen::kToolResponseOpen ),
            .tool_response_close = std::string( Qwen::kToolResponseClose ),
        };
    }

    std::string gemmaFormatPrompt(
        const std::vector<TurnInfo>& history,
        const std::string& tool_declarations,
        bool continue_open )
    {
        const std::vector<Conversation::Turn> turns = toConversationTurns( history );

        // std::invalid_argument reaches Python as ValueError rather than as the RuntimeError
        // this surface documents. Translated so one refusal shape covers the whole call.
        try
        {
            return Gemma::formatPrompt( turns, tool_declarations, continue_open );
        }
        catch ( const std::invalid_argument& error )
        {
            throw std::runtime_error( error.what() );
        }
    }

    std::string gemmaToolDeclarations( const std::string& tools_json )
    {
        return Gemma::serializeToolDeclarations( tools_json );
    }

    std::optional<ToolCallInfo> gemmaParseToolCall( const std::string& response )
    {
        const auto call = Gemma::parseToolCall( response );

        if ( !call.has_value() )
        {
            return std::nullopt;
        }

        return ToolCallInfo{ call->name, call->arguments };
    }

    std::string gemmaFormatToolCall( const std::string& name, const std::string& arguments )
    {
        return Gemma::formatToolCall( name, arguments );
    }

    std::string gemmaFormatToolResponse( const std::string& name, const std::string& result )
    {
        return Gemma::formatToolResponse( name, result );
    }

    std::string gemmaExtractAnswer( const std::string& text )
    {
        return Gemma::extractAnswer( text );
    }

    std::string gemmaStripControlTokens( const std::string& text )
    {
        return Gemma::stripControlTokens( text );
    }

    ProtocolTokens gemmaProtocolTokens()
    {
        return ProtocolTokens{
            .turn_open           = std::string( Gemma::kTurnOpen ),
            .turn_close          = std::string( Gemma::kTurnClose ),
            .reasoning_open      = std::string( Gemma::kChannelOpen ),
            .reasoning_close     = std::string( Gemma::kChannelClose ),
            .tool_call_open      = std::string( Gemma::kToolCallOpen ),
            .tool_call_close     = std::string( Gemma::kToolCallClose ),
            .tool_response_open  = std::string( Gemma::kToolResponseOpen ),
            .tool_response_close = std::string( Gemma::kToolResponseClose ),
        };
    }

    // ---- Distribution -------------------------------------------------------

    std::string defaultHubOwner()
    {
        return std::string( Mila::Distribution::kDefaultHubOwner );
    }

    namespace
    {
        /// The family as Python reads it, the spelling a manifest's architecture uses; empty for none this build loads.
        std::string familyName( ModelType family )
        {
            switch ( family )
            {
                case ModelType::Gemma: return "gemma";
                case ModelType::Llama: return "llama";
                case ModelType::Qwen: return "qwen";
                case ModelType::Qwen4: return "qwen4";
                default: return {};
            }
        }

        StoredModelInfo describeStoredModel( const Mila::Distribution::StoredModel& model )
        {
            StoredModelInfo info;
            info.name = model.record.name;
            const Mila::Deployment::InstalledModel installed( model );
            const auto capabilities = installed.capabilities();

            info.architecture = model.record.architecture;
            info.family = familyName( installed.family() );
            info.variant = model.record.variant;
            info.weight_quantization = model.record.weight_quantization;
            info.instruct = capabilities.instruct;
            info.capabilities_declared = capabilities.declared;
            info.thinking = capabilities.thinking;
            info.tools = capabilities.tools;
            info.agentic = capabilities.agentic;
            info.mtp = installed.drafter().has_value();
            info.modalities = capabilities.modalities;
            info.base_model = model.record.base_model;
            info.license = model.record.license;
            info.hub = model.record.hub;
            info.owner = model.record.owner;
            info.repository = model.record.repository;
            info.revision = model.record.revision;
            info.installed_at = model.record.installed_at;
            info.weights_path = Mila::Core::utf8FromPath( model.weights_path );
            info.tokenizer_path = Mila::Core::utf8FromPath( model.tokenizer_path );
            info.complete = model.complete;
            info.bytes_on_disk = model.bytes_on_disk;

            return info;
        }

        /**
         * @brief An installed model a session can load, or a failure that names the alternatives.
         *
         * The store is the only source consulted. A name that is not installed is an error
         * rather than a download: pull and load are separate verbs, and a load that reached
         * the network would turn an ordinary call into a multi-gigabyte transfer.
         *
         * @param family The family the calling session loads; a model of another is refused, naming its own.
         */
        Mila::Deployment::InstalledModel requireInstalledModel( const std::string& name, ModelType family )
        {
            const auto installed = Mila::Deployment::InstalledModel::find( name );

            if ( !installed.has_value() )
            {
                std::string available;

                for ( const auto& model : Mila::Deployment::InstalledModel::list() )
                {
                    available += available.empty() ? "" : ", ";
                    available += model.name();
                }

                throw std::runtime_error( std::format(
                    "No model named '{}' is installed. Installed: {}",
                    name, available.empty() ? "nothing" : available ) );
            }

            // The library's refusal: missing files, or a family this build cannot deploy.
            Mila::Deployment::requirePlannable( *installed );

            if ( installed->family() != family )
            {
                throw std::runtime_error( std::format(
                    "'{}' is a {} model, which this session does not load. "
                    "Read ModelStore.locate(name).family and pick the matching session.",
                    installed->name(), familyName( installed->family() ) ) );
            }

            return *installed;
        }

        /**
         * @brief Settle the weight format a caller names for a load from a file, in the store's words.
         *
         * Only load() takes one: a store load takes the format the weights are stored in. A format the weights
         * cannot serve is refused by the library's own rule when the load plans.
         */
        void applyQuantizationName( Deployment::Request& request, const std::string& name, const std::string& subject )
        {
            if ( name == "bf16" || name == "none" )
            {
                request.withFullPrecision();
            }
            else if ( name == "fp8" )
            {
                request.withFP8Quantization();
            }
            else if ( name == "fp4" )
            {
                request.withFP4Quantization();
            }
            else if ( name == "q4_0" )
            {
                request.withQ4_0Quantization();
            }
            else if ( name == "q4_0-q8_0" )
            {
                request.withWeightQuantization( WeightQuantization::Q4_0Q8_0 );
            }
            else if ( name == "cb2-3" )
            {
                request.withPrecisionPlan();
            }
            else if ( name == "fp4-cb3" )
            {
                request.withFp4Codebook3Plan();
            }
            else
            {
                throw std::runtime_error( std::format(
                    "{}: '{}' is not a weight format. Expected bf16, fp8, fp4, q4_0, q4_0-q8_0, cb2-3 or fp4-cb3.{}",
                    subject, name, name == "fp32" ? " These sessions are BF16 instantiations." : "" ) );
            }
        }

        /**
         * @brief The deployment request a session load sends, before its quantization is applied.
         *
         * Headroom stays the library's zero (Deployment.md 12.3): what else shares the device is known
         * only to the program calling this binding. The KV cache is not on it: chooseDeployment takes that
         * apart, as what the caller named.
         *
         * @param context_length     The length asked for; empty leaves it to the planner.
         * @param min_context_length The shortest the planner may choose; empty takes the library's.
         * @param device_index       The one device allowed; empty allows every CUDA device.
         * @throws std::invalid_argument when min_context_length is less than one step of the planner's grid.
         */
        Deployment::Request sessionRequest(
            std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
            std::optional<int> device_index )
        {
            if ( min_context_length && *min_context_length < Deployment::Request::kContextStep )
            {
                throw std::invalid_argument( std::format( "min_context_length must be at least {}, not {}.",
                    Deployment::Request::kContextStep, *min_context_length ) );
            }

            // No device named allows every CUDA device, and the planner gives the model the card where it gets the
            // longest context (LayerSplit.md 12.3).
            Deployment::Request request;
            request.withAllowedDevices( device_index
                ? AllowedDevices( DeviceId{ DeviceType::Cuda, *device_index } )
                : AllowedDevices::parse( deviceTypeToString( DeviceType::Cuda ) ) );

            if ( context_length.has_value() )
            {
                request.withContextLength( static_cast<dim_t>( *context_length ) );
            }
            else
            {
                request.withAutomaticContextLength( static_cast<dim_t>( min_context_length.value_or( 0 ) ) );
            }

            return request;
        }

        /// The KV cache the caller named; empty for "auto", which has the library choose it (Deployment.md 12.11).
        std::optional<KvCacheCompression> namedKvCache( const std::string& kv_cache, const std::string& subject )
        {
            if ( kv_cache == "auto" )
                return std::nullopt;

            if ( kv_cache == "bf16" )
                return KvCacheCompression::None;

            if ( kv_cache == "fp8" )
                return KvCacheCompression::FP8;

            throw std::runtime_error( std::format(
                "{}: '{}' is not a KV cache format. Expected auto, bf16 or fp8.", subject, kv_cache ) );
        }

        /// The KV cache a loaded model runs with, by the name a load takes.
        std::string kvCacheName( const Deployment::Plan& plan )
        {
            return plan.kvCacheCompression() == KvCacheCompression::FP8 ? "fp8" : "bf16";
        }

        std::string formatGigabytes( std::size_t bytes )
        {
            return std::format( "{:.2f} GB", static_cast<double>( bytes ) / ( 1024.0 * 1024.0 * 1024.0 ) );
        }

        /// Why one device could not hold the model, named by its CUDA index.
        std::string describeShortfall( const std::string& subject, const DeviceShortfall& shortfall )
        {
            const int device_index = shortfall.reading().device.index;
            const std::string free = formatGigabytes( shortfall.reading().free_bytes );

            switch ( shortfall.reason() )
            {
                case DeviceShortfall::Reason::WeightsExceedDevice:
                    return std::format(
                        "'{}' does not fit on CUDA device {}: its weights need {} and the device has {} free, "
                        "so no context length fits.",
                        subject, device_index, formatGigabytes( shortfall.footprint().device_parameter_bytes ), free );

                case DeviceShortfall::Reason::FixedContextDoesNotFit:
                    return std::format(
                        "'{}' does not fit on CUDA device {} at context_length {}: it needs {} and the device "
                        "has {} free. context_length='auto' chooses the longest that fits.",
                        subject, device_index, shortfall.contextLength(),
                        formatGigabytes( shortfall.footprint().totalDeviceBytes() ), free );

                case DeviceShortfall::Reason::NothingAboveTheFloorFits:
                    return std::format(
                        "'{}' does not fit on CUDA device {} at context_length {}, the shortest 'auto' may choose: "
                        "it needs {} and the device has {} free. Pass a shorter context_length as a number.",
                        subject, device_index, shortfall.contextLength(),
                        formatGigabytes( shortfall.footprint().totalDeviceBytes() ), free );

                case DeviceShortfall::Reason::DeviceDoesNotReportMemory:
                    if ( !shortfall.reading().unreadable_reason.empty() )
                    {
                        return std::format( "'{}' cannot run on CUDA device {}: {}.",
                            subject, device_index, shortfall.reading().unreadable_reason );
                    }

                    return std::format(
                        "CUDA device {} does not report its free memory, so no context length can be chosen "
                        "for '{}'. Pass context_length as a number.",
                        device_index, subject );

                case DeviceShortfall::Reason::HostMemoryDoesNotFit:
                    return std::format(
                        "'{}' does not fit with CUDA device {} at context_length {}: it needs {} of pinned system "
                        "memory, and this computer can pin {} now. context_length='auto' chooses the longest "
                        "that fits.",
                        subject, device_index, shortfall.contextLength(),
                        formatGigabytes( shortfall.hostBytesNeeded() ),
                        formatGigabytes( shortfall.hostBytesAvailable() ) );
            }

            return std::format( "'{}' does not fit on CUDA device {}.", subject, device_index );
        }

        /**
         * @brief A refused deployment in this binding's words: what does not fit, against what, and what
         *        to try.
         *
         * The library names the reason and the numbers; the sentence belongs to whoever presents it
         * (Deployment.md section 6).
         */
        std::string describeRefusal(
            const std::string& subject, std::optional<int> device_index, const Deployment::Refusal& refusal )
        {
            if ( refusal.shortfalls().empty() )
            {
                return device_index
                    ? std::format( "'{}' cannot load: this computer has no CUDA device {}.", subject, *device_index )
                    : std::format( "'{}' cannot load: this computer has no CUDA device.", subject );
            }

            // With every device allowed, each was planned and none fitted: one sentence for each.
            std::string described;

            for ( const DeviceShortfall& shortfall : refusal.shortfalls() )
            {
                described += described.empty() ? "" : " ";
                described += describeShortfall( subject, shortfall );
            }

            return described;
        }

        /// What a session samples with when a knob is not given: the model's settings and its template's thinking.
        struct SessionSampling
        {
            std::vector<Mila::Distribution::SamplingRecommendation> recommended;
            bool default_thinking{ false };
        };

        /**
         * @brief Whether a prompt rendered at the template's defaults has thinking on.
         *
         * The template's default rather than the manifest's thinking capability, because the prompt is what the
         * sampling has to match: a package published before capabilities existed declares none, and its template
         * still opens Qwen's reasoning. An architecture with no template here has no thinking switch to default on.
         */
        bool templateThinksByDefault( std::string_view architecture, std::string_view architecture_version )
        {
            std::unique_ptr<Conversation::Protocol> protocol;

            try
            {
                protocol = chatProtocolFor( architecture, architecture_version );
            }
            catch ( const std::invalid_argument& )
            {
                return false;
            }

            for ( const auto& variable : protocol->templateVariables() )
            {
                if ( variable.name == "enable_thinking" )
                {
                    return variable.default_value == "true";
                }
            }

            return false;
        }

        SessionSampling storedSampling( const Mila::Deployment::InstalledModel& model )
        {
            const auto& record = model.stored().record;

            // A base model has no template, so nothing renders it thinking.
            const bool thinking = model.capabilities().instruct
                && templateThinksByDefault( record.architecture, record.architecture_version );

            return { Mila::Distribution::recommendedSampling( record ), thinking };
        }

        /// A load from a file has no manifest, so its family's settings and template stand.
        SessionSampling familySessionSampling( std::string_view architecture )
        {
            return { Mila::Distribution::familySampling( architecture ), templateThinksByDefault( architecture, {} ) };
        }

        /// The caller's knobs over the recommended setting for the thinking asked, over the sampler's neutral values.
        SamplingParams resolveSampling(
            const SessionSampling& session, std::optional<bool> thinking,
            std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
            std::optional<float> presence_penalty )
        {
            SamplingParams sampling;

            if ( const auto* recommended = Mila::Distribution::matchingSampling(
                     session.recommended, thinking.value_or( session.default_thinking ) ) )
            {
                sampling.temperature = recommended->temperature.value_or( sampling.temperature );
                sampling.top_k = recommended->top_k.value_or( sampling.top_k );
                sampling.top_p = recommended->top_p.value_or( sampling.top_p );
                sampling.presence_penalty = recommended->presence_penalty.value_or( sampling.presence_penalty );
            }

            sampling.temperature = temperature.value_or( sampling.temperature );
            sampling.top_k = top_k.value_or( sampling.top_k );
            sampling.top_p = top_p.value_or( sampling.top_p );
            sampling.presence_penalty = presence_penalty.value_or( sampling.presence_penalty );

            return sampling;
        }

        /**
         * @brief Load a weights file with the KV cache the caller named, or the one the library chooses.
         *
         * With no plan the request is refused, or a file that cannot be read throws, in the words the load gives it.
         */
        template<typename TModel>
        std::unique_ptr<TModel> loadWeightsFile(
            const std::filesystem::path& weights, const Deployment::Request& request,
            std::optional<KvCacheCompression> kv_cache, const std::string& subject, std::optional<int> device_index )
        {
            const ChosenDeployment chosen = chooseDeployment( request,
                [&]( const Deployment::Request& asked ) { return TModel::planDeployment( weights, asked ); },
                Deployment::Preferences{ .kv_cache = kv_cache } );

            try
            {
                return chosen.plan ? TModel::load( weights, *chosen.plan ) : TModel::load( weights, chosen.request );
            }
            catch ( const Deployment::RefusedError& error )
            {
                throw std::runtime_error( describeRefusal( subject, device_index, error.refusal() ) );
            }
        }

        /**
         * @brief Load an installed model with the KV cache the caller named, or the one the library chooses, and with the
         *        draft model its package carries where the library finds it fits (Deployment.md 2.1).
         */
        template<typename TModel>
        std::unique_ptr<TModel> loadInstalled( const InstalledModel& model, const Deployment::Request& request,
            std::optional<KvCacheCompression> kv_cache, bool draft_model, std::optional<int> device_index )
        {
            const ChosenDeployment chosen = chooseDeployment( model.name(), request,
                Deployment::Preferences{ .kv_cache = kv_cache, .draft_model = draft_model } );

            const auto load = [&]( const auto& deployment )
            {
                if constexpr ( requires { TModel::load( model.weightsPath(), model.packageFiles(), deployment ); } )
                    return TModel::load( model.weightsPath(), model.packageFiles(), deployment );
                else
                    return TModel::load( model.weightsPath(), deployment );
            };

            try
            {
                // With no plan the request is refused, and the refusal says what does not fit.
                return chosen.plan ? load( *chosen.plan ) : load( chosen.request );
            }
            catch ( const Deployment::RefusedError& error )
            {
                throw std::runtime_error( describeRefusal( model.name(), device_index, error.refusal() ) );
            }
        }

        /**
         * @brief An IHttpTransport backed by one caller-supplied callable.
         *
         * Everything above this -- the URL, the redirect decision, the token rule, the
         * manifest, the digest, the record -- stays in the library. The host language moves
         * bytes and nothing else, and they reach the store's sink directly, so they are hashed
         * once as they arrive rather than staged and re-read.
         *
         * The delegate is held by value: a copy of a std::function is cheap next to a transfer,
         * and it removes any question of whether the caller's callable outlives the pull.
         */
        class DelegateHttpTransport : public Mila::Networking::IHttpTransport
        {
        public:

            explicit DelegateHttpTransport( HttpFetchDelegate perform )
                : perform_( std::move( perform ) )
            {}

            std::string name() const override { return "delegate"; }

            Mila::Networking::HttpResponse fetch(
                const Mila::Networking::HttpFetch& request,
                const Mila::Networking::SinkCallback& sink,
                const Mila::Networking::HeadersCallback& on_headers ) const override
            {
                // The delegate's signature carries no body, so a POST it was handed would go out as a GET.
                if ( request.body )
                {
                    Mila::Networking::HttpResponse refused;
                    refused.transport_failed = true;
                    refused.message = "the Python transport sends GET requests only";

                    return refused;
                }

                std::vector<HttpHeaderInfo> headers;

                for ( const auto& header : request.headers )
                {
                    headers.push_back( { header.name, header.value } );
                }

                const HttpResponseInfo answer = perform_( request.url, headers, sink );

                // The delegate reports what it saw only on return, so a caller watching
                // progress learns the total after the body rather than before it. Reporting
                // it here at least gets it into the result.
                if ( on_headers )
                {
                    on_headers( answer.http_code, answer.content_length );
                }

                Mila::Networking::HttpResponse response;
                response.http_code = answer.http_code;
                response.location = answer.location;
                response.content_length = answer.content_length;
                response.transport_failed = answer.transport_failed;
                response.message = answer.message;

                return response;
            }

        private:

            HttpFetchDelegate perform_;
        };

        /// The caller's transport, or this build's own when they supplied none.
        std::shared_ptr<const Mila::Networking::IHttpTransport> transportFor(
            const HttpFetchDelegate& delegate )
        {
            if ( !delegate )
            {
                return Mila::Networking::makeDefaultHttpTransport();
            }

            return std::make_shared<const DelegateHttpTransport>( delegate );
        }
    }

    SamplingSettingsInfo recommendedSampling( const std::string& name, bool thinking )
    {
        const auto installed = Mila::Deployment::InstalledModel::find( name );

        if ( !installed.has_value() )
        {
            throw std::runtime_error( std::format( "No model named '{}' is installed.", name ) );
        }

        const SamplingParams sampling = resolveSampling(
            { Mila::Distribution::recommendedSampling( installed->stored().record ), thinking },
            thinking, std::nullopt, std::nullopt, std::nullopt, std::nullopt );

        return { sampling.temperature, sampling.top_k, sampling.top_p, sampling.presence_penalty };
    }

    struct ModelStoreHandle::Impl
    {
        explicit Impl( std::filesystem::path root ) : store( std::move( root ) )
        {}

        Mila::Distribution::ModelStore store;
    };

    // The root is resolved here rather than left to ModelStore's default argument, so the
    // empty-string case costs one resolveStoreRoot() rather than one discarded and one kept.
    ModelStoreHandle::ModelStoreHandle( const std::string& root )
        : impl_( std::make_unique<Impl>( root.empty()
            ? Mila::Distribution::resolveStoreRoot()
            : Mila::Core::pathFromUtf8( root ) ) )
    {}

    ModelStoreHandle::~ModelStoreHandle() = default;

    std::string ModelStoreHandle::root() const
    {
        return Mila::Core::utf8FromPath( impl_->store.root() );
    }

    std::vector<StoredModelInfo> ModelStoreHandle::list() const
    {
        std::vector<StoredModelInfo> models;

        for ( const auto& model : impl_->store.list() )
        {
            models.push_back( describeStoredModel( model ) );
        }

        return models;
    }

    std::optional<StoredModelInfo> ModelStoreHandle::locate( const std::string& name ) const
    {
        const auto model = impl_->store.locate( name );

        if ( !model.has_value() )
        {
            return std::nullopt;
        }

        return describeStoredModel( *model );
    }

    RemovalReportInfo ModelStoreHandle::remove( const std::string& name )
    {
        const auto report = impl_->store.remove( name );

        RemovalReportInfo info;
        info.records_removed = report.records_removed;
        info.blobs_removed = report.blobs_removed;
        info.files_removed = report.files_removed;
        info.bytes_reclaimed = report.bytes_reclaimed;
        info.retained = report.retained;
        info.unreadable_records = report.unreadable_records;

        return info;
    }

    StoreUsageInfo ModelStoreHandle::usage() const
    {
        const auto totals = impl_->store.usage();

        StoreUsageInfo info;
        info.blob_bytes = totals.blob_bytes;
        info.reclaimable_bytes = totals.reclaimable_bytes;
        info.partial_bytes = totals.partial_bytes;
        info.model_count = totals.model_count;
        info.blob_count = totals.blob_count;

        return info;
    }

    StoredModelInfo ModelStoreHandle::install(
        const std::string& package_directory,
        const std::string& name,
        bool replace,
        bool move_files )
    {
        const auto package = Mila::Distribution::ModelPackage::open(
            Mila::Core::pathFromUtf8( package_directory ) );

        Mila::Distribution::InstallOptions options;
        options.name = name;
        options.replace = replace;
        options.move_files = move_files;

        return describeStoredModel( impl_->store.install( package, options ) );
    }

    StoredModelInfo ModelStoreHandle::pull(
        const std::string& name,
        const std::string& owner,
        const HttpFetchDelegate& transport )
    {
        const Mila::Distribution::HuggingFaceHub hub( transportFor( transport ) );

        Mila::Distribution::ModelResolver resolver( impl_->store, hub );

        return describeStoredModel( resolver.pull( name, owner ) );
    }

    std::vector<HubModelInfo> ModelStoreHandle::listHubModels(
        const std::string& owner,
        const HttpFetchDelegate& transport ) const
    {
        const Mila::Distribution::HuggingFaceHub hub( transportFor( transport ) );

        std::vector<HubModelInfo> models;

        for ( const auto& entry : hub.listModels( owner ) )
        {
            // A repository without a manifest is not something this runtime can load.
            if ( !entry.hasManifest() )
            {
                continue;
            }

            HubModelInfo model;
            model.owner = entry.owner;
            model.repository = entry.repository;
            model.gated = entry.gated;
            model.revision = entry.revision;
            model.last_modified = entry.last_modified;
            model.library = entry.library;
            model.tags = entry.tags;
            model.files = entry.files;

            models.push_back( std::move( model ) );
        }

        return models;
    }

    // ---- Tokenizer ----------------------------------------------------------

    struct Tokenizer::Impl
    {
        std::shared_ptr<BpeTokenizer> tokenizer;
    };

    Tokenizer::Tokenizer( std::unique_ptr<Impl> impl ) : impl_( std::move( impl ) ) {}
    Tokenizer::~Tokenizer() = default;

    std::shared_ptr<Tokenizer> Tokenizer::loadLlama32( const std::string& path )
    {
        auto impl = std::make_unique<Impl>();
        impl->tokenizer = BpeTokenizer::loadLlama32( Mila::Core::pathFromUtf8( path ) );

        return std::shared_ptr<Tokenizer>( new Tokenizer( std::move( impl ) ) );
    }

    std::shared_ptr<Tokenizer> Tokenizer::loadGemma( const std::string& path )
    {
        auto impl = std::make_unique<Impl>();
        impl->tokenizer = BpeTokenizer::loadGemma( Mila::Core::pathFromUtf8( path ) );

        return std::shared_ptr<Tokenizer>( new Tokenizer( std::move( impl ) ) );
    }

    std::shared_ptr<Tokenizer> Tokenizer::loadQwen( const std::string& path )
    {
        auto impl = std::make_unique<Impl>();
        impl->tokenizer = BpeTokenizer::loadQwen( Mila::Core::pathFromUtf8( path ) );

        return std::shared_ptr<Tokenizer>( new Tokenizer( std::move( impl ) ) );
    }

    std::shared_ptr<Tokenizer> Tokenizer::loadQwen4( const std::string& path )
    {
        auto impl = std::make_unique<Impl>();
        impl->tokenizer = BpeTokenizer::loadQwen4( Mila::Core::pathFromUtf8( path ) );

        return std::shared_ptr<Tokenizer>( new Tokenizer( std::move( impl ) ) );
    }

    std::shared_ptr<Tokenizer> Tokenizer::fromStore( const std::string& name )
    {
        const auto installed = Mila::Deployment::InstalledModel::find( name );

        if ( !installed.has_value() )
        {
            throw std::runtime_error( std::format( "No model named '{}' is installed.", name ) );
        }

        auto impl = std::make_unique<Impl>();
        impl->tokenizer = installed->loadTokenizer();

        return std::shared_ptr<Tokenizer>( new Tokenizer( std::move( impl ) ) );
    }

    std::vector<std::int32_t> Tokenizer::encode( const std::string& text )
    {
        return impl_->tokenizer->encode( text );
    }

    std::vector<std::int32_t> Tokenizer::encodeSegments( const std::string& text,
        const std::vector<std::tuple<std::size_t, bool, bool>>& segments )
    {
        std::vector<Mila::Data::TextSegment> read;
        read.reserve( segments.size() );

        for ( const auto& [ length, special_tokens, joined ] : segments )
        {
            read.push_back( { length, special_tokens, joined } );
        }

        return impl_->tokenizer->encodeSegments( text, read );
    }

    std::string Tokenizer::decode( const std::vector<std::int32_t>& ids )
    {
        return impl_->tokenizer->decode( std::span<const std::int32_t>( ids ) );
    }

    std::string Tokenizer::tokenToString( std::int32_t token_id ) const
    {
        return impl_->tokenizer->tokenToString( token_id );
    }

    bool Tokenizer::isValidToken( std::int32_t token_id ) const
    {
        return impl_->tokenizer->isValidToken( token_id );
    }

    std::int64_t Tokenizer::vocabSize() const
    {
        return static_cast<std::int64_t>( impl_->tokenizer->getVocabSize() );
    }

    std::optional<std::int32_t> Tokenizer::bosTokenId() const
    {
        auto id = impl_->tokenizer->getBosTokenId();

        return id ? std::optional<std::int32_t>( static_cast<std::int32_t>( *id ) ) : std::nullopt;
    }

    std::optional<std::int32_t> Tokenizer::eosTokenId() const
    {
        auto id = impl_->tokenizer->getEosTokenId();

        return id ? std::optional<std::int32_t>( static_cast<std::int32_t>( *id ) ) : std::nullopt;
    }

    std::optional<std::int32_t> Tokenizer::padTokenId() const
    {
        auto id = impl_->tokenizer->getPadTokenId();

        return id ? std::optional<std::int32_t>( static_cast<std::int32_t>( *id ) ) : std::nullopt;
    }

    // ---- LlamaSession -------------------------------------------------------

    struct LlamaSession::Impl
    {
        std::unique_ptr<LlamaCudaBf16> model;
        SessionSampling sampling;
    };

    LlamaSession::LlamaSession( std::unique_ptr<Impl> impl ) : impl_( std::move( impl ) ) {}
    LlamaSession::~LlamaSession() = default;

    std::unique_ptr<LlamaSession> LlamaSession::load(
        const std::string& path, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& quantization, const std::string& kv_cache )
    {
        const std::filesystem::path weights = Mila::Core::pathFromUtf8( path );
        Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        applyQuantizationName( request, quantization, "LlamaModel.load" );

        auto impl = std::make_unique<Impl>();
        impl->model = loadWeightsFile<LlamaCudaBf16>( weights, request, namedKvCache( kv_cache, "LlamaModel.load" ),
            Mila::Core::utf8FromPath( weights.filename() ), device_index );
        impl->sampling = familySessionSampling( "llama" );

        return std::unique_ptr<LlamaSession>( new LlamaSession( std::move( impl ) ) );
    }

    std::unique_ptr<LlamaSession> LlamaSession::fromStore(
        const std::string& name, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& kv_cache )
    {
        const auto model = requireInstalledModel( name, ModelType::Llama );

        // Names no weight format, so the library loads the one the weights are stored in.
        const Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        auto impl = std::make_unique<Impl>();
        impl->model = loadInstalled<LlamaCudaBf16>( model, request, namedKvCache( kv_cache, name ), false, device_index );
        impl->sampling = storedSampling( model );

        return std::unique_ptr<LlamaSession>( new LlamaSession( std::move( impl ) ) );
    }

    GenerateResultInfo LlamaSession::generate(
        const std::vector<std::int32_t>& prompt_tokens,
        const std::function<void( std::int32_t )>& on_token,
        std::size_t max_new_tokens,
        std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
        std::optional<float> presence_penalty, std::optional<bool> thinking,
        std::optional<std::uint64_t> seed,
        std::stop_token stop )
    {
        if ( seed )
        {
            impl_->model->seedSampler( *seed );
        }

        GenerateParams params;
        params.max_new_tokens = static_cast<int>( max_new_tokens );
        params.reuse_kv_prefix = !seed.has_value();
        params.sampling = resolveSampling(
            impl_->sampling, thinking, temperature, top_k, top_p, presence_penalty );

        const GenerateResult result = impl_->model->generate(
            prompt_tokens, on_token, params, std::move( stop ) );

        return { std::string( to_string( result.status ) ), static_cast<std::int64_t>( result.reused_prompt_tokens ) };
    }

    LlamaConfigInfo LlamaSession::getConfig() const
    {
        const auto& cfg = impl_->model->getConfig();

        return LlamaConfigInfo{
            .vocab_size          = static_cast<std::int64_t>( cfg.getVocabSize() ),
            .max_sequence_length = static_cast<std::int64_t>( cfg.getMaxSequenceLength() ),
            .model_dim           = static_cast<std::int64_t>( cfg.getModelDim() ),
            .num_layers          = static_cast<std::int64_t>( cfg.getNumLayers() ),
            .num_heads           = static_cast<std::int64_t>( cfg.getNumHeads() ),
            .num_kv_heads        = static_cast<std::int64_t>( cfg.getNumKVHeads() ),
            .hidden_dim          = static_cast<std::int64_t>( cfg.getHiddenDimension() ),
            .rope_theta          = static_cast<double>( cfg.getRoPETheta() ),
        };
    }

    std::int64_t LlamaSession::contextLength() const
    {
        return static_cast<std::int64_t>( impl_->model->getDeploymentPlan().contextLength() );
    }

    std::string LlamaSession::kvCache() const
    {
        return kvCacheName( impl_->model->getDeploymentPlan() );
    }

    std::string LlamaSession::repr() const
    {
        return impl_->model->toString();
    }

    // ---- GemmaSession -------------------------------------------------------

    struct GemmaSession::Impl
    {
        std::unique_ptr<GemmaCudaBf16> model;
        SessionSampling sampling;
    };

    GemmaSession::GemmaSession( std::unique_ptr<Impl> impl ) : impl_( std::move( impl ) ) {}
    GemmaSession::~GemmaSession() = default;

    std::unique_ptr<GemmaSession> GemmaSession::load(
        const std::string& path, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& quantization, const std::string& kv_cache )
    {
        const std::filesystem::path weights = Mila::Core::pathFromUtf8( path );
        Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        applyQuantizationName( request, quantization, "GemmaModel.load" );

        auto impl = std::make_unique<Impl>();
        impl->model = loadWeightsFile<GemmaCudaBf16>( weights, request, namedKvCache( kv_cache, "GemmaModel.load" ),
            Mila::Core::utf8FromPath( weights.filename() ), device_index );
        impl->sampling = familySessionSampling( "gemma" );

        return std::unique_ptr<GemmaSession>( new GemmaSession( std::move( impl ) ) );
    }

    std::unique_ptr<GemmaSession> GemmaSession::fromStore(
        const std::string& name, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& kv_cache, bool draft_model )
    {
        const auto model = requireInstalledModel( name, ModelType::Gemma );

        // Names no weight format, so the library loads the one the weights are stored in.
        const Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        auto impl = std::make_unique<Impl>();
        impl->model = loadInstalled<GemmaCudaBf16>( model, request, namedKvCache( kv_cache, name ), draft_model, device_index );
        impl->sampling = storedSampling( model );

        return std::unique_ptr<GemmaSession>( new GemmaSession( std::move( impl ) ) );
    }

    GenerateResultInfo GemmaSession::generate(
        const std::vector<std::int32_t>& prompt_tokens,
        const std::function<void( std::int32_t )>& on_token,
        std::size_t max_new_tokens,
        std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
        std::optional<float> presence_penalty, std::optional<bool> thinking,
        std::optional<std::uint64_t> seed,
        std::stop_token stop )
    {
        if ( seed )
        {
            impl_->model->seedSampler( *seed );
        }

        GenerateParams params;
        params.max_new_tokens = static_cast<int>( max_new_tokens );
        params.reuse_kv_prefix = !seed.has_value();
        params.sampling = resolveSampling(
            impl_->sampling, thinking, temperature, top_k, top_p, presence_penalty );

        const GenerateResult result = impl_->model->generate(
            prompt_tokens, on_token, params, std::move( stop ) );

        return { std::string( to_string( result.status ) ), static_cast<std::int64_t>( result.reused_prompt_tokens ) };
    }

    GemmaConfigInfo GemmaSession::getConfig() const
    {
        const auto& cfg = impl_->model->getNetworkConfig();

        return GemmaConfigInfo{
            .vocab_size              = static_cast<std::int64_t>( cfg.getVocabSize() ),
            .max_sequence_length     = static_cast<std::int64_t>( cfg.getMaxSequenceLength() ),
            .model_dim               = static_cast<std::int64_t>( cfg.getModelDim() ),
            .num_layers              = static_cast<std::int64_t>( cfg.getNumLayers() ),
            .num_heads               = static_cast<std::int64_t>( cfg.getNumHeads() ),
            .num_kv_heads            = static_cast<std::int64_t>( cfg.getNumKVHeads() ),
            .head_dim                = static_cast<std::int64_t>( cfg.getHeadDim() ),
            .global_head_dim         = static_cast<std::int64_t>( cfg.getGlobalHeadDim() ),
            .hidden_dim              = static_cast<std::int64_t>( cfg.getHiddenDimension() ),
            .window                  = static_cast<std::int64_t>( cfg.getWindow() ),
            .rope_theta_local        = static_cast<double>( cfg.getRoPEThetaLocal() ),
            .rope_theta_global       = static_cast<double>( cfg.getRoPEThetaGlobal() ),
            .final_logit_softcapping = static_cast<double>( cfg.getFinalLogitSoftcapping() ),
        };
    }

    std::int64_t GemmaSession::contextLength() const
    {
        return static_cast<std::int64_t>( impl_->model->getDeploymentPlan().contextLength() );
    }

    std::string GemmaSession::kvCache() const
    {
        return kvCacheName( impl_->model->getDeploymentPlan() );
    }

    std::string GemmaSession::repr() const
    {
        return impl_->model->toString();
    }

    // ---- QwenSession --------------------------------------------------------

    struct QwenSession::Impl
    {
        std::unique_ptr<QwenCudaBf16> model;
        SessionSampling sampling;
    };

    QwenSession::QwenSession( std::unique_ptr<Impl> impl ) : impl_( std::move( impl ) ) {}
    QwenSession::~QwenSession() = default;

    std::unique_ptr<QwenSession> QwenSession::load(
        const std::string& path, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& quantization, const std::string& kv_cache )
    {
        const std::filesystem::path weights = Mila::Core::pathFromUtf8( path );
        Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        applyQuantizationName( request, quantization, "QwenModel.load" );

        auto impl = std::make_unique<Impl>();
        impl->model = loadWeightsFile<QwenCudaBf16>( weights, request, namedKvCache( kv_cache, "QwenModel.load" ),
            Mila::Core::utf8FromPath( weights.filename() ), device_index );
        impl->sampling = familySessionSampling( "qwen" );

        return std::unique_ptr<QwenSession>( new QwenSession( std::move( impl ) ) );
    }

    std::unique_ptr<QwenSession> QwenSession::fromStore(
        const std::string& name, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& kv_cache )
    {
        const auto model = requireInstalledModel( name, ModelType::Qwen );

        // Names no weight format, so the library loads the one the weights are stored in.
        const Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        auto impl = std::make_unique<Impl>();
        impl->model = loadInstalled<QwenCudaBf16>( model, request, namedKvCache( kv_cache, name ), false, device_index );
        impl->sampling = storedSampling( model );

        return std::unique_ptr<QwenSession>( new QwenSession( std::move( impl ) ) );
    }

    GenerateResultInfo QwenSession::generate(
        const std::vector<std::int32_t>& prompt_tokens,
        const std::function<void( std::int32_t )>& on_token,
        std::size_t max_new_tokens,
        std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
        std::optional<float> presence_penalty, std::optional<bool> thinking,
        std::optional<std::uint64_t> seed,
        std::stop_token stop )
    {
        if ( seed )
        {
            impl_->model->seedSampler( *seed );
        }

        GenerateParams params;
        params.max_new_tokens = static_cast<int>( max_new_tokens );
        params.reuse_kv_prefix = !seed.has_value();
        params.sampling = resolveSampling(
            impl_->sampling, thinking, temperature, top_k, top_p, presence_penalty );

        const GenerateResult result = impl_->model->generate(
            prompt_tokens, on_token, params, std::move( stop ) );

        return { std::string( to_string( result.status ) ), static_cast<std::int64_t>( result.reused_prompt_tokens ) };
    }

    QwenConfigInfo QwenSession::getConfig() const
    {
        const auto& cfg = impl_->model->getNetworkConfig();

        return QwenConfigInfo{
            .vocab_size              = static_cast<std::int64_t>( cfg.getVocabSize() ),
            .max_sequence_length     = static_cast<std::int64_t>( cfg.getMaxSequenceLength() ),
            .model_dim               = static_cast<std::int64_t>( cfg.getModelDim() ),
            .num_layers              = static_cast<std::int64_t>( cfg.getNumLayers() ),
            .num_heads               = static_cast<std::int64_t>( cfg.getNumHeads() ),
            .num_kv_heads            = static_cast<std::int64_t>( cfg.getNumKVHeads() ),
            .head_dim                = static_cast<std::int64_t>( cfg.getHeadDim() ),
            .hidden_dim              = static_cast<std::int64_t>( cfg.getHiddenDimension() ),
            .rope_theta              = static_cast<double>( cfg.getRoPETheta() ),
            .partial_rotary_factor   = static_cast<double>( cfg.getPartialRotaryFactor() ),
            .attention_output_gate   = cfg.hasAttentionOutputGate(),
            .full_attention_interval = static_cast<std::int64_t>( cfg.getFullAttentionInterval() ),
            .linear_num_key_heads    = static_cast<std::int64_t>( cfg.getLinearNumKeyHeads() ),
            .linear_num_value_heads  = static_cast<std::int64_t>( cfg.getLinearNumValueHeads() ),
            .linear_head_dim         = static_cast<std::int64_t>( cfg.getLinearHeadDim() ),
            .linear_conv_kernel_dim  = static_cast<std::int64_t>( cfg.getLinearConvKernelDim() ),
        };
    }

    std::int64_t QwenSession::contextLength() const
    {
        return static_cast<std::int64_t>( impl_->model->getDeploymentPlan().contextLength() );
    }

    std::string QwenSession::kvCache() const
    {
        return kvCacheName( impl_->model->getDeploymentPlan() );
    }

    std::string QwenSession::repr() const
    {
        return impl_->model->toString();
    }

    // ---- Qwen4Session -------------------------------------------------------

    struct Qwen4Session::Impl
    {
        std::unique_ptr<Qwen4CudaBf16> model;
        SessionSampling sampling;
    };

    Qwen4Session::Qwen4Session( std::unique_ptr<Impl> impl ) : impl_( std::move( impl ) ) {}
    Qwen4Session::~Qwen4Session() = default;

    std::unique_ptr<Qwen4Session> Qwen4Session::load(
        const std::string& path, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& quantization, const std::string& kv_cache )
    {
        const std::filesystem::path weights = Mila::Core::pathFromUtf8( path );
        Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        applyQuantizationName( request, quantization, "Qwen4Model.load" );

        auto impl = std::make_unique<Impl>();
        impl->model = loadWeightsFile<Qwen4CudaBf16>( weights, request, namedKvCache( kv_cache, "Qwen4Model.load" ),
            Mila::Core::utf8FromPath( weights.filename() ), device_index );
        impl->sampling = familySessionSampling( "qwen4" );

        return std::unique_ptr<Qwen4Session>( new Qwen4Session( std::move( impl ) ) );
    }

    std::unique_ptr<Qwen4Session> Qwen4Session::fromStore(
        const std::string& name, std::optional<std::int64_t> context_length, std::optional<std::int64_t> min_context_length,
        std::optional<int> device_index, const std::string& kv_cache, bool draft_model )
    {
        const auto model = requireInstalledModel( name, ModelType::Qwen4 );

        // Names no weight format, so the library loads the one the weights are stored in.
        const Deployment::Request request = sessionRequest( context_length, min_context_length, device_index );

        auto impl = std::make_unique<Impl>();
        impl->model = loadInstalled<Qwen4CudaBf16>( model, request, namedKvCache( kv_cache, name ), draft_model, device_index );
        impl->sampling = storedSampling( model );

        return std::unique_ptr<Qwen4Session>( new Qwen4Session( std::move( impl ) ) );
    }

    GenerateResultInfo Qwen4Session::generate(
        const std::vector<std::int32_t>& prompt_tokens,
        const std::function<void( std::int32_t )>& on_token,
        std::size_t max_new_tokens,
        std::optional<float> temperature, std::optional<int> top_k, std::optional<float> top_p,
        std::optional<float> presence_penalty, std::optional<bool> thinking,
        std::optional<std::uint64_t> seed,
        std::stop_token stop )
    {
        if ( seed )
        {
            impl_->model->seedSampler( *seed );
        }

        GenerateParams params;
        params.max_new_tokens = static_cast<int>( max_new_tokens );
        params.reuse_kv_prefix = !seed.has_value();
        params.sampling = resolveSampling(
            impl_->sampling, thinking, temperature, top_k, top_p, presence_penalty );

        const GenerateResult result = impl_->model->generate(
            prompt_tokens, on_token, params, std::move( stop ) );

        return { std::string( to_string( result.status ) ), static_cast<std::int64_t>( result.reused_prompt_tokens ) };
    }

    Qwen4ConfigInfo Qwen4Session::getConfig() const
    {
        const auto& cfg = impl_->model->getNetworkConfig();
        const auto& full_attention_layers = cfg.getFullAttentionLayers();

        return Qwen4ConfigInfo{
            .vocab_size               = static_cast<std::int64_t>( cfg.getVocabSize() ),
            .max_sequence_length      = static_cast<std::int64_t>( cfg.getMaxSequenceLength() ),
            .model_dim                = static_cast<std::int64_t>( cfg.getModelDim() ),
            .num_layers               = static_cast<std::int64_t>( cfg.getNumLayers() ),
            .num_heads                = static_cast<std::int64_t>( cfg.getNumHeads() ),
            .num_kv_heads             = static_cast<std::int64_t>( cfg.getNumKVHeads() ),
            .head_dim                 = static_cast<std::int64_t>( cfg.getHeadDim() ),
            .rope_theta               = static_cast<double>( cfg.getRoPETheta() ),
            .partial_rotary_factor    = static_cast<double>( cfg.getPartialRotaryFactor() ),
            .full_attention_layers    = { full_attention_layers.begin(), full_attention_layers.end() },
            .linear_num_key_heads     = static_cast<std::int64_t>( cfg.getLinearNumKeyHeads() ),
            .linear_num_value_heads   = static_cast<std::int64_t>( cfg.getLinearNumValueHeads() ),
            .linear_head_dim          = static_cast<std::int64_t>( cfg.getLinearHeadDim() ),
            .linear_conv_kernel_dim   = static_cast<std::int64_t>( cfg.getLinearConvKernelDim() ),
            .num_experts              = static_cast<std::int64_t>( cfg.getNumExperts() ),
            .experts_per_token        = static_cast<std::int64_t>( cfg.getTopKExperts() ),
            .expert_hidden_dim        = static_cast<std::int64_t>( cfg.getExpertHiddenDimension() ),
            .shared_expert_hidden_dim = static_cast<std::int64_t>( cfg.getSharedExpertHiddenDimension() ),
        };
    }

    std::int64_t Qwen4Session::contextLength() const
    {
        return static_cast<std::int64_t>( impl_->model->getDeploymentPlan().contextLength() );
    }

    std::string Qwen4Session::kvCache() const
    {
        return kvCacheName( impl_->model->getDeploymentPlan() );
    }

    std::optional<std::int64_t> Qwen4Session::expertsOnDevice() const
    {
        const auto experts = impl_->model->getDeploymentPlan().expertsOnDevice();

        return experts ? std::optional( static_cast<std::int64_t>( *experts ) ) : std::nullopt;
    }

    std::string Qwen4Session::repr() const
    {
        return impl_->model->toString();
    }
}
