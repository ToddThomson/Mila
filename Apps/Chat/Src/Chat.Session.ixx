/**
 * @file Chat.Session.ixx
 * @brief One chat session over one loaded model, driven by a front end and reporting through SessionEvents.
 *
 * Every instruct model runs through one Mila::Agents::Agent, which renders and reads it through its own template and
 * runs the calls it makes; the session words what the agent reports and keeps the measurements.
 */

export module Chat.Session;

import std;
export import Chat.Config;
export import Chat.ContextFloor;
export import Chat.Message;
export import Chat.RoundStats;
export import Chat.SessionEvents;
export import Chat.SystemPrompt;
import Chat.ConfigError;
import Chat.Footprint;
import Chat.MemoryHolder;
import Chat.ModelCatalog;
import Chat.ParsedResponse;
import Chat.Settings;
import Chat.TextChannel;
import Chat.ToolDecision;

import Mila;
import nlohmann.json;

namespace Mila::ChatApp
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Data;

    /**
     * @brief The model, the conversation and the settings, with every request a front end can make of them.
     *
     * It never draws and never reads input: what it has to say goes out through SessionEvents, and what a person
     * asks arrives as a call. Sentences about an operation that does work -- a load, a reload, an install -- are
     * the session's; a front end words its own commands, their usage and the settings it shows.
     */
    export class ChatSession
    {
    public:

        /**
         * @brief Construct a session from a fully-populated ChatConfig.
         *
         * Loads the system prompt only; the model is loaded by open() or loadConfiguredModel(), so a front end can
         * show something first.
         *
         * @throws std::runtime_error on system prompt load failure.
         * @throws ConfigError when the prompt's tools and the folder and network given do not go together.
         */
        ChatSession( ChatConfig config, SessionEvents& events )
            : config_( std::move( config ) ), events_( events )
        {
            loadSystemPrompt();

            // Set once: it goes with the session to every model it is given to.
            held_session_.onAsk( [this]( const Mila::Agents::ToolQuestion& question ) { return askAboutCall( question ); } );
            held_session_.withSystemPrompt( system_prompt_config_.system_prompt );
            useMiloTools();
        }

        ChatSession( const ChatSession& ) = delete;
        ChatSession& operator=( const ChatSession& ) = delete;

        /**
         * @brief Register a handler for a named tool.
         *
         * The handler receives the tool's arguments as a JSON object string
         * and returns a plain string result that is fed back to the model as
         * a Tool-role message. The name must match a ToolDefinition::name
         * loaded from the system prompt file; unregistered tool calls are
         * reported and return an error string to the model rather than throwing.
         */
        void registerTool( std::string name, std::function<std::string( const std::string& )> handler )
        {
            registerTool( std::move( name ), {},
                [handler = std::move( handler )]( const std::string& arguments, const Mila::Agents::ToolGrant& )
                {
                    return handler( arguments );
                } );
        }

        /**
         * @brief Register a handler for a named tool that touches files or the network, as its needs declare.
         *
         * Each call is given the session's grant narrowed to the needs (useGrant), and the handler opens files and
         * makes connections through it.
         */
        void registerTool( std::string name, Mila::Agents::ToolNeeds needs,
            std::function<std::string( const std::string&, const Mila::Agents::ToolGrant& )> handler )
        {
            const auto [handler_entry, added] = tool_handlers_.emplace(
                std::move( name ), std::pair{ needs, std::move( handler ) } );

            // Offered from the next response, whether or not a model is resident yet.
            if ( added )
            {
                if ( const auto tool = agentTool( handler_entry->first ) )
                {
                    session().withTool( *tool );
                }
            }
        }

        /**
         * @brief Load the configured model, reporting a failure into the session rather than out of it.
         *
         * The commands that fix a failed load are all inside the session, which is perfectly able to run with
         * nothing loaded. Leaving instead is what once turned a readable "context_length must be greater than
         * zero" into an abort.
         *
         * @return False when nothing is resident afterwards.
         */
        bool open()
        {
            if ( config_.model_name.empty() )
            {
                return false;
            }

            try
            {
                loadConfiguredModel();

                return true;
            }
            catch ( const std::exception& error )
            {
                events_.error( std::format( "Could not load {}: {}", config_.model_name, error.what() ) );

                releaseModel();

                // An empty name IS the no-model state, tested in both places that ask.
                config_.model_name.clear();

                return false;
            }
        }

        /**
         * @brief Load the configured tokenizer and model.
         *
         * @throws std::exception when the model cannot be loaded; the caller decides how that is said.
         */
        void loadConfiguredModel()
        {
            loadActiveModel();
        }

        /**
         * @brief Answer one user turn, through as many tool rounds as it takes, up to Chat's four.
         *
         * @return False, doing nothing, when no model is resident: every generation path dereferences the model.
         */
        bool respond( std::string text )
        {
            if ( !modelIsResident() )
            {
                return false;
            }

            {
                // A fresh source per turn, so a stop asked for during one reply never ends the next.
                std::lock_guard<std::mutex> lock( stop_mutex_ );
                stop_src_ = std::stop_source{};
            }

            memory_holder_.hold( agent_->model().model().getDeviceId() );

            // Every reply streams: the template's reader routes each piece to its channel as it arrives.
            events_.turnBegan( true );

            std::string response;
            response.reserve( 4096 );

            try
            {
                generateResponse( text, response );
            }
            catch ( const DeviceOutOfMemoryError& )
            {
                // The agent left the conversation as it was and the model loaded, so the person can simply send it again.
                memory_holder_.releaseAfterBackstop();
                events_.turnEnded( turn_display_.value_or( ParsedResponse{} ), response );
                events_.error( "Another application is using the GPU's memory, so Mila could not answer. "
                    "Your message was not added to the conversation; send it again once that application is done." );

                return true;
            }

            memory_holder_.releaseAfterBackstop();
            events_.turnEnded( turn_display_.value_or( ParsedResponse{} ), response );

            return true;
        }

        /**
         * @brief Stop the reply in flight; it ends as cancelled. Callable from any thread.
         *
         * The library ends a generate with GenerateStatus::ClientCancelled on the next decode step. A tool call
         * not yet run is not run.
         */
        void stop()
        {
            std::lock_guard<std::mutex> lock( stop_mutex_ );
            stop_src_.request_stop();
        }

        /// Clear the conversation, keeping the system prompt.
        void newConversation()
        {
            clearHistory();
        }

        /// Replace the conversation so far with a summary, now, whatever its length.
        void compactConversation()
        {
            if ( !agent_ )
            {
                events_.info( "No model is loaded." );

                return;
            }

            const std::stop_token stop_token = [this]
                {
                    std::lock_guard<std::mutex> lock( stop_mutex_ );
                    stop_src_ = std::stop_source{};

                    return stop_src_.get_token();
                }();

            const Mila::Agents::CompactionOutcome outcome = agent_->compact(
                [this]( const Mila::Agents::AgentEvent& event ) { reportCompaction( event ); }, stop_token );

            if ( outcome == Mila::Agents::CompactionOutcome::NothingToReplace )
            {
                events_.info( "There is nothing to compact yet." );
            }
        }

        /**
         * @brief How far each response may run from the next on; with none, Chat's own: its tool rounds and, when one
         *        is set, a reply of max_new_tokens across them.
         */
        void useLimits( std::optional<Mila::Agents::AgentLimits> limits )
        {
            limits_ = std::move( limits );
        }

        /// The rules every tool call passes from the next call on; with none set, every call is asked about.
        void useToolRules( Mila::Agents::ToolRules rules )
        {
            session().withRules( std::move( rules ) );
        }

        /// The most a tool call may reach from the next call on -- folders and the network; with none, nothing.
        void useGrant( Mila::Agents::ToolGrant grant )
        {
            session().withGrant( std::move( grant ) );
        }

        /**
         * @brief Use another system prompt file, and the tools it describes, from the next response on.
         *
         * The model stays resident: the session is given the file's prompt and offers only the tools the file
         * describes and a handler runs. The history is kept; a front end that changes prompt starts a conversation.
         *
         * @throws std::runtime_error when the file cannot be read as a system prompt.
         */
        void useSystemPrompt( const std::filesystem::path& path )
        {
            system_prompt_config_ = SystemPromptLoader::load( path );
            config_.system_prompt_path = path;

            session().withSystemPrompt( system_prompt_config_.system_prompt );
            offerTools();
        }

        /// Stop offering a tool from the next response on, as though its handler had never been registered.
        void unregisterTool( const std::string& name )
        {
            if ( tool_handlers_.erase( name ) > 0 )
            {
                offerTools();
            }
        }

        /**
         * @brief Replace the conversation with one held earlier, keeping this session's system prompt.
         *
         * The next turn prefills it whole. Tools allowed in the conversation it replaces are asked about again.
         *
         * @param turns The conversation as history() held it, without its system turn.
         */
        void openConversation( std::vector<ChatMessage> turns )
        {
            std::erase_if( turns, []( const ChatMessage& turn ) { return turn.role == MessageRole::System; } );

            session().openConversation( std::move( turns ) );
        }

        /**
         * @brief Reseed the sampler. The sampler belongs to the model, so there is nothing to seed until one is resident.
         *
         * @return False when no model is resident.
         */
        bool seed( std::uint64_t seed )
        {
            if ( !modelIsResident() )
            {
                return false;
            }

            agent_->model().model().seedSampler( seed );

            return true;
        }

        /**
         * @brief Set the display-detail level and sync the live log level.
         *
         * Detail All raises the console log level to Info (showing load dumps and
         * INFO logging); lower levels keep it quiet at Warning.
         */
        void setDetail( DetailLevel level )
        {
            config_.detail = level;

            Logging::Logger::defaultLogger().setLevel( level == DetailLevel::All
                ? Logging::LogLevel::Info
                : Logging::LogLevel::Warning );
        }

        /**
         * @brief Switch the reasoning channel. Toggling it does not reload weights.
         *
         * @return False when the model has no reasoning channel: a preference cannot give a model a channel it
         *         was not trained with, and reporting one as enabled is how a session once advertised an effort
         *         level for Llama.
         */
        bool setThinking( bool on )
        {
            if ( !config_.thinking_capable )
            {
                return false;
            }

            config_.show_thinking = on;
            applyTemplateVariables();

            return true;
        }

        /// @return False where the template's thinking has no levels, or does not list this one.
        bool setThinkingEffort( std::string_view level )
        {
            const auto* effort = effortVariable();

            if ( effort == nullptr || !std::ranges::contains( effort->values, level ) )
            {
                return false;
            }

            config_.thinking_effort = std::string( level );
            applyTemplateVariables();

            return true;
        }

        // The sampling knobs, each read per generate call. Empty returns a knob to the model's own setting; the
        // bounds are the sampler's, and a front end refuses a value outside them before it gets here.
        void setTemperature( std::optional<float> value ) { config_.temperature = value; }
        void setTopK( std::optional<int> value ) { config_.top_k = value; }
        void setTopP( std::optional<float> value ) { config_.top_p = value; }
        void setPresencePenalty( std::optional<float> value ) { config_.presence_penalty = value; }

        /**
         * @brief `/model load <name> [quantization]`: load a model, clearing the conversation.
         *
         * Quantizing on load is a deployment choice, not an identity: it lets BF16 weights too large for the card
         * run anyway. Pre-quantized weights are a different model with its own name, and refuse it.
         */
        void loadModel( std::string_view requested_name, std::optional<Dnn::WeightQuantization> requested_quantization )
        {
            // Folded before the comparison below, so `/model load LLAMA-3.2-3B-INSTRUCT-FP4`
            // against that same model resident is recognised rather than reloaded.
            const std::string name = foldModelName( requested_name );

            if ( isCurrentModel( name, requested_quantization ) )
            {
                events_.info( std::format( "{} is already loaded.", modelName() ) );

                return;
            }

            try
            {
                switchModel( name, requested_quantization );
            }
            catch ( const std::exception& error )
            {
                // The session keeps its working model: resolution happens before the current one
                // is released.
                events_.error( error.what() );
            }
        }

        /// Install a published model; a session that opened with nothing resident then loads it.
        void installModel( const std::string& name )
        {
            bool installed = false;

            try
            {
                const auto progress = [this]( std::uint64_t received, std::uint64_t total )
                    {
                        events_.installProgress( received, total );
                    };

                for ( const auto& line : Mila::ChatApp::installModel( name, progress ) )
                {
                    events_.info( line );
                }

                installed = true;
            }
            catch ( const std::exception& error )
            {
                // A failed install must leave the session on its working model, so this reports
                // and returns rather than propagating.
                events_.error( std::format( "Install failed: {}", error.what() ) );
            }

            // Bootstrap: a session that opened with nothing resident wants the model it just
            // installed. Reported separately from the install because a load that fails here has
            // not failed the install, and saying so would send the user to fix the wrong thing.
            if ( installed && !modelIsResident() )
            {
                try
                {
                    switchModel( name );
                }
                catch ( const std::exception& error )
                {
                    events_.error( std::format(
                        "Installed, but loading it failed: {}", error.what() ) );
                }
            }
        }

        void removeModel( const std::string& name )
        {
            try
            {
                for ( const auto& line : Mila::ChatApp::removeModel( name ) )
                {
                    events_.info( line );
                }
            }
            catch ( const std::exception& error )
            {
                events_.error( std::format( "Remove failed: {}", error.what() ) );
            }
        }

        /**
         * @brief Set the context to an explicit length and rebuild the model there.
         *
         * Refused rather than clamped below the floor: a context too short for the turn loads
         * perfectly well and then truncates every round, which is exactly the failure Gemma's
         * compiled 512 default produced for anyone with no config file.
         *
         * The number is passed through exactly. Rounding a requested 8000 up to the 1024 grid the
         * auto scan reports on would be the silent device override ChatConfiguration.md section 6
         * rules out: a user who writes 8192 gets 8192, and one who writes 8000 gets 8000.
         */
        void setContextLength( std::size_t length )
        {
            const ContextFloor floor = contextFloor();

            if ( floor.minimum > 0 && length < floor.minimum )
            {
                events_.error( std::format(
                    "{} is below this session's minimum of {}: the transcript renders to {} "
                    "tokens{}, and an answer needs room after it.",
                    length, floor.minimum, floor.transcript,
                    floor.reasoning > 0
                        ? std::format( " with {} budgeted for reasoning", floor.reasoning )
                        : std::string{} ) );

                events_.info(
                    "  A new conversation has no transcript to hold, and a lower thinking effort budgets less "
                    "for reasoning." );

                return;
            }

            reloadAtContext( length, false );
        }

        /**
         * @brief Measure the largest context that fits this card and rebuild there.
         */
        void setAutomaticContext()
        {
            if ( !modelIsResident() )
            {
                // Nothing to measure: auto is a question about a model's footprint, and the flag
                // is what makes the next load ask it.
                config_.context_is_automatic = true;
                config_.configured_context_length = 0;
                config_.context_origin =
                    std::string( layerName( SettingsLayer::SessionOverride ) );

                events_.info(
                    "Context set to auto; it is measured when a model loads." );

                return;
            }

            // Released before the load plans, not after: the planner reads the device's free memory,
            // so planning with this model resident would describe a card that still holds it.
            const std::string name = modelName();

            releaseModel();

            const std::size_t previous_length = config_.context_length;
            const bool previous_automatic = config_.context_is_automatic;
            const std::size_t previous_configured = config_.configured_context_length;
            const std::string previous_origin = config_.context_origin;

            config_.context_is_automatic = true;
            config_.configured_context_length = 0;
            config_.context_origin = std::string( layerName( SettingsLayer::SessionOverride ) );

            try
            {
                loadActiveModel();

                events_.info( std::format(
                    "Context {} is now re-measured on each load.", config_.context_length ) );

                return;
            }
            catch ( const std::exception& error )
            {
                events_.error( std::format( "Could not reload {}: {}", name, error.what() ) );
            }

            // The model was released to plan, so put it back at the context the session already had
            // rather than leaving the session empty.
            config_.context_length = previous_length;
            config_.context_is_automatic = previous_automatic;
            config_.configured_context_length = previous_configured;
            config_.context_origin = previous_origin;

            try
            {
                loadActiveModel();
            }
            catch ( const std::exception& error )
            {
                events_.error( std::format(
                    "Could not reload {} at context {}: {}", name, previous_length, error.what() ) );

                releaseModel();
                config_.model_name.clear();
            }
        }

        // ── What a front end reads ────────────────────────────────────────────

        const ChatConfig& config() const noexcept { return config_; }

        const std::string& modelName() const noexcept { return config_.model_name; }

        /// True once weights are actually on the device, which the session config cannot say --
        /// it names the model that will be loaded as readily as the one that is.
        bool modelIsResident() const
        {
            return agent_ != nullptr;
        }

        /**
         * @brief True when the named model is the one already resident in memory, so a
         *        switch would be a no-op reload.
         */
        bool isCurrentModel(
            const std::string& name, std::optional<Dnn::WeightQuantization> requested ) const
        {
            // The name identifies the weights exactly -- it is unique across the store, which
            // the family/size/precision triple never was. Quantization still counts, because
            // one set of weights can be deployed at more than one.
            return modelIsResident()
                && config_.model_name == name
                && ( !requested.has_value() || *requested == config_.quantization_mode );
        }

        /// The store's spelling of a name a person typed, or the name as typed when the store does not hold it.
        static std::string foldModelName( std::string_view requested_name )
        {
            return InstalledModel::find( requested_name )
                .transform( []( const InstalledModel& model ) { return model.name(); } )
                .value_or( std::string( requested_name ) );
        }

        /// The plan the resident model was loaded with, rather than a second derivation of it.
        const std::optional<Deployment::Plan>& deploymentPlan() const noexcept { return deployment_plan_; }

        /// The tools the system prompt describes, registered or not.
        const std::vector<ToolDefinition>& tools() const noexcept { return system_prompt_config_.tools; }

        /// The conversation, without the system prompt; held across a reload, when no model is resident.
        std::span<const ChatMessage> history() const noexcept
        {
            return session().conversation();
        }

        /// The most recent turn's rounds, in the order they ran.
        const std::vector<RoundStats>& lastTurnRounds() const noexcept { return last_turn_rounds_; }

        /**
         * @brief How the last round of the turn ended, or Success when nothing has run.
         *
         * The last round is the one that produced the answer: a tool round trip finishes its
         * first round early by design, and reporting that as the turn's outcome would call a
         * complete answer truncated.
         */
        GenerateStatus finishStatus() const
        {
            return last_turn_rounds_.empty()
                ? GenerateStatus::Success
                : last_turn_rounds_.back().finish_status;
        }

        /**
         * @brief The template's effort variable, with the levels it lists and its default; null where the loaded
         *        model's template has none, or nothing is loaded.
         */
        const Mila::Dnn::Conversation::TemplateVariable* effortVariable() const
        {
            if ( !agent_ )
            {
                return nullptr;
            }

            for ( const auto& variable : agent_->model().protocol()->templateVariables() )
            {
                if ( variable.name == "reasoning_effort" )
                {
                    return &variable;
                }
            }

            return nullptr;
        }

        /// The levels as a person reads them: "low, medium or xhigh".
        static std::string effortLevelList( const Mila::Dnn::Conversation::TemplateVariable& effort )
        {
            std::string list;

            for ( std::size_t index = 0; index < effort.values.size(); ++index )
            {
                list += index == 0 ? "" : ( index + 1 == effort.values.size() ? " or " : ", " );
                list += effort.values[ index ];
            }

            return list;
        }

        /// The level the next turn renders with: the one asked for where the template lists it, else its default.
        std::string effortInEffect() const
        {
            const auto* effort = effortVariable();

            if ( effort == nullptr )
            {
                return {};
            }

            return std::ranges::contains( effort->values, config_.thinking_effort )
                ? config_.thinking_effort
                : effort->default_value;
        }

        /**
         * @brief The smallest context this session could hold a turn in.
         *
         * Derived rather than compiled, because every part is something the session already knows:
         * what the transcript renders to, what the reasoning budget will claim, and room to answer.
         * A constant 512 or 1024 would be a figure the user has to take on faith, and would be
         * wrong in both directions -- too small for a Gemma turn at high effort, too large for a
         * short-context model on a card with no room for more.
         */
        ContextFloor contextFloor() const
        {
            ContextFloor floor;

            if ( !agent_ )
            {
                return floor;
            }

            // The transcript as the next turn renders it, so the system prompt and the template's own control
            // tokens are both counted -- the two a hand-written floor would have forgotten. That turn has a user
            // message, which is also what makes the history renderable at all: Qwen's template refuses a
            // transcript with no user turn.
            floor.transcript = static_cast<std::size_t>( agent_->promptTokens() );

            floor.reasoning = ( config_.show_thinking && config_.thinking_capable ) ? kReasoningRoomTokens : 0;

            floor.minimum = floor.transcript + floor.reasoning + kAnswerHeadroomTokens;

            return floor;
        }

    private:

        /// Rounds in one turn: the four Chat has run since it first ran tools, a number no measurement has set.
        static constexpr int kToolRounds = 4;

        /// Room the context floor leaves for reasoning while thinking is on: what Chat's former middle effort level
        /// budgeted, kept as one number for every level. No measurement set it.
        static constexpr std::size_t kReasoningRoomTokens = 512;

        /// The context a fixed-context session opens at when no layer names one.
        static constexpr std::size_t kDefaultContextLength = 4096;

        // Above the longest thinking-off summary measured, from a small sample (Agents/Compaction.md, decision 8).
        static constexpr dim_t kSummaryTokens = 6000;

        /// The resident agent's session, or the one held while nothing is resident.
        Mila::Agents::Session& session() noexcept
        {
            return agent_ ? agent_->session() : held_session_;
        }

        const Mila::Agents::Session& session() const noexcept
        {
            return agent_ ? agent_->session() : held_session_;
        }

        /// The session, conversation and all, is kept across a reload, and while nothing is resident.
        void releaseModel()
        {
            if ( agent_ )
            {
                held_session_ = std::move( *agent_ ).release();
                agent_.reset();
            }

            deployment_plan_.reset();
        }

        bool stopRequested() const
        {
            std::lock_guard<std::mutex> lock( stop_mutex_ );

            return stop_src_.stop_requested();
        }

        static Mila::Agents::ToolAnswer toolAnswer( ToolDecision decision ) noexcept
        {
            switch ( decision )
            {
                case ToolDecision::AllowOnce:
                    return Mila::Agents::ToolAnswer::Once;

                case ToolDecision::AllowConversation:
                    return Mila::Agents::ToolAnswer::ForConversation;

                case ToolDecision::Deny:
                    break;
            }

            return Mila::Agents::ToolAnswer::Deny;
        }

        /**
         * @brief The tools worth telling the model about: those with a registered handler.
         *
         * Describing an unhandled tool primes the model to emit a call it will never get a
         * result for.
         */
        std::vector<ToolDefinition> activeTools() const
        {
            std::vector<ToolDefinition> active;

            for ( const auto& tool : system_prompt_config_.tools )
            {
                if ( tool_handlers_.contains( tool.name ) || milo_tools_.contains( tool.name ) )
                    active.push_back( tool );
            }

            return active;
        }

        /// The session offers exactly the tools the system prompt describes and a handler runs.
        void offerTools()
        {
            Mila::Agents::Session& offering = session();

            offering.withoutTools();

            for ( const auto& tool : activeTools() )
            {
                offering.withTool( *agentTool( tool.name ) );
            }
        }

        /// A tool the system prompt describes and a handler runs, as the agent offers it; nothing for any other name.
        std::optional<Mila::Agents::Tool> agentTool( const std::string& name ) const
        {
            if ( const auto provided = milo_tools_.find( name ); provided != milo_tools_.end() )
            {
                return provided->second;
            }

            const auto definition = std::ranges::find( system_prompt_config_.tools, name, &ToolDefinition::name );
            const auto handler = tool_handlers_.find( name );

            if ( definition == system_prompt_config_.tools.end() || handler == tool_handlers_.end() )
            {
                return std::nullopt;
            }

            Mila::Agents::Tool tool{
                definition->name,
                definition->description,
                parametersJson( *definition ),
                [run = handler->second.second]( std::string_view arguments, const Mila::Agents::ToolGrant& grant, std::stop_token )
                {
                    return run( std::string( arguments ), grant );
                } };

            tool.needs = handler->second.first;

            return tool;
        }

        /// A tool's arguments as the JSON Schema object a request writes, keys in that order.
        static std::string parametersJson( const ToolDefinition& tool )
        {
            nlohmann::ordered_json properties = nlohmann::ordered_json::object();

            for ( const auto& [name, property] : tool.parameters.properties )
            {
                properties[ name ] = { { "type", property.type }, { "description", property.description } };
            }

            nlohmann::ordered_json parameters = nlohmann::ordered_json::object();
            parameters[ "type" ] = tool.parameters.type;
            parameters[ "properties" ] = std::move( properties );
            parameters[ "required" ] = tool.parameters.required;

            return parameters.dump();
        }

        /// A round's reasoning and text join the turn's display, in the order the rounds ran.
        void appendToTurnDisplay( const Mila::Dnn::Conversation::Reply& reply )
        {
            ParsedResponse& display = turn_display_.has_value() ? *turn_display_ : turn_display_.emplace();

            const auto append = []( std::string& into, const std::string& part )
                {
                    if ( part.empty() )
                    {
                        return;
                    }

                    into += into.empty() ? "" : "\n\n";
                    into += part;
                };

            append( display.thinking, reply.reasoning );
            append( display.answer, reply.content );
        }

        /**
         * @brief A round as the console measures it: when its first token came, how fast the
         *        rest followed, and where it stalled.
         *
         * Timed here, in the consumer, from the agent's events: the agent reports that a token arrived, never how
         * long it took.
         */
        class RoundTimer
        {
        public:

            void begin( std::optional<dim_t> budget )
            {
                start_ = std::chrono::high_resolution_clock::now();
                first_ = start_;
                last_ = start_;
                count_ = 0;
                budget_ = budget;
                gaps_ms_.clear();
                gaps_ms_.reserve( 4096 );
            }

            void token()
            {
                const auto now = std::chrono::high_resolution_clock::now();

                if ( count_ == 0 )
                    first_ = now;
                else
                    gaps_ms_.push_back( std::chrono::duration<float, std::milli>( now - last_ ).count() );

                last_ = now;
                ++count_;
            }

            RoundStats stats( GenerateStatus status ) const
            {
                RoundStats round_stats;
                round_stats.finish_status = status;
                round_stats.token_budget = budget_ ? static_cast<std::size_t>( *budget_ ) : 0;
                round_stats.tokens_generated = count_;
                round_stats.prefill_time_ms = std::chrono::duration<float, std::milli>( first_ - start_ ).count();

                const int decode_tokens = count_ > 0 ? count_ - 1 : 0;
                const float decode_ms = std::chrono::duration<float, std::milli>( last_ - first_ ).count();

                round_stats.decode_tokens_per_second = ( decode_ms > 0.0f && decode_tokens > 0 )
                    ? static_cast<float>( decode_tokens ) / ( decode_ms / 1000.0f )
                    : 0.0f;

                if ( !gaps_ms_.empty() )
                {
                    std::vector<float> ordered( gaps_ms_ );
                    const std::size_t mid = ordered.size() / 2;
                    std::nth_element( ordered.begin(), ordered.begin() + mid, ordered.end() );
                    round_stats.median_gap_ms = ordered[ mid ];

                    const std::size_t p99_index = ( ordered.size() * 99 ) / 100;
                    std::nth_element( ordered.begin(), ordered.begin() + p99_index, ordered.end() );
                    round_stats.p99_gap_ms = ordered[ p99_index ];

                    const auto max_it = std::max_element( gaps_ms_.begin(), gaps_ms_.end() );
                    round_stats.max_gap_ms = *max_it;
                    // +1: gap i sits between token i and token i+1 of the round.
                    round_stats.max_gap_token_index = static_cast<int>( max_it - gaps_ms_.begin() ) + 1;

                    const float stall_floor = std::max( 2.5f * round_stats.median_gap_ms, 40.0f );

                    for ( const float gap : gaps_ms_ )
                    {
                        if ( gap > stall_floor )
                        {
                            ++round_stats.stall_count;
                            round_stats.stall_total_ms += gap;
                        }
                    }
                }

                return round_stats;
            }

        private:

            std::chrono::high_resolution_clock::time_point start_;
            std::chrono::high_resolution_clock::time_point first_;
            std::chrono::high_resolution_clock::time_point last_;
            int count_{ 0 };
            std::optional<dim_t> budget_;
            std::vector<float> gaps_ms_;
        };

        /**
         * @brief Answer one message through the agent, reporting what it does as this session's events.
         *
         * @param response The model's output verbatim, every round's, with the results written between them as the
         *                 template writes them -- what the console's stream check compares the display against.
         */
        void generateResponse( const std::string& text, std::string& response )
        {
            turn_display_.reset();

            // Before the room check below, so a turn with no room to generate reports no rounds rather than the last
            // turn's.
            last_turn_rounds_.clear();

            const std::stop_token stop_token = [this]
                {
                    std::lock_guard<std::mutex> lock( stop_mutex_ );

                    return stop_src_.get_token();
                }();

            // The user's own knobs; the agent sets each one left empty at the publisher's for the thinking in effect.
            agent_->session().withSampling(
                Mila::Agents::SamplingOverride{ config_.temperature, config_.top_k, config_.top_p, config_.presence_penalty } );
            agent_->session().withLimits( limits_.value_or(
                Mila::Agents::AgentLimits{ .rounds = kToolRounds,
                    .reply_tokens = config_.max_new_tokens.transform( []( std::size_t tokens ) { return static_cast<dim_t>( tokens ); } ) } ) );

            const Mila::Dnn::Conversation::Protocol& protocol = *agent_->model().protocol();
            RoundTimer timer;

            const Mila::Agents::Response answered = agent_->respond( text,
                [&]( const Mila::Agents::AgentEvent& event )
                {
                    using Kind = Mila::Agents::AgentEvent::Kind;

                    switch ( event.kind )
                    {
                        case Kind::RoundBegan:
                            events_.roundBegan();
                            timer.begin( event.budget );
                            break;

                        case Kind::Token:
                            timer.token();
                            events_.tokenGenerated();
                            response += event.text;
                            break;

                        case Kind::ReasoningOpened:
                            events_.thoughtBreak();
                            break;

                        case Kind::Reasoning:
                            events_.text( TextChannel::Thought, event.text );
                            break;

                        case Kind::ReasoningClosed:
                            events_.thoughtClosed();
                            break;

                        case Kind::Answer:
                            events_.text( TextChannel::Answer, event.text );
                            break;

                        case Kind::ToolCallOpened:
                            events_.toolCallOpened();
                            break;

                        case Kind::ToolCalled:
                            events_.toolCalled( *event.call, event.text, event.is_error );
                            response += protocol.formatToolResult( event.call->name, event.text ).text;
                            break;

                        case Kind::MalformedToolCall:
                            // A call the template's grammar could not read is said, never dropped: the model meant
                            // to call something.
                            events_.error( std::format( "[tool call not understood: {}]", event.text ) );
                            break;

                        case Kind::RoundEnded:
                            endRound( timer, event );
                            break;

                        case Kind::CompactionBegan:
                        case Kind::Compacted:
                        case Kind::CompactionFailed:
                            reportCompaction( event );
                            break;

                        // A recovery is silent; an ending is said (RepetitionGuard.md 6).
                        case Kind::LoopInterrupted:
                            if ( event.ends_response )
                            {
                                events_.info( event.call_cycle
                                    ? "Stopped: the model kept making the same call."
                                    : "Stopped: the model kept repeating itself." );
                            }

                            break;
                    }
                },
                stop_token );

            if ( answered.rounds == 0 && answered.status == GenerateStatus::ContextOverflow )
            {
                events_.info( std::format(
                    "The prompt is {} tokens and the context is {}, so there is no room to "
                    "answer. Start a new conversation, or choose a longer context.",
                    agent_->promptTokens( text ), config_.context_length ) );
            }
        }

        void reportCompaction( const Mila::Agents::AgentEvent& event )
        {
            using Kind = Mila::Agents::AgentEvent::Kind;

            if ( event.kind == Kind::CompactionBegan )
            {
                events_.info( std::format( "The conversation holds {} tokens, so it is being compacted.", *event.tokens_before ) );
            } else if ( event.kind == Kind::Compacted ) {
                events_.info( event.text.empty() && event.dropped_turns > 0
                    ? std::format( "The {} oldest turns were dropped unread, taking the conversation from {} tokens to {}.",
                        event.dropped_turns, *event.tokens_before, *event.tokens_after )
                    : std::format( "Compacted from {} tokens to {}.", *event.tokens_before, *event.tokens_after ) );
            } else {
                events_.info( std::format( "The conversation could not be compacted: {}.", event.text ) );
            }
        }

        /// A round's measurements, and its reasoning and text for the turn's display.
        void endRound( const RoundTimer& timer, const Mila::Agents::AgentEvent& event )
        {
            const Mila::Dnn::Conversation::Reply& reply = *event.reply;

            RoundStats round_stats = timer.stats( event.status );

            round_stats.reasoning_tokens = reply.reasoning.empty()
                ? 0
                : static_cast<int>( agent_->model().tokenizer().encodeData( reply.reasoning ).size() );

            // The agent answers a round's calls when the round finished them, as it says the reason in status.
            const bool answers_calls = !reply.tool_calls.empty() && !activeTools().empty()
                && event.status == GenerateStatus::Success && !stopRequested();

            if ( answers_calls )
            {
                round_stats.ended_in_tool_call = true;

                for ( const auto& call : reply.tool_calls )
                {
                    round_stats.tool_name += round_stats.tool_name.empty() ? "" : ", ";
                    round_stats.tool_name += call.name;
                }
            }

            events_.roundEnded( round_stats );
            appendToTurnDisplay( reply );
            last_turn_rounds_.push_back( std::move( round_stats ) );
        }

        /// The agent asks the person through this session's events, which a front end answers.
        Mila::Agents::ToolAnswer askAboutCall( const Mila::Agents::ToolQuestion& question )
        {
            // The gate counts "for this conversation" as once for these, so it is not offered (ToolCalling.md 3.3).
            const bool acts = question.needs.writes_files || question.needs.uses_network || question.needs.runs_programs;
            const bool offers_conversation = !question.needs.uses_network && !( !question.exposure.empty() && acts );

            return toolAnswer( events_.approveToolCall( ToolCall{ std::string( question.name ), std::string( question.arguments ) },
                reachOf( question.grant ), hasRead( question.exposure ), offers_conversation ) );
        }

        /// What the conversation has read from outside, the newest three by their summary lines, then how many more.
        std::vector<std::string> hasRead( std::span<const Mila::Agents::ExposureSource> exposure ) const
        {
            std::vector<std::string> lines;

            for ( auto source = exposure.rbegin(); source != exposure.rend() && lines.size() < 3; ++source )
            {
                // A conversation reopened from before what it read was kept knows only the tool.
                lines.push_back( source->arguments.empty() ? source->tool
                    : formatToolSummary( tools(), source->tool, source->arguments ) );
            }

            if ( exposure.size() > lines.size() )
            {
                lines.push_back( std::format( "and {} more", exposure.size() - lines.size() ) );
            }

            return lines;
        }

        /// What a call could reach, from its grant as the gate narrowed it to the tool, a line each.
        static std::vector<std::string> reachOf( const Mila::Agents::ToolGrant& grant )
        {
            std::vector<std::string> reach;

            for ( const Mila::Agents::GrantFolder& folder : grant.folders() )
            {
                const std::u8string path = folder.folder.u8string();

                reach.push_back( std::format( "Can {} files in {}",
                    folder.access == Mila::Agents::FolderAccess::ReadWrite ? "read and change" : "read",
                    std::string( path.begin(), path.end() ) ) );
            }

            if ( grant.network() )
            {
                reach.emplace_back( "Can connect to public web addresses" );
            }

            return reach;
        }

        /**
         * @brief Take the tools Mila::Agents provides that the prompt names, and the grant they work through.
         *
         * A folder or network given to no tool is refused as a prompt's tool with neither is: either would otherwise
         * leave a person thinking a session can do what it cannot. Limits become none, as a tool's work takes more
         * rounds than Chat's four: listing, reading and editing leave one to answer in.
         *
         * @throws ConfigError saying which option or prompt is missing.
         */
        void useMiloTools()
        {
            std::vector<Mila::Agents::Tool> provided = Mila::Agents::FileTools::tools();
            provided.push_back( Mila::Agents::WebPageReader::tool() );

            bool names_file_tool = false;
            bool names_web_tool = false;

            for ( ToolDefinition& named : system_prompt_config_.tools )
            {
                if ( !named.named )
                {
                    continue;
                }

                const auto tool = std::ranges::find( provided, named.name, &Mila::Agents::Tool::name );

                if ( tool == provided.end() )
                {
                    throw ConfigError( std::format( "The prompt names a tool Mila Chat does not have: {}.", named.name ) );
                }

                if ( tool->needs.uses_network && !config_.tool_web )
                {
                    throw ConfigError( std::format( "The prompt offers {}, which reads web pages. Add --web to allow it.", named.name ) );
                }

                if ( !tool->needs.uses_network && !config_.tool_folder )
                {
                    throw ConfigError( std::format( "The prompt offers {}, which works in a folder. Add --folder <path>.", named.name ) );
                }

                names_web_tool = names_web_tool || tool->needs.uses_network;
                names_file_tool = names_file_tool || !tool->needs.uses_network;

                named.description = tool->description;
                named.summary = tool->summary;
                milo_tools_.insert_or_assign( named.name, *tool );
            }

            if ( config_.tool_folder && !names_file_tool )
            {
                throw ConfigError( "--folder gives the file tools a folder, and this prompt offers none. Add --system-prompt files." );
            }

            if ( config_.tool_web && !names_web_tool )
            {
                throw ConfigError( "--web lets the web tool read pages, and this prompt does not offer it. Add --system-prompt web." );
            }

            if ( milo_tools_.empty() )
            {
                return;
            }

            std::vector<Mila::Agents::GrantFolder> folders;

            if ( config_.tool_folder )
            {
                folders.push_back( { *config_.tool_folder, Mila::Agents::FolderAccess::ReadWrite } );
            }

            try
            {
                held_session_.withGrant( Mila::Agents::ToolGrant( std::move( folders ), config_.tool_web ) );
            }
            catch ( const std::invalid_argument& error )
            {
                throw ConfigError( std::format( "The tools cannot work in that folder: {}.", error.what() ) );
            }

            limits_ = Mila::Agents::AgentLimits{};
            offerTools();
        }

        /**
         * @brief The session's settings as the template's own variables.
         *
         * Thinking is the template's switch. Effort is set only where the template lists the level asked for, so a
         * template with no levels, or a level it does not list, renders at its own default (ModelHandle.md 10.6).
         *
         * Tools go in the system message where the template can place them there. Llama 3.1's template puts
         * them in the first user message by default, under an instruction to answer with a call, and Llama 3.1
         * 8B then called a tool for every question; with them in the system message and a system prompt saying
         * when to call, it answered 10 of 10 questions that needed none (measured 2026-10-25).
         */
        std::map<std::string, std::string> templateVariables() const
        {
            std::map<std::string, std::string> variables;
            const bool offers_tools = !activeTools().empty();

            for ( const auto& variable : agent_->model().protocol()->templateVariables() )
            {
                if ( variable.name == "enable_thinking" )
                {
                    variables[ variable.name ] = config_.show_thinking ? "true" : "false";
                }
                else if ( variable.name == "reasoning_effort" && config_.show_thinking
                    && std::ranges::contains( variable.values, config_.thinking_effort ) )
                {
                    variables[ variable.name ] = config_.thinking_effort;
                }
                else if ( variable.name == "tools_in_user_message" && offers_tools )
                {
                    variables[ variable.name ] = "false";
                }
            }

            return variables;
        }

        void applyTemplateVariables()
        {
            if ( agent_ )
            {
                agent_->withTemplateVariables( templateVariables() );

                // Thinking off: Qwen 3.8 at its default effort ran out of 8192 tokens writing a summary, in 4 of 6
                // (Notebooks/CompactionSummaries.md). A quarter of a short context leaves it room to answer.
                agent_->session().withCompaction( {
                    .summary_tokens = std::min<dim_t>( kSummaryTokens, agent_->plan().contextLength() / 4 ),
                    .template_variables = { { "enable_thinking", "false" } } } );
            }
        }

        /// One configuration serves every model the session loads, so a level asked for may be one this model's
        /// template does not list; said once, at the load, rather than left at the default unseen.
        void reportUnlistedEffort()
        {
            const auto* effort = effortVariable();

            if ( effort == nullptr || !config_.thinking_capable || config_.thinking_effort.empty()
                || std::ranges::contains( effort->values, config_.thinking_effort ) )
            {
                return;
            }

            events_.info( std::format( "{}'s effort levels are {}; '{}' is not one, so it thinks at {}.",
                modelName(), effortLevelList( *effort ), config_.thinking_effort, effort->default_value ) );
        }

        void switchModel(
            const std::string& name,
            std::optional<Dnn::WeightQuantization> requested_quantization = std::nullopt )
        {
            // A session that opened with nothing resident is loading, not switching, and the
            // closing message is the only part that can tell the difference.
            const bool had_model = modelIsResident();

            // Resolved before the current model is released, so a name that is not installed
            // leaves the session on its working model.
            const ResolvedModel resolved = resolveModel( name, requested_quantization );

            // Under auto the load plans the context for the model being loaded, rather than carrying
            // a number derived for the one being replaced -- the defect configured_context_length
            // exists to prevent, in the one shape that field cannot express. A fixed context carries
            // to the next model as it is, and one past that model's trained maximum is refused here.
            //
            // A zero is not a live value to carry: a session that opened with NO model holds one, and
            // carrying it into the load was the container failure -- no session config, then a Llama,
            // then "context_length must be greater than zero". See ChatConfiguration.md section 2.
            std::size_t context_length = config_.context_length;

            if ( !config_.context_is_automatic && context_length == 0 )
            {
                const std::size_t configured = config_.configured_context_length;

                context_length = configured == 0 ? kDefaultContextLength : configured;
            }

            // Asked before anything below changes, so a model that could never load leaves the session as it was.
            if ( const std::optional<std::string> refusal = refusalBeforeRelease(
                resolved.name,
                deploymentRequestAt( resolved.quantization, resolved.quantization_applied_at_load,
                    config_.context_is_automatic, context_length ),
                resolved.quantization ) )
            {
                throw std::runtime_error( std::format( "Could not load {}: {}", resolved.name, *refusal ) );
            }

            config_.model_name        = resolved.name;
            config_.is_instruct       = resolved.instruct;
            config_.base_model        = resolved.base_model;
            config_.license           = resolved.license;

            // Thinking is the model's capability, so it re-derives on every switch rather than
            // carrying a preference across a family that has no reasoning channel.
            config_.thinking_capable  = resolved.thinking_capable;
            config_.show_thinking     = resolved.thinking_capable;
            config_.recommended_sampling = resolved.sampling;
            config_.quantization_mode = resolved.quantization;
            config_.quantization_applied_at_load = resolved.quantization_applied_at_load;
            config_.model_path        = resolved.weights;
            config_.tokenizer_path    = resolved.tokenizer;

            // Destroy the current model before allocating the replacement.
            // This returns VRAM to the CUDA pool before the new model is loaded,
            // avoiding a transient old+new peak that overflows the VRAM budget
            // and forces WDDM to spill into shared system memory.
            //
            // It also has to happen before the load plans: the planner reads the device's FREE
            // memory, so a plan made while the outgoing model is resident describes a card that
            // still holds it.
            releaseModel();

            config_.context_length = context_length;

            loadActiveModel();
            clearHistory();

            // Written only after the load succeeds, so a name that failed to load is never the
            // one the next session opens with.
            writeLastChosenModel( config_.model_name );

            events_.info( had_model
                ? "Model switched. Conversation history cleared."
                : "Model loaded." );

            // Said on a switch as well as at startup: under auto the context is re-measured for
            // the model just loaded, and between two families that is a change of two orders of
            // magnitude. Silent would be the same unaccountable number this replaced.
            if ( config_.context_is_automatic )
            {
                events_.info( std::format( "Context {} (auto).", config_.context_length ) );
            }
        }

        /**
         * @brief Rebuild the resident model at a new context, keeping the conversation.
         *
         * Context sizes the KV cache and the activation workspaces at build time and there is no
         * in-place resize, so this is switchModel's path with the same weights. It differs in the
         * one way the user notices: a switch clears history because the tokenizer and the template
         * change, and neither changes here, so the transcript survives and re-prefills next turn.
         *
         * Same exposure switchModel has, deliberately rather than by omission: the outgoing model
         * is released before the replacement is built, so a load that fails leaves nothing
         * resident and reports into the session. refusalBeforeRelease is what makes that unlikely;
         * a bespoke restore-and-reload path here would be a second recovery convention for one
         * command.
         */
        void reloadAtContext( std::size_t length, bool automatic )
        {
            if ( length == config_.context_length )
            {
                if ( automatic == config_.context_is_automatic )
                {
                    events_.info( std::format( "Context is already {}.", length ) );

                    return;
                }

                // A change of flag alone must not rebuild: the buffers are already this size. This
                // is `/context <the number auto chose>`, which pins a measured value, and its
                // inverse -- and a multi-second reload to flip a bool would be indefensible.
                config_.context_is_automatic = automatic;
                config_.configured_context_length = automatic ? 0 : length;
                config_.context_origin =
                    std::string( layerName( SettingsLayer::SessionOverride ) );

                events_.info( automatic
                    ? std::format( "Context {} is now re-measured on each load.", length )
                    : std::format( "Context {} is now pinned.", length ) );

                return;
            }

            const std::string name = modelName();

            if ( modelIsResident() )
            {
                std::optional<std::string> refusal;

                try
                {
                    refusal = refusalBeforeRelease(
                        config_.model_name,
                        deploymentRequestAt( config_.quantization_mode, config_.quantization_applied_at_load, automatic, length ),
                        config_.quantization_mode );
                }
                catch ( const std::exception& error )
                {
                    refusal = error.what();
                }

                if ( refusal )
                {
                    events_.error( std::format( "Could not reload {} at context {}: {}", name, length, *refusal ) );
                    events_.info( std::format( "{} stays loaded at context {}.", name, config_.context_length ) );

                    return;
                }
            }

            // Every field the attempt is about to overwrite, so a failure leaves the session
            // describing the context it would return to rather than the one that did not load.
            const std::size_t previous_length = config_.context_length;
            const bool previous_automatic = config_.context_is_automatic;
            const std::size_t previous_configured = config_.configured_context_length;
            const std::string previous_origin = config_.context_origin;

            config_.context_length = length;
            config_.context_is_automatic = automatic;

            // What was ASKED for, so a later model switch carries this rather than dropping to the
            // next family's default. Cleared under auto, where the answer is re-measured per model.
            config_.configured_context_length = automatic ? 0 : length;
            config_.context_origin = std::string( layerName( SettingsLayer::SessionOverride ) );

            try
            {
                // Released before the replacement is built, so the two never both hold VRAM.
                releaseModel();

                loadActiveModel();
            }
            catch ( const std::exception& error )
            {
                events_.error( std::format(
                    "Could not reload {} at context {}: {}", name, length, error.what() ) );

                releaseModel();

                config_.context_length = previous_length;
                config_.context_is_automatic = previous_automatic;
                config_.configured_context_length = previous_configured;
                config_.context_origin = previous_origin;

                // An empty name IS the no-model state, which is what the session now is. The
                // transcript is left alone: it is what the reload was protecting.
                config_.model_name.clear();

                events_.info( std::format(
                    "Nothing is loaded. Loading {} again returns it at context {}.",
                    name, previous_length ) );

                return;
            }

            events_.info( automatic
                ? std::format( "Context {} (auto). Conversation kept.", length )
                : std::format( "Context {}. Conversation kept.", length ) );
        }

        /**
         * @brief Load the active model as an agent.
         *
         * Reported as a load from start to end, so a front end can show progress across the multi-second
         * weight load.
         */
        void loadActiveModel()
        {
            // Checked against the key a user can edit, before anything is constructed. The
            // library's own guard is correct and names LanguageModelConfig, which is a type the
            // reader of a session file has never heard of and cannot change. Under auto there is no
            // number yet: the load plans one.
            if ( !config_.context_is_automatic && config_.context_length == 0 )
            {
                throw std::invalid_argument(
                    "context_length is zero. Set a positive 'context_length' in the session "
                    "config, or remove the key to take the model's own default." );
            }

            // The quantization is quoted only when it was chosen at load. A pre-quantized model
            // already carries it in its name, and "gemma-4-12b-it-fp4 (fp4)" says one fact twice.
            events_.loadBegan( config_.quantization_applied_at_load
                ? std::format( "Loading {} ({})",
                    modelName(), quantizationName( config_.quantization_mode ) )
                : std::format( "Loading {}", modelName() ) );

            // Ended here rather than in each caller's catch: the one place that begins it owns ending it.
            try
            {
                loadModel();
            }
            catch ( ... )
            {
                events_.loadEnded();

                throw;
            }

            events_.loadEnded();
            reportUnlistedEffort();

            // A model just loaded is about to be used: held from now, so the first prompt starts at once.
            memory_holder_.hold( agent_->model().model().getDeviceId() );
            memory_holder_.releaseAfterBackstop();
        }

        /**
         * @brief The request this session's load sends: the model's formats, and the context either fixed
         *        or left to the planner below the model's trained maximum.
         */
        Deployment::Request activeDeploymentRequest() const
        {
            return deploymentRequestAt( config_.quantization_mode, config_.quantization_applied_at_load,
                config_.context_is_automatic, config_.context_length );
        }

        Deployment::Request deploymentRequestAt(
            Dnn::WeightQuantization quantization, bool quantization_applied_at_load, bool automatic, std::size_t context_length ) const
        {
            Deployment::Request request =
                deploymentRequestFor( quantization, quantization_applied_at_load, config_.devices, config_.kv_cache );

            if ( automatic )
            {
                request.withAutomaticContextLength();
            }
            else
            {
                request.withContextLength( static_cast<dim_t>( context_length ) );
            }

            return request;
        }

        /**
         * @brief Why this request could not load whatever was released first, or nothing.
         *
         * Asked with the resident model still holding its memory, so it plans against the whole card. A request that
         * passes can still fail on what else holds the card's memory, which the load itself reports.
         *
         * @throws std::runtime_error for weights that cannot be read, as the load would.
         */
        std::optional<std::string> refusalBeforeRelease(
            const std::string& name, Deployment::Request request, Dnn::WeightQuantization quantization ) const
        {
            if ( const auto refusal = Mila::Agents::Agent::check( name, request ) )
            {
                return refusal->detail;
            }

            request.withWholeDeviceMemory();

            // Chosen as the load will choose, so what passes here is what it then opens.
            const ChosenDeployment chosen = deploymentFor( name, request );

            if ( chosen.plan )
                return std::nullopt;

            const auto plans = Mila::Agents::Agent::Handle::planFor( name, chosen.request );

            if ( !plans )
            {
                return describeRefusal( plans.error(), quantization, true );
            }

            return std::nullopt;
        }

        /// How a request is loaded: with what the settings name, and the library's choice for what they leave open.
        ChosenDeployment deploymentFor( const std::string& name, const Deployment::Request& request ) const
        {
            return chooseDeployment( name, request,
                Deployment::Preferences{ .kv_cache = config_.kv_cache, .draft_model = config_.draft_model } );
        }

        /**
         * @brief A refusal in this session's words: what does not fit, against what, and what to try.
         *
         * The library names the reason and the numbers; the sentence is Chat's (Deployment.md section 6).
         *
         * @param whole_card Whether the plan was made against the whole card rather than its free memory.
         */
        std::string describeRefusal(
            const Deployment::Refusal& refusal, Dnn::WeightQuantization quantization, bool whole_card ) const
        {
            if ( refusal.reason() == Deployment::Refusal::Reason::AllowedDeviceAbsent && !refusal.absent().empty() )
                return std::format( "this computer has no GPU {}.", refusal.absent().front() );

            // Chat allows one GPU, so a refusal that planned anything planned exactly that one.
            if ( refusal.shortfalls().empty() )
                return "this computer has no GPU Mila can use.";

            const DeviceShortfall& shortfall = refusal.shortfalls().front();

            const std::string available = whole_card
                ? std::format( "holds {}", formatBytes( shortfall.reading().total_bytes ) )
                : std::format( "has {} free", formatBytes( shortfall.reading().free_bytes ) );

            switch ( shortfall.reason() )
            {
                case DeviceShortfall::Reason::WeightsExceedDevice:
                    return std::format(
                        "its weights need {} and this GPU {}, so no context length fits.{}",
                        formatBytes( shortfall.footprint().device_parameter_bytes ), available,
                        quantization == Dnn::WeightQuantization::None
                            ? std::string( " Quantized to fp4 as it loads, it needs less." ) : std::string{} );

                case DeviceShortfall::Reason::FixedContextDoesNotFit:
                    return std::format(
                        "context {} needs {} and this GPU {}. An automatic context picks the longest that fits.",
                        shortfall.contextLength(), formatBytes( shortfall.footprint().totalDeviceBytes() ), available );

                case DeviceShortfall::Reason::NothingAboveTheFloorFits:
                    return std::format(
                        "context {}, the shortest Mila chooses by itself, needs {} and this GPU {}. "
                        "You can set a shorter one.",
                        shortfall.contextLength(), formatBytes( shortfall.footprint().totalDeviceBytes() ), available );

                case DeviceShortfall::Reason::DeviceDoesNotReportMemory:
                    if ( !shortfall.reading().unreadable_reason.empty() )
                    {
                        return std::format( "this GPU cannot be used: {}.", shortfall.reading().unreadable_reason );
                    }

                    return "this GPU does not report its memory, so no context length can be measured for it. "
                           "Choose one yourself.";

                case DeviceShortfall::Reason::HostMemoryDoesNotFit:
                    return std::format(
                        "context {} needs {} of pinned system memory, and this computer can pin {} now. "
                        "An automatic context picks the longest that fits.",
                        shortfall.contextLength(), formatBytes( shortfall.hostBytesNeeded() ),
                        formatBytes( shortfall.hostBytesAvailable() ) );
            }

            return refusal.toString();
        }

        /**
         * @brief Open the model by its name, offer it the tools, and carry the conversation held across a reload.
         *
         * With the KV cache the settings name, or the one the library chooses for the model on this device. Takes the
         * context length the plan resolved.
         */
        void loadModel()
        {
            try
            {
                const ChosenDeployment chosen = deploymentFor( config_.model_name, activeDeploymentRequest() );

                // The held session -- prompt, tools, rules, grant, asker and conversation -- goes to the agent only
                // once the model has opened, so a load that fails leaves it here.
                agent_ = std::make_unique<Mila::Agents::Agent>( chosen.plan
                    ? Mila::Agents::Agent::create( config_.model_name, *chosen.plan, std::move( held_session_ ) )
                    : Mila::Agents::Agent::create( config_.model_name, chosen.request, std::move( held_session_ ) ) );

                if ( config_.detail == DetailLevel::All )
                {
                    if ( !chosen.account.empty() )
                        events_.log( std::format( "Deployment: {}\n", chosen.account ) );

                    events_.log( agent_->model().model().toString() );
                    events_.log( agent_->model().model().getMemoryStats().toString() + "\n" );
                }

                deployment_plan_ = agent_->plan();
                config_.context_length = static_cast<std::size_t>( deployment_plan_->contextLength() );

                applyTemplateVariables();
            }
            catch ( const Deployment::RefusedError& error )
            {
                deployment_plan_.reset();

                throw std::runtime_error( describeRefusal( error.refusal(), config_.quantization_mode, false ) );
            }
        }

        /**
         * @brief Load the system prompt and tool definitions from file.
         *
         * No-op when system_prompt_path is not set in config. File existence is validated by main() before
         * construction, so a missing file here is a logic error.
         */
        void loadSystemPrompt()
        {
            if ( !config_.system_prompt_path.has_value() )
                return;

            try
            {
                system_prompt_config_ = SystemPromptLoader::load(
                    *config_.system_prompt_path );
            }
            catch ( const std::exception& e )
            {
                std::cerr << "Error loading system prompt: " << e.what() << "\n";
                throw;
            }
        }

        void clearHistory()
        {
            // Ends the tools allowed for the conversation with it: conversation.new, conversation.open and model.load
            // (MilaAssistant.md 4.5).
            session().newConversation();
        }

        ChatConfig config_;
        SessionEvents& events_;

        // The plan the resident model was loaded with: what /context and the one-shot JSON report,
        // rather than a second derivation of it.
        std::optional<Deployment::Plan> deployment_plan_;
        SystemPromptConfig system_prompt_config_;
        // Each tool's declared needs, and its handler.
        std::unordered_map<std::string, std::pair<Mila::Agents::ToolNeeds,
            std::function<std::string( const std::string&, const Mila::Agents::ToolGrant& )>>> tool_handlers_;

        // The tools Mila::Agents provides that the prompt names, and that the folder and network given let run.
        std::unordered_map<std::string, Mila::Agents::Tool> milo_tools_;

        // Set by a front end that runs its own limits; Chat's own when empty.
        std::optional<Mila::Agents::AgentLimits> limits_;

        // The resident model and its session; empty when nothing is resident.
        std::unique_ptr<Mila::Agents::Agent> agent_;

        // The session while no agent holds it: before the first load, and between releasing a model and loading
        // the next. Moved from while an agent holds it.
        Mila::Agents::Session held_session_;

        // Replaced at the start of each turn and read by stop() from any thread, hence the lock.
        mutable std::mutex stop_mutex_;
        std::stop_source stop_src_;

        // Every round's reasoning and text of the turn generateResponse() just ran, for the display.
        std::optional<ParsedResponse> turn_display_;

        std::vector<RoundStats> last_turn_rounds_;

        // Locks the model's memory for a turn and lets it go five minutes after (Deployment.md 12.10).
        MemoryHolder memory_holder_;
    };
}
