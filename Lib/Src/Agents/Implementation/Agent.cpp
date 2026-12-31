/**
 * @file Agent.cpp
 * @brief The bodies of Agent's members and the clock a response runs against; the interface is Agent.ixx.
 */

module Agents.Agent;

import std;
import nlohmann.json;
import Compute.DeviceType;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.GenerateParams;
import Dnn.SamplingParams;
import Dnn.GenerateStatus;
import Dnn.TensorTypes;
import Dnn.Models.Conversation.Protocol;
import Dnn.Models.Conversation.RepetitionWatch;
import Dnn.Models.Conversation.CallCycle;
import Data.BpeTokenizer;
import Deployment.Request;
import Deployment.Plan;
import Deployment.InstalledModel;
import Distribution.ModelStore;
import Distribution.SamplingRecommendation;
import Distribution.FamilySampling;
import Deployment.ModelHandle;
import Dnn.DecodedImage;
import Dnn.PreparedImage;
import Dnn.Models.Conversation.Content;
import Agents.ImageDecoder;
import Agents.ExposureSource;
import Agents.Tool;
import Agents.ToolQuestion;
import Agents.ToolAnswer;
import Agents.ToolDecision;
import Agents.ToolOutcome;
import Agents.ToolGate;
import Agents.AgentEvent;
import Agents.AgentLimits;
import Agents.RepetitionGuard;
import Agents.CompactionOutcome;
import Agents.CompactionPolicy;
import Agents.Response;
import Agents.Session;
import Agents.SamplingOverride;
import Agents.SharedModel;
import Agents.TurnPriority;
import Deployment.OpenRefusal;
import Deployment.OpenRefusedError;

namespace Mila::Agents
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Distribution;

    /**
     * @brief The time one response may take, which stops the response when it runs out.
     *
     * A thread waits on the deadline, since a call that runs or a prefill emits nothing the response could check the
     * clock at. While the person is asked the clock is paused, and the deadline moves by the time they took.
     */
    class ResponseClock
    {
    public:

        ResponseClock( std::optional<std::chrono::milliseconds> limit, std::stop_source halt )
        {
            if ( !limit )
            {
                return;
            }

            deadline_ = std::chrono::steady_clock::now() + *limit;
            watcher_ = std::jthread( [this, halt]( std::stop_token finished ) { watch( finished, halt ); } );
        }

        ResponseClock( const ResponseClock& ) = delete;
        ResponseClock& operator=( const ResponseClock& ) = delete;

        void pause()
        {
            if ( !watcher_.joinable() )
            {
                return;
            }

            std::lock_guard<std::mutex> lock( mutex_ );
            paused_at_ = std::chrono::steady_clock::now();
            paused_ = true;
            changed_.notify_all();
        }

        void resume()
        {
            if ( !watcher_.joinable() )
            {
                return;
            }

            std::lock_guard<std::mutex> lock( mutex_ );
            deadline_ += std::chrono::steady_clock::now() - paused_at_;
            paused_ = false;
            changed_.notify_all();
        }

        [[nodiscard]] bool expired() const noexcept
        {
            return expired_.load();
        }

    private:

        void watch( std::stop_token finished, std::stop_source halt )
        {
            std::unique_lock<std::mutex> lock( mutex_ );

            while ( !finished.stop_requested() )
            {
                if ( paused_ )
                {
                    changed_.wait( lock, finished, [this] { return !paused_; } );
                    continue;
                }

                const auto deadline = deadline_;

                if ( changed_.wait_until( lock, finished, deadline, [this, deadline] { return paused_ || deadline_ != deadline; } ) )
                {
                    continue;
                }

                if ( !finished.stop_requested() )
                {
                    expired_ = true;
                    halt.request_stop();
                }

                return;
            }
        }

        std::mutex mutex_;
        std::condition_variable_any changed_;
        std::chrono::steady_clock::time_point deadline_{};
        std::chrono::steady_clock::time_point paused_at_{};
        bool paused_{ false };
        std::atomic<bool> expired_{ false };

        // Last, so it is joined before the members it reads are destroyed.
        std::jthread watcher_;
    };

    namespace
    {
        /// Put what every later system turn says at the end of the first, for a template that renders only that one.
        void joinSystemTurns( std::vector<Conversation::Turn>& turns )
        {
            std::string said;

            for ( const Conversation::Turn& turn : turns )
            {
                if ( turn.role == Conversation::Role::System )
                {
                    said += std::format( "{}{}", said.empty() ? "" : "\n\n", turn.content.text() );
                }
            }

            if ( said.empty() )
            {
                return;
            }

            std::erase_if( turns, []( const Conversation::Turn& turn ) { return turn.role == Conversation::Role::System; } );
            turns.insert( turns.begin(), Conversation::Turn{ Conversation::Role::System, { std::move( said ), Conversation::ContentSource::Program } } );
        }

        /// Give a conversation with no user turn one, for a template that refuses it: a compaction asked for between messages
        /// leaves the model's summary alone.
        void openWithAUserTurn( std::vector<Conversation::Turn>& turns )
        {
            if ( std::ranges::contains( turns, Conversation::Role::User, &Conversation::Turn::role ) )
            {
                return;
            }

            const auto first = std::ranges::find_if( turns, []( const Conversation::Turn& turn ) { return turn.role != Conversation::Role::System; } );

            if ( first != turns.end() )
            {
                first->role = Conversation::Role::User;
            }
        }

        /// What a program says of a conversation that was compacted: a note of what happened, then what it asks to be kept
        /// word for word. Empty when there is neither.
        std::string programWords( std::string_view note, std::span<const std::string> kept )
        {
            std::string words( note );

            if ( !kept.empty() )
            {
                words += std::format( "{}{}", words.empty() ? "" : "\n\n", "Keep to these, word for word:" );

                for ( const std::string& entry : kept )
                {
                    words += std::format( "\n\n{}", entry );
                }
            }

            return words;
        }

        /// Give a model that takes no pictures a line in the place of each (Messages.md 3).
        void asTheModelTakes( std::vector<Conversation::Turn>& turns, bool reads_images )
        {
            if ( reads_images )
            {
                return;
            }

            for ( Conversation::Turn& turn : turns )
            {
                if ( !turn.content.images().empty() )
                {
                    turn.content = turn.content.asRead( false );
                }
            }
        }
    }

    std::optional<OpenRefusal> Agent::check( std::string_view name, const Deployment::Request& request, const ModelStore& store )
    {
        const std::optional<InstalledModel> installed = InstalledModel::find( name, store );

        if ( installed && !installed->capabilities().instruct )
        {
            return baseModelRefusal( installed->name() );
        }

        return Handle::check( name, request, store );
    }

    Agent Agent::create( std::string_view name, const Deployment::Request& request, Session&& session, const ModelStore& store )
    {
        if ( auto refusal = check( name, request, store ) )
        {
            throw OpenRefusedError( std::move( *refusal ) );
        }

        Handle handle = Handle::open( name, request, store );

        return Agent( std::move( handle ), std::move( session ) );
    }

    Agent Agent::create( std::string_view name, const Deployment::Plan& plan, Session&& session, const ModelStore& store )
    {
        if ( auto refusal = check( name, Deployment::Request{}, store ) )
        {
            throw OpenRefusedError( std::move( *refusal ) );
        }

        Handle handle = Handle::open( name, plan, store );

        return Agent( std::move( handle ), std::move( session ) );
    }

    Agent::Agent( Handle handle, Session session )
        : Agent( std::make_shared<SharedModel>( std::move( handle ) ), std::move( session ), TurnPriority::First )
    {
    }

    Agent::Agent( std::shared_ptr<SharedModel> model, Session session, TurnPriority priority )
        : seat_( SharedModel::join( std::move( model ), priority ) ), session_( std::move( session ) )
    {
        if ( handle().protocol() == nullptr )
        {
            throw OpenRefusedError( baseModelRefusal( handle().name() ) );
        }

        dropUnacceptedTemplateVariables();
    }

    Session Agent::release() &&
    {
        Session session = std::move( session_ );

        seat_.reset();

        return session;
    }

    Session& Agent::session() noexcept
    {
        return session_;
    }

    const Session& Agent::session() const noexcept
    {
        return session_;
    }

    std::span<const std::string> Agent::droppedTemplateVariables() const noexcept
    {
        return dropped_template_variables_;
    }

    Agent& Agent::withTemplateVariable( std::string name, std::string value ) &
    {
        setTemplateVariable( std::move( name ), std::move( value ) );

        return *this;
    }

    Agent&& Agent::withTemplateVariable( std::string name, std::string value ) &&
    {
        setTemplateVariable( std::move( name ), std::move( value ) );

        return std::move( *this );
    }

    Agent& Agent::withTemplateVariables( std::map<std::string, std::string> variables ) &
    {
        setTemplateVariables( std::move( variables ) );

        return *this;
    }

    Agent&& Agent::withTemplateVariables( std::map<std::string, std::string> variables ) &&
    {
        setTemplateVariables( std::move( variables ) );

        return std::move( *this );
    }

    Conversation::Prompt Agent::prompt( const Conversation::Content& message ) const
    {
        const auto conversation = session_.conversation();
        std::vector<Conversation::Turn> turns( conversation.begin(), conversation.end() );
        turns.push_back( { Conversation::Role::User, message } );

        return render( turns );
    }

    dim_t Agent::promptTokens( const Conversation::Content& message ) const
    {
        return static_cast<dim_t>( encode( prompt( message ) ).size() );
    }

    dim_t Agent::contextTokens() const
    {
        return static_cast<dim_t>( encode( render( session_.conversation() ) ).size() );
    }

    std::optional<dim_t> Agent::compactionThreshold() const
    {
        const std::optional<CompactionPolicy>& policy = session_.compaction();

        if ( !policy || policy->summary_tokens >= handle().plan().contextLength() )
        {
            return std::nullopt;
        }

        return compactionTrigger( *policy );
    }

    Response Agent::respond( const Conversation::Content& message, const EventSink& on_event, std::stop_token stop )
    {
        return respondOrRestore( message, {}, on_event, stop );
    }

    Response Agent::respond( const Conversation::Content& message, std::string_view said, const EventSink& on_event, std::stop_token stop )
    {
        if ( said.empty() && message.empty() )
        {
            throw std::invalid_argument( "there is nothing to answer: neither the person nor the program said anything" );
        }

        return respondOrRestore( message, said, on_event, stop );
    }

    Response Agent::respondOrRestore( const Conversation::Content& message, std::string_view said,
        const EventSink& on_event, std::stop_token stop )
    {
        if ( const auto images = message.images(); !images.empty() && !handle().model().readsImages() )
        {
            throw std::invalid_argument( images.front().name.empty()
                ? std::format( "'{}' takes no pictures, so the message was not sent", handle().name() )
                : std::format( "'{}' takes no pictures, so '{}' was not sent", handle().name(), images.front().name ) );
        }

        const auto conversation = session_.conversation();
        std::vector<Conversation::Turn> before( conversation.begin(), conversation.end() );

        try
        {
            return respondToMessage( message, said, on_event, stop );
        }
        catch ( ... )
        {
            session_.turns() = std::move( before );
            continued_.reset();

            throw;
        }
    }

    Response Agent::respondToMessage( const Conversation::Content& message, std::string_view said,
        const EventSink& on_event, std::stop_token stop )
    {
        const auto emit = [&]( const AgentEvent& event )
            {
                if ( on_event )
                {
                    on_event( event );
                }
            };

        Response response;

        // Set on the session since the agent was created, a variable its template refuses is refused before the
        // message joins.
        Conversation::validateTemplateVariables(
            handle().protocol()->templateVariables(), session_.templateVariables() );

        std::vector<Conversation::Turn>& history = session_.turns();
        const AgentLimits& limits = session_.limits();

        // What the program says goes before the message, so that the message is what the model reads last.
        addMessage( history, said, message );
        continued_.reset();
        dropUnusedImages();

        RoundPrompt next = nextRound();
        Conversation::Prompt& prompt = next.prompt;
        std::vector<std::int32_t>& tokens = next.tokens;

        // One stop for everything the response runs: the caller's, or its own time running out.
        std::stop_source halt;
        const std::stop_callback forward_stop( stop, [&halt] { halt.request_stop(); } );
        ResponseClock clock( limits.time, halt );
        const std::stop_token halted = halt.get_token();

        CompactionRun compaction{ message, said, halted, response };

        // A message too long for the context even alone is refused below, and costs the conversation nothing.
        if ( compactionIsDue( tokens, compaction ) && messageFitsAlone( compaction )
            && compactNow( compaction, emit ) )
        {
            next = nextRound();
        }

        if ( !fitsContext( tokens ) && compaction.gave_up && !halted.stop_requested() && hasTurnsToDrop( compaction ) )
        {
            dropOldestUnread( compaction, emit );
            ++response.compactions;
            next = nextRound();
        }

        if ( !fitsContext( tokens ) )
        {
            // Never answered, so it never joined: the conversation stays one the context holds.
            history.erase( history.end() - static_cast<std::ptrdiff_t>( unansweredTurns( compaction ) ), history.end() );

            response.status = GenerateStatus::ContextOverflow;

            return response;
        }

        // Before any call runs, so the first one is already asked about.
        for ( ExposureSource& source : exposureOf( message, std::chrono::system_clock::now() ) )
        {
            session_.gate().expose( std::move( source ) );
        }

        GenerateParams params;
        params.sampling = sampling();

        dim_t generated = 0;
        const RepetitionGuard& guard = session_.repetitionGuard();
        int thoughts_closed = 0;
        int holds_made = 0;

        for ( int round = 0;; ++round )
        {
            const std::optional<dim_t> budget = roundBudget( tokens, generated );

            if ( budget && *budget <= 0 )
            {
                // Every reply token is spent, and the last round's calls already have their results.
                response.status = GenerateStatus::MaxNewTokensReached;

                return response;
            }

            params.max_new_tokens = budget.transform( []( dim_t tokens_allowed )
                {
                    return static_cast<int>( std::min<dim_t>( tokens_allowed, std::numeric_limits<int>::max() ) );
                } );

            const std::vector<PreparedImage> images = preparedImages( prompt );
            params.images = images;

            // The next conversation then reads its own words alone, and not the system prompt and the tools again.
            params.shared_prefix = sharedPrefix( next );

            AgentEvent began{ AgentEvent::Kind::RoundBegan };
            began.budget = budget;
            began.prompt_tokens = static_cast<dim_t>( tokens.size() );
            began.prompt = prompt.text;
            began.sampling = params.sampling;
            emit( began );
            ++response.rounds;

            // Read against the prompt it continues, which may leave the reply inside the reasoning channel.
            Conversation::ReplyReader reader = handle().protocol()->readReply( prompt );
            Conversation::RepetitionWatch watch;
            std::optional<Conversation::Repetition> repetition;

            // Each generation of the round stops on the response's stop or on the guard's own, which stops this
            // generation and never the response.
            std::optional<std::stop_source> generation_stop;

            const auto forward = [&]( std::span<const Conversation::ReplyEvent> events )
                {
                    for ( const auto& event : events )
                    {
                        forwardReplyEvent( event, response, emit );

                        if ( guard.on && !repetition )
                        {
                            repetition = watch.feed( event );

                            if ( repetition && generation_stop )
                            {
                                generation_stop->request_stop();
                            }
                        }
                    }
                };

            std::vector<std::int32_t> reply_tokens;
            std::string reply_text;
            const dim_t generated_before_round = generated;

            // After each token: how much of the reply's text and of its reasoning had been read, so a cut in the
            // reasoning finds the tokens it keeps.
            std::vector<std::size_t> text_after;
            std::vector<std::size_t> reasoning_after;

            // The reasoning a close cut out, as [from, to) of the reader's reasoning; kept out of the history too.
            std::optional<std::pair<std::size_t, std::size_t>> reasoning_cut;

            const auto on_token = [&]( std::int32_t token )
                {
                    const std::string piece = handle().tokenizer().decode( std::span<const std::int32_t>( &token, 1 ) );

                    ++generated;
                    reply_tokens.push_back( token );
                    reply_text += piece;
                    AgentEvent produced{ AgentEvent::Kind::Token, piece };
                    produced.token = token;
                    emit( produced );
                    forward( reader.feed( piece ) );
                    text_after.push_back( reply_text.size() );
                    reasoning_after.push_back( reader.reply().reasoning.size() );
                };

            const auto generate = [&]( const std::vector<std::int32_t>& from, const GenerateParams& with )
                {
                    generation_stop.emplace();
                    const std::stop_callback forward_halt( halted, [&generation_stop] { generation_stop->request_stop(); } );

                    return seat_->generate( from, on_token, with, generation_stop->get_token() ).status;
                };

            GenerateStatus status = generate( tokens, params );

            // A loop found: close the thought and generate on from the close, or end the response (RepetitionGuard.md 5).
            while ( repetition && !halted.stop_requested() )
            {
                const Conversation::Repetition found = std::move( *repetition );
                repetition.reset();

                const std::string& close = handle().protocol()->markers().reasoning_close;
                const bool closes = found.channel == Conversation::ReplyEvent::Kind::Reasoning && !close.empty()
                    && thoughts_closed < RepetitionGuard::kClosesPerResponse;

                ++response.loops_interrupted;

                AgentEvent interrupted{ AgentEvent::Kind::LoopInterrupted, found.line };
                interrupted.repetition = found;
                interrupted.ends_response = !closes;
                emit( interrupted );

                if ( !closes )
                {
                    status = GenerateStatus::ClientCancelled;
                    response.ended_by_repetition_guard = true;
                    break;
                }

                ++thoughts_closed;

                // Keep the block's first time and cut what repeats it, so no later round reads a loop to copy
                // (decision 2, revised 2026-12-05). What streamed stays streamed; only what the model reads changes.
                if ( guard.cut )
                {
                    std::size_t keep = reply_tokens.size();

                    while ( keep > 0 && reasoning_after[ keep - 1 ] > found.first_time_bytes )
                    {
                        --keep;
                    }

                    reasoning_cut = std::pair{ found.first_time_bytes, reader.reply().reasoning.size() };
                    reply_tokens.resize( keep );
                    reply_text.resize( keep == 0 ? 0 : text_after[ keep - 1 ] );
                    text_after.resize( keep );
                    reasoning_after.resize( keep );
                }

                // Read, reported and kept as if the model had written it, so the round reads the same continued as
                // it would have read whole.
                for ( const std::int32_t token : handle().tokenizer().encode( close ) )
                {
                    on_token( token );
                }

                // The thought is closed: there is no close left to hold.
                GenerateParams rest = params;
                rest.held_token = -1;
                rest.held_token_draws = 0;

                if ( params.max_new_tokens )
                {
                    // Every token the round generated counts, the ones cut out among them.
                    rest.max_new_tokens = *params.max_new_tokens - static_cast<int>( generated - generated_before_round );

                    if ( *rest.max_new_tokens <= 0 )
                    {
                        status = GenerateStatus::MaxNewTokensReached;
                        break;
                    }
                }

                std::vector<std::int32_t> continued = tokens;
                continued.insert( continued.end(), reply_tokens.begin(), reply_tokens.end() );
                status = generate( continued, rest );
            }

            // The round's end settles what the reader still held, and reads a call left open as written.
            forward( reader.finish() );

            const Conversation::Reply& reply = reader.reply();

            response.status = status;
            response.time_limit_reached = clock.expired();

            AgentEvent ended{ AgentEvent::Kind::RoundEnded };
            ended.status = status;
            ended.reply = &reply;
            emit( ended );

            for ( const auto& span : reply.malformed_tool_calls )
            {
                emit( { AgentEvent::Kind::MalformedToolCall, span } );
            }

            // A call that does not parse is answered, after those that do, rather than ending the response: one slip
            // mid-task would otherwise end it with the work undone and the model never told (AgentLoops.md 12).
            std::vector<Conversation::ToolCall> calls = reply.tool_calls;
            const std::size_t readable = calls.size();

            for ( std::size_t unreadable = 0; unreadable < reply.malformed_tool_calls.size(); ++unreadable )
            {
                calls.push_back( { std::string( kUnreadableCallName ), "{}" } );
            }

            const bool runs_calls = !calls.empty() && !session_.tools().empty()
                && status == GenerateStatus::Success && !halted.stop_requested();

            // The history keeps the reasoning the next round read: without what a close cut out.
            std::string reasoning = reply.reasoning;

            if ( reasoning_cut && reasoning_cut->second <= reasoning.size() )
            {
                reasoning.erase( reasoning_cut->first, reasoning_cut->second - reasoning_cut->first );
            }

            if ( !runs_calls )
            {
                history.push_back( { Conversation::Role::Assistant,
                    { reply.content, Conversation::ContentSource::Model }, {}, {}, std::move( reasoning ) } );

                return response;
            }

            history.push_back(
                { Conversation::Role::Assistant, { reply.content, Conversation::ContentSource::Model }, calls, {}, std::move( reasoning ) } );

            if ( limits.rounds && round + 1 >= *limits.rounds )
            {
                // Run now, their results would reach no round; the next response can make the calls again.
                for ( std::size_t index = 0; index < calls.size(); ++index )
                {
                    if ( index < readable )
                    {
                        answerNotRun( calls[ index ], emit );
                    } else {
                        answerUnreadable( reply.malformed_tool_calls[ index - readable ] );
                    }
                }

                response.round_limit_reached = true;

                return response;
            }

            if ( closesItsCalls( reply_text ) )
            {
                RoundPrompt as_generated = next;
                // The reply is the model's own tokens, so what reads as a marker in it is one.
                as_generated.prompt.markup( reply_text );
                as_generated.prompt.reply_begins_in_reasoning = false;
                as_generated.tokens.insert( as_generated.tokens.end(), reply_tokens.begin(), reply_tokens.end() );
                continued_ = std::move( as_generated );
            }

            for ( std::size_t index = 0; index < calls.size(); ++index )
            {
                if ( index >= readable )
                {
                    answerUnreadable( reply.malformed_tool_calls[ index - readable ] );
                    continue;
                }

                if ( !answerCall( calls[ index ], emit, halted, clock, compaction ) )
                {
                    for ( std::size_t rest = index + 1; rest < calls.size(); ++rest )
                    {
                        history.push_back( { Conversation::Role::Tool,
                            { std::string( stoppedResult( clock, false ) ), Conversation::ContentSource::Tool }, {}, calls[ rest ].name } );
                    }

                    response.status = GenerateStatus::ClientCancelled;
                    response.time_limit_reached = clock.expired();

                    return response;
                }
            }

            // A call loop: the next round must think before it may close its thought, or the response ends
            // (RepetitionGuard.md 5.2 and 5.5). The model in one copies its last round and does not read the results.
            params.held_token = -1;
            params.held_token_draws = 0;

            if ( guard.on )
            {
                if ( const std::optional<Conversation::CallCycle> cycle = Conversation::repeatedCallRun( history ) )
                {
                    const std::optional<std::int32_t> close = thinks() ? reasoningCloseToken() : std::nullopt;
                    const bool holds = close.has_value() && holds_made < RepetitionGuard::kHoldsPerResponse;

                    ++response.loops_interrupted;

                    AgentEvent interrupted{ AgentEvent::Kind::LoopInterrupted, cycle->tool };
                    interrupted.call_cycle = *cycle;
                    interrupted.ends_response = !holds;
                    emit( interrupted );

                    if ( !holds )
                    {
                        response.status = GenerateStatus::ClientCancelled;
                        response.ended_by_repetition_guard = true;

                        return response;
                    }

                    ++holds_made;
                    params.held_token = *close;
                    params.held_token_draws = RepetitionGuard::kHeldCloseTokens;
                }
            }

            next = nextRound();
            continued_.reset();

            if ( compactionIsDue( tokens, compaction ) && compactNow( compaction, emit ) )
            {
                next = nextRound();
            }

            if ( !fitsContext( tokens ) )
            {
                response.status = GenerateStatus::ContextOverflow;

                return response;
            }
        }
    }

    CompactionOutcome Agent::compact( const EventSink& on_event, std::stop_token stop )
    {
        if ( !session_.compaction() )
        {
            throw std::logic_error( "a session with no compaction policy cannot compact" );
        }

        const auto emit = [&]( const AgentEvent& event )
            {
                if ( on_event )
                {
                    on_event( event );
                }
            };

        continued_.reset();

        return compactConversation( nullptr, emit, stop );
    }

    const Deployment::Plan& Agent::plan() const noexcept
    {
        return handle().plan();
    }

    auto Agent::model() noexcept -> Handle&
    {
        return handle();
    }

    auto Agent::model() const noexcept -> const Handle&
    {
        return handle();
    }

    bool Agent::thinks() const
    {
        return thinksWith( session_.templateVariables() );
    }

    SamplingParams Agent::sampling() const
    {
        return samplingWith( session_.templateVariables() );
    }

    bool Agent::thinksWith( const std::map<std::string, std::string>& asked ) const
    {
        if ( !handle().capabilities().thinking )
        {
            return false;
        }

        const auto variables = handle().protocol()->templateVariables();

        if ( std::ranges::find( variables, "enable_thinking", &Conversation::TemplateVariable::name ) == variables.end() )
        {
            return true;
        }

        return Conversation::resolveTemplateVariable( variables, asked, "enable_thinking" ) == "true";
    }

    SamplingParams Agent::samplingWith( const std::map<std::string, std::string>& variables ) const
    {
        SamplingParams sampling;

        // The family's published settings where the manifest carries none, as every application opens at.
        const std::vector<SamplingRecommendation> recommendations = recommendedSampling( handle().installed().stored().record );

        if ( const auto* recommended = matchingSampling( recommendations, thinksWith( variables ) ) )
        {
            sampling.temperature = recommended->temperature.value_or( sampling.temperature );
            sampling.top_k = recommended->top_k.value_or( sampling.top_k );
            sampling.top_p = recommended->top_p.value_or( sampling.top_p );
            sampling.presence_penalty = recommended->presence_penalty.value_or( sampling.presence_penalty );
        }

        const SamplingOverride& asked = session_.sampling();

        sampling.temperature = asked.temperature.value_or( sampling.temperature );
        sampling.top_k = asked.top_k.value_or( sampling.top_k );
        sampling.top_p = asked.top_p.value_or( sampling.top_p );
        sampling.presence_penalty = asked.presence_penalty.value_or( sampling.presence_penalty );

        return sampling;
    }

    OpenRefusal Agent::baseModelRefusal( std::string_view name )
    {
        return OpenRefusal{ OpenRefusal::Reason::BaseModel, std::string( name ),
            std::format( "'{}' is a base model: it has no chat template to converse in", name ) };
    }

    void Agent::setTemplateVariable( std::string name, std::string value )
    {
        Conversation::validateTemplateVariables(
            handle().protocol()->templateVariables(), { { name, value } } );

        session_.templateVariables()[ std::move( name ) ] = std::move( value );
    }

    void Agent::setTemplateVariables( std::map<std::string, std::string> variables )
    {
        Conversation::validateTemplateVariables( handle().protocol()->templateVariables(), variables );

        session_.templateVariables() = std::move( variables );
    }

    void Agent::dropUnacceptedTemplateVariables()
    {
        const auto accepted = handle().protocol()->templateVariables();
        std::map<std::string, std::string>& asked = session_.templateVariables();

        for ( auto variable = asked.begin(); variable != asked.end(); )
        {
            try
            {
                Conversation::validateTemplateVariables( accepted, { { variable->first, variable->second } } );
                ++variable;
            }
            catch ( const std::invalid_argument& )
            {
                dropped_template_variables_.push_back( variable->first );
                variable = asked.erase( variable );
            }
        }
    }

    std::optional<dim_t> Agent::roundBudget( const std::vector<std::int32_t>& tokens, dim_t generated ) const
    {
        const AgentLimits& limits = session_.limits();

        if ( !limits.reply_tokens )
        {
            return std::nullopt;
        }

        const dim_t context_left = handle().plan().contextLength() - static_cast<dim_t>( tokens.size() );

        return std::min( *limits.reply_tokens - generated, context_left );
    }

    auto Agent::nextRound() const -> RoundPrompt
    {
        const std::span<const Conversation::Turn> history = session_.conversation();
        std::string framed_by = framing();

        const auto rendered = [&]( std::span<const Conversation::Turn> turns )
            {
                RoundPrompt whole{ render( turns ), {}, framed_by, turns.size() };
                whole.rendered_images = whole.prompt.images.size();
                whole.tokens = encode( whole.prompt );
                whole.rendered_text = whole.prompt.text.size();
                whole.rendered_tokens = whole.tokens.size();

                return whole;
            };

        if ( !continued_ || continued_->rendered_turns > history.size() )
        {
            return rendered( history );
        }

        RoundPrompt next;

        if ( continued_->framing != framed_by )
        {
            // The model reads the session as it now stands, at the cost of prefilling again from where the framing
            // changed, and reads what it wrote where it wrote it, its turn still open.
            next = rendered( history.first( continued_->rendered_turns ) );
            next.prompt.append( continued_->prompt, continued_->rendered_text );
            next.prompt.images.insert( next.prompt.images.end(),
                continued_->prompt.images.begin() + static_cast<std::ptrdiff_t>( continued_->rendered_images ),
                continued_->prompt.images.end() );
            next.tokens.insert( next.tokens.end(),
                continued_->tokens.begin() + static_cast<std::ptrdiff_t>( continued_->rendered_tokens ),
                continued_->tokens.end() );
        } else {
            next = *continued_;
        }

        std::size_t first_result = history.size();

        while ( first_result > 0 && history[ first_result - 1 ].role == Conversation::Role::Tool )
        {
            --first_result;
        }

        std::vector<Conversation::Turn> results( history.begin() + static_cast<std::ptrdiff_t>( first_result ), history.end() );
        asTheModelTakes( results, handle().model().readsImages() );

        const Conversation::Prompt after = handle().protocol()->continueWithToolResults( results, promptOptions() );

        next.prompt.append( after );
        next.prompt.images.insert( next.prompt.images.end(), after.images.begin(), after.images.end() );
        next.prompt.reply_begins_in_reasoning = after.reply_begins_in_reasoning;

        const std::vector<std::int32_t> added = encode( after );
        next.tokens.insert( next.tokens.end(), added.begin(), added.end() );

        return next;
    }

    bool Agent::closesItsCalls( std::string_view reply ) const
    {
        const std::string& close = handle().protocol()->replyGrammar().tool_call_close;

        if ( close.empty() )
        {
            // A call with no close runs to the end of the reply.
            return true;
        }

        const std::size_t end = reply.find_last_not_of( " \t\r\n" );

        return end != std::string_view::npos && reply.substr( 0, end + 1 ).ends_with( close );
    }

    std::optional<std::int32_t> Agent::reasoningCloseToken() const
    {
        const std::string& close = handle().protocol()->markers().reasoning_close;

        if ( close.empty() )
        {
            return std::nullopt;
        }

        const std::vector<std::int32_t> tokens = handle().tokenizer().encode( close );

        return tokens.size() == 1 ? std::optional<std::int32_t>( tokens.front() ) : std::nullopt;
    }

    Conversation::PromptOptions Agent::promptOptions() const
    {
        Conversation::PromptOptions options;
        options.template_variables = session_.templateVariables();
        options.largest_image_tokens = handle().plan().largestImageTokens();

        if ( !session_.tools().empty() )
        {
            options.tools_json = toolsJson();
        }

        return options;
    }

    std::string Agent::framing() const
    {
        const Conversation::PromptOptions options = promptOptions();

        // Joined by a byte none of them holds, so no two different framings read the same.
        std::string framed = session_.systemPrompt();
        framed += '\0';
        framed += options.tools_json;

        for ( const auto& [ name, value ] : options.template_variables )
        {
            framed += '\0';
            framed += name;
            framed += '=';
            framed += value;
        }

        return framed;
    }

    Conversation::Prompt Agent::render( std::span<const Conversation::Turn> history ) const
    {
        return render( history, promptOptions() );
    }

    Conversation::Prompt Agent::render( std::span<const Conversation::Turn> history, const Conversation::PromptOptions& options ) const
    {
        std::vector<Conversation::Turn> turns;
        turns.reserve( history.size() + 1 );

        if ( !session_.systemPrompt().empty() )
        {
            turns.push_back( { Conversation::Role::System, session_.systemPrompt() } );
        }

        turns.insert( turns.end(), history.begin(), history.end() );

        // Llama's template writes the tools into the first turn whoever says it, so they stay in the system turn when that
        // is not the person.
        if ( !history.empty() && history.front().role != Conversation::Role::User && !options.tools_json.empty()
            && std::ranges::contains( handle().protocol()->templateVariables(), "tools_in_user_message", &Conversation::TemplateVariable::name ) )
        {
            Conversation::PromptOptions in_system = options;
            in_system.template_variables[ "tools_in_user_message" ] = "false";

            return formatTurns( std::move( turns ), in_system );
        }

        return formatTurns( std::move( turns ), options );
    }

    Conversation::Prompt Agent::formatTurns( std::vector<Conversation::Turn> turns, const Conversation::PromptOptions& options ) const
    {
        if ( !handle().protocol()->rendersLaterSystemTurns() )
        {
            // Qwen 3.8's alone, which also refuses a conversation with no user turn.
            joinSystemTurns( turns );
            openWithAUserTurn( turns );
        }

        asTheModelTakes( turns, handle().model().readsImages() );

        return handle().protocol()->formatPrompt( turns, options );
    }

    std::string Agent::toolsJson() const
    {
        nlohmann::ordered_json array = nlohmann::ordered_json::array();

        for ( const auto& tool : session_.tools() )
        {
            nlohmann::ordered_json function = nlohmann::ordered_json::object();
            function[ "name" ] = tool.name;
            function[ "description" ] = tool.description;
            function[ "parameters" ] = nlohmann::ordered_json::parse( tool.parameters );

            nlohmann::ordered_json entry = nlohmann::ordered_json::object();
            entry[ "type" ] = "function";
            entry[ "function" ] = std::move( function );
            array.push_back( std::move( entry ) );
        }

        return array.dump();
    }

    std::vector<std::int32_t> Agent::encode( const Conversation::Prompt& prompt ) const
    {
        return handle().tokenizer().encodeSegments( prompt.text, prompt.segments );
    }

    const PreparedImage& Agent::preparedImage( const Conversation::ImageContent& image )
    {
        const auto held = std::ranges::find( prepared_images_, image, &std::pair<Conversation::ImageContent, PreparedImage>::first );

        if ( held != prepared_images_.end() )
        {
            return held->second;
        }

        return prepared_images_.emplace_back( image, handle().model().prepareImage( decodeImage( image ) ) ).second;
    }

    std::vector<PreparedImage> Agent::preparedImages( const Conversation::Prompt& prompt )
    {
        std::vector<PreparedImage> prepared;

        for ( const Conversation::ImageContent& image : prompt.images )
        {
            prepared.push_back( preparedImage( image ) );
        }

        return prepared;
    }

    void Agent::dropUnusedImages()
    {
        std::vector<Conversation::ImageContent> held;

        for ( const Conversation::Turn& turn : session_.conversation() )
        {
            held.append_range( turn.content.images() );
        }

        std::erase_if( prepared_images_, [&]( const auto& prepared )
            {
                return std::ranges::find( held, prepared.first ) == held.end();
            } );
    }

    std::vector<Conversation::Content::Part> Agent::carriedImages(
        std::span<const Conversation::Turn> replaced, const Conversation::Content* message, const CompactionPolicy& policy )
    {
        std::vector<Conversation::Content::Part> carried;

        if ( !handle().model().readsImages() )
        {
            return carried;
        }

        const dim_t most = compactionTrigger( policy ) / 4;
        dim_t taken = 0;

        for ( const Conversation::Turn& turn : std::views::reverse( replaced ) )
        {
            for ( const Conversation::Content::Part& part : std::views::reverse( turn.content.parts() ) )
            {
                const auto* image = std::get_if<Conversation::Content::Image>( &part );
                const auto same = [ &part ]( const Conversation::Content::Part& other ) { return other == part; };
                const bool answered = message != nullptr && std::ranges::any_of( message->parts(), same );

                if ( image == nullptr || answered || std::ranges::any_of( carried, same ) )
                {
                    continue;
                }

                taken += preparedImage( image->image ).tokens();

                if ( taken > most )
                {
                    std::ranges::reverse( carried );

                    return carried;
                }

                carried.push_back( part );
            }
        }

        std::ranges::reverse( carried );

        return carried;
    }

    dim_t Agent::sharedPrefix( const RoundPrompt& round )
    {
        if ( shared_prefix_tokens_.empty() || shared_prefix_framing_ != round.framing )
        {
            // A control character, so that no message begins with it and the two prompts part at the message itself.
            const std::vector<Conversation::Turn> message{ { Conversation::Role::User, "\x01" } };

            shared_prefix_tokens_ = encode( render( message ) );
            shared_prefix_framing_ = round.framing;
        }

        const auto parts = std::ranges::mismatch( shared_prefix_tokens_, round.tokens );

        return static_cast<dim_t>( parts.in1 - shared_prefix_tokens_.begin() );
    }

    dim_t Agent::compactionTrigger( const CompactionPolicy& policy ) const
    {
        const dim_t limit = handle().plan().contextLength();

        return std::min( policy.trigger_tokens.value_or( limit ), limit - policy.summary_tokens );
    }

    bool Agent::compactionIsDue( const std::vector<std::int32_t>& tokens, const CompactionRun& run ) const
    {
        const std::optional<CompactionPolicy>& policy = session_.compaction();

        if ( !policy || run.gave_up || policy->summary_tokens >= handle().plan().contextLength() )
        {
            return false;
        }

        return static_cast<dim_t>( tokens.size() ) >= compactionTrigger( *policy );
    }

    bool Agent::messageFitsAlone( const CompactionRun& run ) const
    {
        std::vector<Conversation::Turn> alone;
        addMessage( alone, run.said, run.message );

        return fitsContext( encode( render( alone ) ) );
    }

    template<typename TEmit>
    bool Agent::compactNow( CompactionRun& run, const TEmit& emit )
    {
        const CompactionOutcome outcome = compactConversation( &run, emit, run.stop );

        if ( outcome == CompactionOutcome::Compacted || outcome == CompactionOutcome::ReasoningCleared )
        {
            ++run.response.compactions;

            return true;
        }

        run.gave_up = true;

        return false;
    }

    bool Agent::isSummaryTurn( const Conversation::Turn& turn ) noexcept
    {
        if ( ( turn.role != Conversation::Role::Assistant && turn.role != Conversation::Role::User ) || turn.content.empty() )
        {
            return false;
        }

        const auto* first = std::get_if<Conversation::Content::Text>( &turn.content.parts().front() );

        return first != nullptr && first->text.starts_with( kSummaryHeading );
    }

    std::size_t Agent::compactedHead( std::span<const Conversation::Turn> turns ) noexcept
    {
        if ( turns.empty() || !isSummaryTurn( turns.front() ) )
        {
            return 0;
        }

        // Pictures alone, then the program's words: what compactConversation leaves after a summary.
        std::size_t head = 1;

        if ( head < turns.size() && turns[ head ].role == Conversation::Role::User && turns[ head ].content.text().empty() )
        {
            ++head;
        }

        while ( head < turns.size() && turns[ head ].role == Conversation::Role::System )
        {
            ++head;
        }

        return head;
    }

    void Agent::addMessage( std::vector<Conversation::Turn>& turns, std::string_view said, const Conversation::Content& message )
    {
        if ( !said.empty() )
        {
            turns.push_back( { Conversation::Role::System, { std::string( said ), Conversation::ContentSource::Program } } );
        }

        if ( !message.empty() )
        {
            turns.push_back( { Conversation::Role::User, message } );
        }
    }

    std::size_t Agent::unansweredTurns( const CompactionRun& run ) const
    {
        std::vector<Conversation::Turn> unanswered;
        addMessage( unanswered, run.said, run.message );

        const std::span<const Conversation::Turn> history = session_.conversation();

        if ( history.size() < unanswered.size() )
        {
            return 0;
        }

        const bool at_the_end = std::ranges::equal( history.last( unanswered.size() ), unanswered,
            []( const Conversation::Turn& held, const Conversation::Turn& said_now )
            {
                return held.role == said_now.role && held.content == said_now.content;
            } );

        return at_the_end ? unanswered.size() : 0;
    }

    std::size_t Agent::turnInProgress( std::size_t unanswered ) const
    {
        const std::span<const Conversation::Turn> history = session_.conversation();

        if ( unanswered > 0 )
        {
            return history.size() - unanswered;
        }

        std::size_t first = history.size();

        while ( first > 0 && history[ first - 1 ].role == Conversation::Role::Tool )
        {
            --first;
        }

        if ( first > 0 && history[ first - 1 ].role == Conversation::Role::Assistant && !history[ first - 1 ].tool_calls.empty() )
        {
            return first - 1;
        }

        return first;
    }

    Conversation::PromptOptions Agent::summaryOptions( const CompactionPolicy& policy ) const
    {
        Conversation::PromptOptions options = promptOptions();

        for ( const auto& [name, value] : policy.template_variables )
        {
            try
            {
                Conversation::validateTemplateVariables( handle().protocol()->templateVariables(), { { name, value } } );
                options.template_variables[ name ] = value;
            }
            catch ( const std::invalid_argument& )
            {
                // Another model's switch, such as a thinking switch on a model that always reasons.
            }
        }

        return options;
    }

    void Agent::dropOldestTurns( std::vector<Conversation::Turn>& turns )
    {
        const std::size_t first = turns.size() > 1 && isSummaryTurn( turns.front() ) ? 1 : 0;

        turns.erase( turns.begin() + static_cast<std::ptrdiff_t>( first ) );

        while ( turns.size() > first && turns[ first ].role == Conversation::Role::Tool )
        {
            turns.erase( turns.begin() + static_cast<std::ptrdiff_t>( first ) );
        }
    }

    bool Agent::cutToLeaveRoom( Conversation::Turn& turn, dim_t tokens_over ) const
    {
        // The note below is itself tokens, and decoding a cut can round either way.
        static constexpr dim_t kMarginTokens = 32;

        const std::vector<std::int32_t> tokens = handle().tokenizer().encodeData( turn.content.asReadText() );
        const dim_t kept = static_cast<dim_t>( tokens.size() ) - tokens_over - kMarginTokens;

        if ( kept <= 0 )
        {
            return false;
        }

        std::string beginning = handle().tokenizer().decode(
            std::span<const std::int32_t>( tokens.data(), static_cast<std::size_t>( kept ) ) );

        dropIncompleteLastCharacter( beginning );
        turn.content = beginning + "\n[The rest of this turn was too long to read.]";

        return true;
    }

    std::string_view Agent::withoutOuterSpace( std::string_view text ) noexcept
    {
        static constexpr std::string_view kSpace = " \t\r\n";

        text.remove_prefix( text.find_first_not_of( kSpace ) );
        text.remove_suffix( text.size() - text.find_last_not_of( kSpace ) - 1 );

        return text;
    }

    std::optional<std::string> Agent::writeSummary( const CompactionPolicy& policy, const Conversation::Prompt& prompt, const std::vector<std::int32_t>& tokens, const std::map<std::string, std::string>& variables, std::string_view earlier, std::stop_token stop, std::string& failure, bool& worth_another_try )
    {
        worth_another_try = false;

        GenerateParams params;
        params.sampling = samplingWith( variables );
        params.max_new_tokens = static_cast<int>( std::min<dim_t>( policy.summary_tokens, std::numeric_limits<int>::max() ) );

        const std::vector<PreparedImage> images = preparedImages( prompt );
        params.images = images;

        Conversation::ReplyReader reader = handle().protocol()->readReply( prompt );

        const GenerateStatus status = seat_->generate(
            tokens,
            [&]( std::int32_t token )
            {
                // What the reader returns is the summary's own text and reasoning, which are no reply of the model's.
                (void)reader.feed( handle().tokenizer().decode( std::span<const std::int32_t>( &token, 1 ) ) );
            },
            params,
            stop ).status;

        (void)reader.finish();

        const Conversation::Reply& reply = reader.reply();

        if ( status == GenerateStatus::MaxNewTokensReached )
        {
            failure = std::format( "the summary did not finish in {} tokens", policy.summary_tokens );
        } else if ( status != GenerateStatus::Success ) {
            failure = "the summary was stopped";
        } else if ( !reply.tool_calls.empty() || !reply.malformed_tool_calls.empty() ) {
            failure = "the model called a tool instead of writing the summary";
            worth_another_try = true;
        } else if ( reply.content.find_first_not_of( " \t\r\n" ) == std::string::npos ) {
            failure = "the model wrote no summary";
        } else if ( earlier.contains( withoutOuterSpace( reply.content ) ) ) {
            failure = "the summary added nothing to the earlier one";
            worth_another_try = true;
        }

        if ( !failure.empty() )
        {
            return std::nullopt;
        }

        return reply.content;
    }

    template<typename TEmit>
    CompactionOutcome Agent::compactConversation( const CompactionRun* run, const TEmit& emit, std::stop_token stop )
    {
        const CompactionPolicy& policy = *session_.compaction();
        std::vector<Conversation::Turn>& history = session_.turns();

        const std::size_t unanswered = run != nullptr ? unansweredTurns( *run ) : 0;
        const std::size_t turn_in_progress = turnInProgress( unanswered );

        // What an earlier compaction left, with this response's message after it, holds nothing new to summarize.
        const std::size_t head = compactedHead( std::span( history ).first( turn_in_progress ) );
        const bool only_the_message_since = run != nullptr && head > 0 && turn_in_progress == head + 1
            && history[ head ].role == Conversation::Role::User && history[ head ].content == run->message;

        if ( turn_in_progress == head || only_the_message_since )
        {
            return CompactionOutcome::NothingToReplace;
        }

        const dim_t tokens_before = static_cast<dim_t>( encode( render( history ) ).size() );

        AgentEvent began{ AgentEvent::Kind::CompactionBegan };
        began.tokens_before = tokens_before;
        emit( began );

        const auto clearReasoning = [&]( std::vector<Conversation::Turn>& turns )
            {
                const std::size_t end = std::min( turn_in_progress, turns.size() );

                for ( std::size_t index = 0; index < end; ++index )
                {
                    turns[ index ].reasoning.clear();
                }
            };

        // Where a template renders past reasoning, clearing it changes the prompt from its first turn that has
        // any. So it is done alone only when that is enough; otherwise the summary reads what the model holds.
        {
            std::vector<Conversation::Turn> cleared = history;
            clearReasoning( cleared );

            const dim_t tokens_cleared = static_cast<dim_t>( encode( render( cleared ) ).size() );

            if ( tokens_cleared < tokens_before && tokens_cleared < compactionTrigger( policy ) )
            {
                std::vector<Conversation::Turn> replaced = std::move( cleared );
                replaced.swap( history );
                continued_.reset();

                AgentEvent compacted{ AgentEvent::Kind::Compacted };
                compacted.replaced_turns = std::span<const Conversation::Turn>( replaced ).first( turn_in_progress );
                compacted.tokens_before = tokens_before;
                compacted.tokens_after = tokens_cleared;
                emit( compacted );

                return CompactionOutcome::ReasoningCleared;
            }
        }

        std::vector<Conversation::Turn> read( history.begin(), history.end() - static_cast<std::ptrdiff_t>( unanswered ) );
        const std::size_t turns_to_replace = turn_in_progress;
        std::size_t dropped = 0;
        std::string failure;
        std::optional<std::string> summary;

        if ( policy.summarizer )
        {
            try
            {
                read.resize( turns_to_replace );
                summary = policy.summarizer( read, stop );

                if ( !summary )
                {
                    failure = "the program's summarizer wrote nothing";
                }
            }
            catch ( const std::exception& thrown )
            {
                failure = std::format( "the program's summarizer failed: {}", thrown.what() );
            }
        } else {
            const Conversation::PromptOptions options = summaryOptions( policy );
            std::string asked_for = policy.instruction.empty() ? defaultCompactionInstruction( policy.summary_tokens ) : policy.instruction;

            // Those too old to be carried are gone but for what the summary says of them.
            if ( std::ranges::any_of( read, []( const Conversation::Turn& turn ) { return !turn.content.images().empty(); } ) )
            {
                asked_for += kDescribeImages;
            }

            const Conversation::Turn instruction{ Conversation::Role::User, { std::move( asked_for ), Conversation::ContentSource::Program } };

            Conversation::Prompt prompt;
            std::vector<std::int32_t> tokens;

            const auto fits = [&]()
                {
                    std::vector<Conversation::Turn> asked = read;
                    asked.push_back( instruction );
                    prompt = render( asked, options );
                    tokens = encode( prompt );

                    return static_cast<dim_t>( tokens.size() ) + policy.summary_tokens <= handle().plan().contextLength();
                };

            // The turn in progress stays word for word anyway, then reasoning goes, then the oldest turns: what
            // is dropped reaches no summary, and still reaches the application.
            if ( !fits() )
            {
                read.resize( turns_to_replace );

                if ( !fits() )
                {
                    clearReasoning( read );

                    while ( !read.empty() && !fits() )
                    {
                        if ( read.size() > 1 )
                        {
                            const std::size_t held = read.size();
                            dropOldestTurns( read );
                            dropped += held - read.size();
                        } else if ( !cutToLeaveRoom( read.front(), tokens.size() + policy.summary_tokens - handle().plan().contextLength() ) ) {
                            read.clear();
                        }
                    }
                }
            }

            if ( read.empty() )
            {
                failure = "there is no room to write a summary";
            } else {
                const std::string earlier = isSummaryTurn( history.front() ) ? history.front().content.text() : std::string{};
                bool worth_another_try = false;
                summary = writeSummary( policy, prompt, tokens, options.template_variables, earlier, stop, failure, worth_another_try );

                // Keeping the tools spares a re-read of the whole conversation, but the instruction not to call
                // one does not always hold, and a model may copy an earlier summary. Once it has done either, the
                // re-read is the smaller cost.
                if ( worth_another_try )
                {
                    Conversation::PromptOptions no_tools = options;
                    no_tools.tools_json.clear();

                    std::vector<Conversation::Turn> asked = read;
                    asked.push_back( instruction );
                    prompt = render( asked, no_tools );
                    tokens = encode( prompt );
                    failure.clear();
                    summary = writeSummary( policy, prompt, tokens, no_tools.template_variables, earlier, stop, failure, worth_another_try );
                }
            }
        }

        if ( !summary )
        {
            AgentEvent failed{ AgentEvent::Kind::CompactionFailed, failure };
            emit( failed );

            return stop.stop_requested() ? CompactionOutcome::Stopped : CompactionOutcome::Failed;
        }

        // Each in the voice it is of (Compaction.md 4, step 6): the model's summary, the person's pictures, the program's
        // words, then what the program said and the message as they were.
        std::vector<Conversation::Turn> opening;
        opening.push_back( { Conversation::Role::Assistant,
            { std::format( "{}\n\n{}", kSummaryHeading, *summary ), Conversation::ContentSource::Model } } );

        const auto images = carriedImages( std::span( history ).first( turns_to_replace ), run != nullptr ? &run->message : nullptr, policy );

        if ( !images.empty() )
        {
            Conversation::Content pictures;

            for ( const Conversation::Content::Part& image : images )
            {
                pictures.add( image );
            }

            opening.push_back( { Conversation::Role::User, std::move( pictures ) } );
        }

        if ( std::string words = programWords( images.empty() ? std::string_view{} : kImagesNote, policy.kept ); !words.empty() )
        {
            opening.push_back( { Conversation::Role::System, { std::move( words ), Conversation::ContentSource::Program } } );
        }

        if ( run != nullptr )
        {
            addMessage( opening, run->said, run->message );
        }

        // The vector the response holds a reference to stays the same object.
        std::vector<Conversation::Turn> replaced;
        replaced.swap( history );

        history = std::move( opening );
        history.insert( history.end(),
            replaced.begin() + static_cast<std::ptrdiff_t>( turns_to_replace + unanswered ), replaced.end() );

        continued_.reset();

        AgentEvent compacted{ AgentEvent::Kind::Compacted, *summary };
        compacted.replaced_turns = std::span<const Conversation::Turn>( replaced ).first( turns_to_replace );
        compacted.dropped_turns = dropped;
        compacted.tokens_before = tokens_before;
        compacted.tokens_after = static_cast<dim_t>( encode( render( history ) ).size() );
        emit( compacted );

        return CompactionOutcome::Compacted;
    }

    bool Agent::hasTurnsToDrop( const CompactionRun& run ) const
    {
        const std::span<const Conversation::Turn> history = session_.conversation();
        const std::size_t pending = history.size() - unansweredTurns( run );

        return pending > compactedHead( history.first( pending ) );
    }

    template<typename TEmit>
    void Agent::dropOldestUnread( const CompactionRun& run, const TEmit& emit )
    {
        const CompactionPolicy& policy = *session_.compaction();
        std::vector<Conversation::Turn>& history = session_.turns();

        const dim_t tokens_before = static_cast<dim_t>( encode( render( history ) ).size() );
        const std::size_t pending = history.size() - unansweredTurns( run );
        const std::size_t first_droppable = compactedHead( std::span( history ).first( pending ) );

        // An earlier summary and its pictures stay; the program's words are written again, since they now say that turns
        // are gone.
        std::vector<Conversation::Turn> opening;

        for ( const Conversation::Turn& turn : std::span( history ).first( first_droppable ) )
        {
            if ( turn.role != Conversation::Role::System )
            {
                opening.push_back( turn );
            }
        }

        opening.push_back( { Conversation::Role::System,
            { programWords( kTurnsDroppedNote, policy.kept ), Conversation::ContentSource::Program } } );

        const auto keepingFrom = [&]( std::size_t first )
            {
                std::vector<Conversation::Turn> remaining = opening;
                remaining.insert( remaining.end(), history.begin() + static_cast<std::ptrdiff_t>( first ), history.end() );

                for ( Conversation::Turn& turn : remaining )
                {
                    turn.reasoning.clear();
                }

                return remaining;
            };

        // What is left goes on from a message, with what the program said before it.
        const auto opensAMessage = [&]( std::size_t index )
            {
                return history[ index ].role == Conversation::Role::System
                    || ( history[ index ].role == Conversation::Role::User
                        && ( index == first_droppable || history[ index - 1 ].role != Conversation::Role::System ) );
            };

        std::size_t first = first_droppable;
        std::vector<Conversation::Turn> remaining = keepingFrom( first );

        while ( first < pending
            && ( !opensAMessage( first )
                || static_cast<dim_t>( encode( render( remaining ) ).size() ) >= compactionTrigger( policy ) ) )
        {
            ++first;

            if ( first == pending || opensAMessage( first ) )
            {
                remaining = keepingFrom( first );
            }
        }

        std::vector<Conversation::Turn> replaced = std::move( remaining );
        replaced.swap( history );

        continued_.reset();

        AgentEvent compacted{ AgentEvent::Kind::Compacted };
        compacted.replaced_turns = std::span<const Conversation::Turn>( replaced ).subspan( first_droppable, first - first_droppable );
        compacted.dropped_turns = first - first_droppable;
        compacted.tokens_before = tokens_before;
        compacted.tokens_after = static_cast<dim_t>( encode( render( history ) ).size() );
        emit( compacted );
    }

    bool Agent::fitsContext( const std::vector<std::int32_t>& tokens ) const noexcept
    {
        return std::cmp_less( tokens.size(), handle().plan().contextLength() );
    }

    template<typename TEmit>
    void Agent::forwardReplyEvent( const Conversation::ReplyEvent& event, Response& response, const TEmit& emit )
    {
        using Kind = Conversation::ReplyEvent::Kind;

        switch ( event.kind )
        {
            case Kind::ReasoningOpened:
                emit( { AgentEvent::Kind::ReasoningOpened } );
                break;

            case Kind::Reasoning:
                response.reasoning += event.text;
                emit( { AgentEvent::Kind::Reasoning, event.text } );
                break;

            case Kind::ReasoningClosed:
                emit( { AgentEvent::Kind::ReasoningClosed } );
                break;

            case Kind::Answer:
                response.text += event.text;
                emit( { AgentEvent::Kind::Answer, event.text } );
                break;

            case Kind::ToolCallOpened:
                emit( { AgentEvent::Kind::ToolCallOpened } );
                break;

            case Kind::ToolCallClosed:
                // A call is reported once it has been answered.
                break;
        }
    }

    template<typename TEmit>
    bool Agent::answerCall( const Conversation::ToolCall& call, const TEmit& emit, std::stop_token halted, ResponseClock& clock, CompactionRun& compaction )
    {
        Session::Asker ask;

        if ( session_.asker() )
        {
            ask = [this, &clock]( const ToolQuestion& question )
                {
                    clock.pause();
                    const ToolAnswer answer = session_.asker()( question );
                    clock.resume();

                    return answer;
                };
        }

        const ResultRoom room = roomForResult( call );

        ToolOutcome outcome = session_.gate().answer( call.name, call.arguments, ask, halted, session_.limits(), room );

        if ( outcome.stopped )
        {
            // Every call in the conversation keeps a result, so the next prompt renders.
            session_.turns().push_back(
                { Conversation::Role::Tool, { std::string( stoppedResult( clock, outcome.ran ) ), Conversation::ContentSource::Tool }, {}, call.name } );

            return false;
        }

        if ( outcome.ran && outcome.result_tokens )
        {
            cutToResultTokens( outcome );
        }

        addResult( call, std::move( outcome ), emit, compaction );

        return true;
    }

    template<typename TEmit>
    void Agent::answerNotRun( const Conversation::ToolCall& call, const TEmit& emit )
    {
        const std::string result = std::format(
            "This tool call was not run: the response reached its limit of {} rounds.", *session_.limits().rounds );

        AgentEvent called{ AgentEvent::Kind::ToolCalled, result };
        called.call = &call;
        called.is_error = true;
        called.decision = ToolDecision::NotRun;
        emit( called );

        session_.turns().push_back( { Conversation::Role::Tool, { result, Conversation::ContentSource::Tool }, {}, call.name } );
    }

    void Agent::answerUnreadable( std::string_view span )
    {
        std::string result( kUnreadableCallResult );
        const auto describe = handle().protocol()->replyGrammar().describe_unreadable_call;
        const std::string why = describe != nullptr ? describe( span ) : std::string{};

        if ( !why.empty() )
            result += " " + why;

        session_.turns().push_back(
            { Conversation::Role::Tool, { std::move( result ), Conversation::ContentSource::Tool }, {}, std::string( kUnreadableCallName ) } );
    }

    void Agent::cutToResultTokens( ToolOutcome& outcome )
    {
        if ( resultTokens( outcome.result ) > *outcome.result_tokens )
        {
            outcome.result = cutResult( outcome.result, *outcome.result_tokens, ", the most this tool may give" );
        }
    }

    dim_t Agent::resultTokens( const Conversation::Content& result )
    {
        dim_t tokens = static_cast<dim_t>( handle().tokenizer().encodeData( result.text() ).size() );

        // A model that takes no pictures reads a line in each one's place, which is counted with the prompt.
        if ( handle().model().readsImages() )
        {
            for ( const Conversation::ImageContent& image : result.images() )
            {
                tokens += preparedImage( image ).tokens();
            }
        }

        return tokens;
    }

    Conversation::Content Agent::cutResult( const Conversation::Content& result, dim_t kept, std::string_view why )
    {
        const std::vector<std::int32_t> tokens = handle().tokenizer().encodeData( result.text() );
        const dim_t total = static_cast<dim_t>( tokens.size() );
        std::vector<Conversation::ImageContent> images = result.images();
        const std::size_t image_count = images.size();
        dim_t text_kept = kept;

        if ( handle().model().readsImages() )
        {
            for ( const Conversation::ImageContent& image : images )
            {
                text_kept -= preparedImage( image ).tokens();
            }

            while ( text_kept < 0 && !images.empty() )
            {
                text_kept += preparedImage( images.back() ).tokens();
                images.pop_back();
            }
        }

        std::string text = result.text();

        if ( total > text_kept )
        {
            text = handle().tokenizer().decode(
                std::span<const std::int32_t>( tokens.data(), static_cast<std::size_t>( std::max<dim_t>( text_kept, 0 ) ) ) );

            dropIncompleteLastCharacter( text );
            text += std::format( "\n[The result was cut to its first {} of {} tokens{}.]", text_kept, total, why );
        }

        if ( images.size() < image_count )
        {
            text += std::format( "\n[{} of its {} pictures were left out for want of room.]", image_count - images.size(), image_count );
        }

        Conversation::Content cut( std::move( text ), Conversation::ContentSource::Tool );

        for ( Conversation::ImageContent& image : images )
        {
            cut.add( Conversation::Content::Image( std::move( image ), Conversation::ContentSource::Tool ) );
        }

        return cut;
    }

    std::string_view Agent::stoppedResult( const ResponseClock& clock, bool while_running ) noexcept
    {
        if ( clock.expired() )
        {
            return while_running ? kOutOfTimeWhileRunningResult : kOutOfTimeResult;
        }

        return while_running ? kStoppedWhileRunningResult : kStoppedResult;
    }

    template<typename TEmit>
    void Agent::addResult( const Conversation::ToolCall& call, ToolOutcome outcome, const TEmit& emit, CompactionRun& compaction )
    {
        Conversation::Content& result = outcome.result;
        bool is_error = outcome.is_error;
        std::vector<Conversation::Turn>& history = session_.turns();

        history.push_back( { Conversation::Role::Tool, result, {}, call.name } );

        std::vector<std::int32_t> prompt_tokens = nextRound().tokens;

        if ( tokensOverReplyRoom( prompt_tokens ) > 0 && compactionIsDue( prompt_tokens, compaction )
            && compactNow( compaction, emit ) )
        {
            prompt_tokens = nextRound().tokens;
        }

        if ( tokensOverReplyRoom( prompt_tokens ) > 0 )
        {
            const Conversation::Content whole = std::move( result );
            const dim_t total = resultTokens( whole );
            dim_t kept = total - tokensOverReplyRoom( prompt_tokens );

            result = Conversation::Content( std::format(
                "Error: the result of '{}' was {} tokens, and the context has no room left for it.", call.name, total ),
                Conversation::ContentSource::Tool );
            is_error = true;

            while ( kept > 0 )
            {
                Conversation::Content cut = cutResult( whole, kept, " to fit the context" );

                history.back().content = cut;
                prompt_tokens = nextRound().tokens;

                if ( tokensOverReplyRoom( prompt_tokens ) <= 0 )
                {
                    result = std::move( cut );
                    is_error = false;

                    break;
                }

                kept -= tokensOverReplyRoom( prompt_tokens );
            }

            history.back().content = result;
        }

        const std::string words = history.back().content.text();

        AgentEvent called{ AgentEvent::Kind::ToolCalled, words };
        called.call = &call;
        called.is_error = is_error;
        called.decision = outcome.decision;
        called.duration = outcome.duration;
        called.returned_bytes = outcome.returned_bytes;
        called.exposes = outcome.exposes;
        emit( called );
    }

    ResultRoom Agent::roomForResult( const Conversation::ToolCall& call )
    {
        // Measured as addResult will measure it: the next prompt with the call's turn in place, holding nothing yet.
        std::vector<Conversation::Turn>& history = session_.turns();

        history.push_back( { Conversation::Role::Tool, {}, {}, call.name } );
        const dim_t over = tokensOverReplyRoom( nextRound().tokens );
        history.pop_back();

        return ResultRoom{ std::max<dim_t>( -over, 0 ), [this]( std::string_view text )
            {
                return static_cast<dim_t>( handle().tokenizer().encodeData( std::string( text ) ).size() );
            } };
    }

    dim_t Agent::replyRoom() const noexcept
    {
        const std::optional<CompactionPolicy>& policy = session_.compaction();
        const dim_t limit = handle().plan().contextLength();

        if ( !policy || policy->summary_tokens >= limit )
        {
            return 1;
        }

        return std::max<dim_t>( policy->summary_tokens, 1 );
    }

    dim_t Agent::tokensOverReplyRoom( const std::vector<std::int32_t>& tokens ) const noexcept
    {
        return static_cast<dim_t>( tokens.size() ) - ( handle().plan().contextLength() - replyRoom() );
    }

    void Agent::dropIncompleteLastCharacter( std::string& text )
    {
        std::size_t start = text.size();
        int continuation = 0;

        while ( start > 0 && continuation < 3 && ( static_cast<unsigned char>( text[ start - 1 ] ) & 0xC0 ) == 0x80 )
        {
            --start;
            ++continuation;
        }

        if ( start == 0 )
        {
            return;
        }

        const auto lead = static_cast<unsigned char>( text[ start - 1 ] );
        const int length = ( lead & 0x80 ) == 0 ? 1 : ( lead & 0xE0 ) == 0xC0 ? 2 : ( lead & 0xF0 ) == 0xE0 ? 3 : 4;

        if ( continuation + 1 < length )
        {
            text.erase( start - 1 );
        }
    }
}
