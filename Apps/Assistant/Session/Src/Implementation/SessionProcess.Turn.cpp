/**
 * @file SessionProcess.Turn.cpp
 * @brief A turn: the agent's events, the calls it makes and how the person is asked about them.
 *        Part of SessionProcess's bodies; the interface is Assistant.SessionProcess.ixx.
 */

module Assistant.SessionProcess;

import std;
import nlohmann.json;
import Assistant.SessionProcessDetail;
import Assistant.CommandShell;
import Assistant.CommandTool;
import Assistant.ConversationStore;
import Assistant.ConversationSummary;
import Assistant.Creations;
import Assistant.Journal;
import Assistant.IgnoreRules;
import Assistant.KvCacheChoice;
import Assistant.ProjectApp;
import Assistant.ProjectPlacement;
import Assistant.ProjectStore;
import Assistant.ProjectsFolder;
import Assistant.WorkspaceFolder;
import Assistant.ExposureRecord;
import Assistant.MemoryHolder;
import Assistant.MilaLicense;
import Assistant.Models;
import Assistant.Offers;
import Assistant.WorkspaceChanges;
import Assistant.PromptFile;
import Assistant.ProgramSetup;
import Assistant.PromptTool;
import Assistant.ResidentAgent;
import Assistant.RoundTimer;
import Assistant.SearchKeyFile;
import Assistant.SearchKeyStore;
import Assistant.Settings;
import Assistant.SettingsFile;
import Assistant.SetupSteps;
import Assistant.StoreFile;
import Assistant.TaskPlan;
import Assistant.Understanding;
import Assistant.WebSearch;
import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::dim_t;
    using Mila::Dnn::GenerateStatus;
    using Mila::Dnn::WeightQuantization;
    using Mila::Dnn::Compute::DeviceOutOfMemoryError;
    using Mila::Dnn::Conversation::Role;
    using Mila::Dnn::Conversation::ToolCall;
    using Mila::Dnn::Conversation::Turn;
    using Mila::Deployment::DeploymentRequest;
    using Mila::Deployment::DeploymentRefusedError;
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

    void SessionProcess::respond( const nlohmann::json& request )
    {
        const std::string text = request.value( "text", std::string{} );

        // A reply Mila begins on its own, from the app's line rather than the person's words (programClosed).
        const bool from_app = request.value( "app", false );

        // Held for the whole turn, as the reading thread set it; a reply of Mila's own that gave way to the person
        // cleared it as it ended.
        busy_ = true;

        if ( !licenseAccepted() )
        {
            busy_ = false;
            sendError( std::string( kLicenseFirst ), "turn" );
            sendState();

            return;
        }

        if ( !model_.resident() )
        {
            busy_ = false;
            sendError( "No model is loaded. Choose one from the model menu.", "turn" );
            sendState();

            return;
        }

        // The setup's chat hands off: what the person writes there once the setup is over starts their first chat of
        // their own, in no project and with no folder, as Mila's last words there say (AssistantOnboarding.md 4.4). Every
        // other chat can be resumed (AssistantInterface.md 4.7). The page begins the new chat first; this holds whatever
        // page sends.
        if ( !conversation_ended_.empty() )
        {
            newConversation( nlohmann::json::object() );
        }

        // A long quiet gap ends the chat, judged now that the person writes again, never by a timer, so nothing is cut
        // off while they think or are away (AssistantMasterSession.md 5).
        // A program closing is no one writing: the chat it ran in goes on however long it was open.
        const auto now = std::chrono::system_clock::now();

        if ( !from_app && !conversation_id_.empty() && last_message_.has_value() && now - *last_message_ > kQuietGap )
        {
            newConversation( nlohmann::json::object() );
        }

        if ( !from_app )
        {
            last_message_ = now;
        }

        // Where the person is when they write: the Workspace, or one project, whose folder and tools the reply works with
        // (AssistantMasterSession.md 4.2).
        const nlohmann::json focus = request.value( "focus", nlohmann::json( nullptr ) );
        const std::string asked = focus.is_string() ? focus.get<std::string>() : std::string{};
        const std::string context = projectOf( asked ).has_value() ? asked : std::string{};

        // A chat has one context: a message written in another begins a new chat there, the conversation going on
        // (Todd, 2026-12-15). The chat under way is stored first, with the folder it had.
        const bool written = std::ranges::any_of( conversation_messages_,
            []( const nlohmann::json& message ) { return message.is_object() && message.value( "role", std::string{} ) == "user"; } );
        const bool elsewhere = !conversation_id_.empty() && written && context != conversation_context_;

        if ( elsewhere )
        {
            beginChatIn( context );
        }

        useFocus( context );

        if ( conversation_id_.empty() )
        {
            conversation_id_ = store_.newIdentifier();
            conversation_created_ = timestamp();
            conversation_messages_ = nlohmann::json::array();
            conversation_context_ = context;
            startUnnamed();
        }
        else if ( !written )
        {
            // A chat with nothing written yet is kept where its first message is.
            conversation_context_ = context;
        }

        // Stored at once with the person's message, so the list shows the conversation on send and a quit during
        // the reply keeps what they wrote; the reply is stored when it ends (Todd, 2026-11-13).
        conversation_messages_.push_back( { { "role", "user" }, { "content", text }, { "thought", nullptr },
            { "tool_calls", nullptr }, { "attachments", nullptr }, { "stats", nullptr },
            { "focus", conversation_project_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_project_ ) } } );

        // The app's line, shown as one and not as the person's words.
        if ( from_app )
        {
            conversation_messages_.back()[ "app" ] = true;
        }

        Turn sent;
        sent.role = Role::User;
        sent.content = text;
        saveConversation( &sent );
        sendConversations();

        turn_id_ = std::format( "turn-{}", ++turn_number_ );
        round_ = 0;
        turn_ = TurnRecord{};
        turn_calls_ = nlohmann::json::array();
        announced_call_id_.clear();
        app_versions_refused_ = 0;
        compacted_in_turn_ = false;

        const std::stop_token stop = [this]
            {
                std::lock_guard<std::mutex> lock( stop_mutex_ );

                // A fresh source per turn, so a stop asked for during one reply never ends the next; one asked for
                // since this turn was accepted stops it at once.
                stop_ = std::stop_source{};

                if ( stop_asked_.load() )
                {
                    stop_.request_stop();
                }

                return stop_.get_token();
            }();

        // The person wrote before this reply of Mila's own had its stop: it gives way at once.
        if ( from_app )
        {
            std::lock_guard<std::mutex> starting( reply_start_mutex_ );

            if ( !own_reply_ )
            {
                std::lock_guard<std::mutex> lock( stop_mutex_ );
                stop_.request_stop();
            }
        }

        work_ = Work::Turn;
        sendState();

        Mila::Agents::Agent& agent = model_.agent();
        RoundTimer timer;

        const auto began = std::chrono::steady_clock::now();
        memory_holder_.use( agent.model().model().getDeviceId() );

        // What a person waits for before the round starts, which the round's own prefill time leaves out.
        Mila::Logging::Logger::info( std::format( "{}: the model's memory held after {:.0f} ms", turn_id_,
            std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - began ).count() ) );

        // The page adds the person's words as they send them; the app's line it learns here.
        if ( from_app )
        {
            send( "turn.app_line", { { "conversation_id", conversation_id_ }, { "text", text } } );
        }

        // After the hold, so the page shows "Getting ready" in the turn's place while memory comes back.
        send( "turn.begin", { { "stream_id", kStreamId }, { "turn_id", turn_id_ },
            { "conversation_id", conversation_id_ } } );

        std::optional<Mila::Agents::Response> responded;

        // The first message that turns the chat to a project is given the project's note, records and app, as data (5.6).
        std::vector<ToolCall> placed = placedCalls();

        // Every message is told the date and time it was written and where the person is, after it, so the prompt before
        // it never changes and nothing is read again for the clock or the focus (AssistantMasterSession.md 4.1).
        if ( session().gate().find( kWhereAndWhenName ) != nullptr )
        {
            placed.insert( placed.begin(), ToolCall{ std::string( kWhereAndWhenName ), "{}" } );
        }

        // How a program this chat opened ended, until the model has read it: in Mila's own reply as it closes, or with
        // the person's next message when they wrote first (AssistantWindowPrograms.md 3).
        if ( session().gate().find( ProgramTool::kResultName ) != nullptr )
        {
            for ( const std::string& path : program_results_.unread( conversation_id_ ) )
            {
                placed.push_back( ToolCall{ std::string( ProgramTool::kResultName ), nlohmann::json{ { "path", path } }.dump() } );
            }
        }

        round_record_.reset();

        if ( recordsRounds( settings_, Mila::getAPIVersion().getPreRelease() ) )
        {
            round_record_.emplace( RoundRecord::pathFor( store_.directory(), conversation_id_ ) );

            if ( !round_record_->good() )
            {
                Mila::Logging::Logger::warning( std::format( "{}: the round record of {} could not be opened", turn_id_,
                    conversation_id_ ) );
                round_record_.reset();
            }
        }

        try
        {
            responded = agent.respond( text, placed,
                [&]( const AgentEvent& event ) { onAgentEvent( event, timer, stop ); }, stop );

            // Closed with the turn, so a conversation deleted between turns takes its record with it.
            round_record_.reset();
        }
        catch ( const DeviceOutOfMemoryError& )
        {
            round_record_.reset();
            // The agent left the conversation as it was and the model loaded, so the message stored on send is
            // taken back out -- with the conversation, when it was its first -- and the person can send it again.
            memory_holder_.idle();
            conversation_messages_.erase( conversation_messages_.size() - 1 );

            if ( conversation_messages_.empty() )
            {
                store_.remove( conversation_id_ );
                forgetConversation();
            }
            else
            {
                saveConversation();
            }

            sendConversations();
            send( "turn.end", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "finish", "error" },
                { "answer", turn_.answer } } );
            sendError( "Another application is using the GPU's memory, so Mila could not answer. Your message "
                "was not added to the conversation; send it again once that application is done.", "turn" );

            work_ = Work::None;
            offerToolsAtTurnEnd();

            if ( std::exchange( setup_ended_in_turn_, false ) )
            {
                endSetupChat();
            }

            busy_ = false;
            sendState();

            return;
        }

        memory_holder_.idle();

        // Told once: the project's own calls are not placed again while the chat stays with it.
        if ( !conversation_project_.empty() )
        {
            introduced_projects_.insert( conversation_project_ );
        }

        const Mila::Agents::Response& answered = *responded;

        // A reply that ended on a failed try, its step never marked, leaves no step in progress for work that stopped:
        // the step is closed as failed (Todd, 2026-12-13: "The plan WAS tried but it failed"). So does one that ended
        // with no words at all, which asked the person nothing (Todd, 2026-12-19: "The work failed Claude. The user has
        // no indication"). A step the reply left open on a question to the person stays open.
        const bool silent = turn_.answer.find_first_not_of( " \t\r\n" ) == std::string::npos && !stop.stop_requested();

        if ( ( lastWorkFailed() || silent ) && plan_.failOpenStep() )
        {
            sendState();
        }

        if ( answered.rounds == 0 && answered.status == GenerateStatus::ContextOverflow )
        {
            send( "info", { { "text", std::format( "The prompt is {} tokens and the context is {}, so there is no "
                "room to answer. Start a new conversation, or choose a longer context.",
                agent.model().tokenizer().encode( agent.prompt( text ).text ).size(), agent.plan().contextLength() ) } } );
        }

        // A reply that left its chat unnamed is followed by the question of its name, within the turn, so the name shows
        // as this reply's and is stored with it.
        if ( answered.status == GenerateStatus::Success && !stop.stop_requested() )
        {
            nameUnnamedChat( stop );
        }

        // The reply is stored next, as this message of the conversation, which is how the page keeps it.
        send( "turn.end", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "finish", turnFinish() },
            { "answer", turn_.answer }, { "message", conversation_messages_.size() } } );

        work_ = Work::None;

        // A call stopped before its result came in still changed what the chat is offered.
        offerToolsAtTurnEnd();

        // The setup ended in this turn, and its last reply was the interview's: the chat ends with it.
        if ( std::exchange( setup_ended_in_turn_, false ) )
        {
            endSetupChat();
        }

        recordTurn();

        // The conversation reached its context: the chat goes on as a new one, from the summary (AssistantMasterSession.md 5).
        if ( std::exchange( compacted_in_turn_, false ) && !conversation_id_.empty() && conversation_ended_.empty() )
        {
            rollOverChat();
        }

        busy_ = false;

        sendState();
        sendConversations();
    }

    void SessionProcess::programClosed( const nlohmann::json& request )
    {
        const std::string chat = request.value( "chat", std::string{} );
        const std::string name = request.value( "name", std::string{} );

        // In another chat, or with nothing left unread (the person wrote and their reply read it), nothing is said here.
        if ( chat.empty() || chat != conversation_id_ || !conversation_ended_.empty() || program_results_.unread( chat ).empty() )
        {
            return;
        }

        {
            std::lock_guard<std::mutex> starting( reply_start_mutex_ );

            // A reply under way, or the person's message waiting for one: their next turn places what is unread.
            if ( busy_.exchange( true ) )
            {
                return;
            }

            own_reply_ = true;
            stop_asked_ = false;
        }

        nlohmann::json own = { { "type", "turn.send" }, { "text", std::format( "{} was closed.", name ) }, { "app", true } };
        own[ "focus" ] = conversation_context_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_context_ );

        respond( own );

        std::lock_guard<std::mutex> starting( reply_start_mutex_ );
        own_reply_ = false;
    }

    void SessionProcess::onAgentEvent( const AgentEvent& event, RoundTimer& timer, const std::stop_token& stop )
    {
        using Kind = AgentEvent::Kind;

        switch ( event.kind )
        {
            case Kind::RoundBegan:
                ++round_;
                context_used_ = event.prompt_tokens;
                sendState();
                timer.begin();
                break;

            case Kind::Token:
                timer.token();
                break;

            case Kind::ReasoningOpened:
                send( "turn.thought_break", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ } } );
                break;

            case Kind::Reasoning:
                // With the round's count so far: the page cannot count tokens from text, and a long thought
                // otherwise shows the person nothing moving.
                send( "turn.text", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ },
                    { "channel", "thought" }, { "text", event.text }, { "tokens", timer.tokens() } } );
                break;

            case Kind::Answer:
                sendText( "answer", event.text );
                break;

            case Kind::ToolCalled:
                callAnswered( *event.call, event.text, event.is_error, event.exposes );
                break;

            case Kind::MalformedToolCall:
                unreadableCall( event.text );
                break;

            case Kind::RoundEnded:
                endRound( timer, event, stop );
                break;

            // A step of the turn, shown in its place among the rounds as a call is, not a notice beside the turn (Todd,
            // 2026-12-01: "It should just be part of the flow").
            case Kind::CompactionBegan:
                sendCompaction( "began", event );
                break;

            case Kind::Compacted:
                compacted_in_turn_ = true;
                context_used_ = event.tokens_after;
                sendState();
                sendCompaction( "compacted", event );
                break;

            case Kind::CompactionFailed:
                sendCompaction( "failed", event );
                break;

            // RepetitionGuard.md 6 (Todd, 2026-12-05): a recovery is silent, marked only in the turn; an ending is said
            // plainly, without the mechanism.
            case Kind::LoopInterrupted:
                send( "turn.loop_interrupted", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ },
                    { "kind", event.call_cycle ? "calls" : "lines" }, { "ends_response", event.ends_response } } );

                if ( event.ends_response )
                {
                    send( "info", { { "text", event.call_cycle
                        ? "Mila stopped this reply because the model kept making the same call."
                        : "Mila stopped this reply because the model kept repeating itself." } } );
                }

                break;

            case Kind::ReasoningClosed:
            case Kind::ToolCallOpened:
                break;
        }

        // After the switch, so a round that begins is written under its own number.
        if ( round_record_ )
        {
            round_record_->record( event, turn_id_, round_, event.kind == Kind::RoundBegan ? timestamp() : std::string{} );
        }
    }

    void SessionProcess::sendText( std::string_view channel, std::string_view text )
    {
        send( "turn.text", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ },
            { "channel", channel }, { "text", text } } );
    }

    void SessionProcess::sendCompaction( std::string_view phase, const AgentEvent& event )
    {
        const auto tokens = []( const std::optional<dim_t>& count )
        {
            return count ? nlohmann::json( *count ) : nlohmann::json( nullptr );
        };

        send( "turn.compaction", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ },
            { "phase", phase }, { "tokens_before", tokens( event.tokens_before ) }, { "tokens_after", tokens( event.tokens_after ) },
            { "dropped_turns", event.dropped_turns }, { "text", event.text } } );
    }

    void SessionProcess::endRound( const RoundTimer& timer, const AgentEvent& event, const std::stop_token& stop )
    {
        const Mila::Dnn::Conversation::Reply& reply = *event.reply;
        const Mila::Agents::Agent& agent = model_.agent();

        const int thought_tokens = reply.reasoning.empty()
            ? 0 : static_cast<int>( agent.model().tokenizer().encode( reply.reasoning ).size() );

        // The agent runs a round's calls when the round finished them.
        const bool called = !reply.tool_calls.empty() && !session().tools().empty()
            && event.status == GenerateStatus::Success && !stop.stop_requested();

        send( "turn.round_end", {
            { "stream_id", kStreamId },
            { "turn_id", turn_id_ },
            { "round", round_ },
            { "prefill_ms", std::round( timer.prefillMilliseconds() ) },
            { "tokens_per_second", std::round( timer.decodeRate() * 10.0 ) / 10.0 },
            { "tokens", timer.tokens() },
            { "thought_tokens", thought_tokens },
            { "finish", called ? std::string_view( "tool_call" ) : finishName( event.status ) } } );

        Mila::Logging::Logger::info( std::format( "{} round {}: first token after {:.0f} ms, {} tokens at {:.1f} per second, {}",
            turn_id_, round_, timer.prefillMilliseconds(), timer.tokens(), timer.decodeRate(),
            called ? std::string_view( "tool_call" ) : finishName( event.status ) ) );

        ++turn_.rounds;
        turn_.prefill_ms += timer.prefillMilliseconds();
        turn_.tokens += timer.tokens();
        turn_.decoded_tokens += std::max( timer.tokens() - 1, 0 );
        turn_.decode_seconds += timer.decodeSeconds();
        turn_.last_status = event.status;
        turn_.last_called = called;

        const auto append = []( std::string& into, const std::string& part )
            {
                if ( part.empty() )
                {
                    return;
                }

                into += into.empty() ? "" : "\n\n";
                into += part;
            };

        append( turn_.thought, reply.reasoning );
        append( turn_.answer, reply.content );
    }

    ToolAnswer SessionProcess::askAboutCall( const Mila::Agents::ToolQuestion& question )
    {
        const std::string call_id = announceCall( question.name, question.arguments );

        std::promise<ToolAnswer> answer;
        std::future<ToolAnswer> decision = answer.get_future();

        // A call that cannot run where the person is reaches nothing, so they are not asked: it says why (focusRefusal).
        const bool works_in_folder = question.needs.reads_files || question.needs.writes_files || question.needs.runs_programs;

        if ( focusRefusal( question.name, works_in_folder ).has_value() )
        {
            return ToolAnswer::Once;
        }

        // A chat that has a folder is not asked for another: the call says which it has.
        const bool folder_asked = question.name == kRequestFolderName;

        if ( folder_asked && conversation_folder_ )
        {
            return ToolAnswer::Once;
        }

        // A session of a project works in the project's own folder, which the person agreed to with the project: asked
        // for, it is used at once, with no question (Todd's walk, 2026-12-07: "The Project already has a folder that has
        // been created by Mila").
        if ( folder_asked )
        {
            const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

            if ( const std::string own = project.has_value() ? madeOrHeldFolder( *project ) : std::string{}; !own.empty() )
            {
                std::lock_guard<std::mutex> lock( approval_mutex_ );
                chosen_folder_ = own;

                return ToolAnswer::Once;
            }
        }

        // A file call in a chat with no folder can reach nothing, since the grant holds none, so the person is not
        // asked about it: the grant refuses it, and the prompt has the model ask for a folder.
        const bool needs_folder = question.needs.reads_files || question.needs.writes_files || question.needs.runs_programs;

        // The workspace's own tools run unasked in a chat that has not read from outside (AssistantInterface.md 5.6). In
        // one that has, find_records is asked with its words shown, and open_place asks only when several places fit,
        // for the person to choose, so their names never reach the model.
        nlohmann::json places = nlohmann::json::array();

        if ( question.name == kFindRecordsName && question.exposure.empty() )
        {
            return ToolAnswer::Once;
        }

        // A name is in the person's view at once, and theirs to change, in any chat (5.6); the chat on hold, the date and
        // where the person is change nothing.
        if ( question.name == kNameChatName || question.name == kWhereAndWhenName )
        {
            return ToolAnswer::Once;
        }

        // How a program the person ran ended is what run_program's own call, asked about, brought in.
        if ( question.name == ProgramTool::kResultName )
        {
            return ToolAnswer::Once;
        }

        // A file written in the project's own folder, held at Read and change, runs in any chat: the person gave the
        // project that folder to work in, and every write is on record (5.6 rule 1's exception, Todd, 2026-11-28). A
        // file read there runs unasked too, at either access, since reading is less than writing (Todd's walk 15,
        // 2026-11-29). A command, which also writes, is not a file write.
        const bool in_project_folder = conversation_folder_ && conversation_folder_from_project_;
        const bool project_changes = in_project_folder && conversation_folder_access_ == Mila::Agents::FolderAccess::ReadWrite;
        const bool file_call = !question.needs.runs_programs && !question.needs.uses_network;
        const bool project_file_read = file_call && question.needs.reads_files && !question.needs.writes_files && in_project_folder;
        // The project's app is one of these: the person asked for it, and every version is checked, kept in the project's
        // history and journalled (Todd, 2026-12-12, after a card for it: "I already asked for an app, why does Mila ask
        // for permission?").
        const bool project_file_write = file_call && question.needs.writes_files && project_changes;

        if ( project_file_read || project_file_write )
        {
            return ToolAnswer::Once;
        }

        // A project's records are its files in another shape (AssistantProjectApps.md 5), so reading them runs unasked
        // as reading a file in its folder does; a search of every project's records is asked as find_records is, in a
        // chat that has read from outside. Found in Todd's first run, 2026-12-12: list_records waited on a card.
        if ( DataTools::isDataTool( question.name ) && !conversation_project_.empty() )
        {
            const nlohmann::json given = nlohmann::json::parse( question.arguments.begin(), question.arguments.end(), nullptr, false );
            const bool across_workspace = question.name == DataTools::kSearchName && given.is_object()
                && given.value( "scope", nlohmann::json( nullptr ) ) == "workspace";

            if ( !across_workspace || question.exposure.empty() )
            {
                return ToolAnswer::Once;
            }
        }

        // A command with no network in the project's own folder may be allowed for the rest of this chat, which the
        // session keeps, since the gate keeps no such answer for a tool that can reach the network. Until history
        // restores what a command changed, it is the person's yes, once a chat (Todd's walk 15, 2026-11-29).
        const bool offline_project_command = question.name == CommandTool::kName && project_changes
            && !CommandTool::asksForNetwork( question.arguments );

        if ( offline_project_command && commands_allowed_for_chat_ )
        {
            return ToolAnswer::Once;
        }

        // Mila makes a project, or moves this chat into one, once the person agreed in words, in a chat that has not read
        // from outside; in one that has, what came in may have asked for it, so the person is asked every time (5.4, 5.6;
        // AssistantProjects.md 7.4, Todd, 2026-12-07: "User interaction should be conversational when it can be").
        // The workspace's structure is changed as the person changes it in the window, unasked in a chat that has not read
        // from outside (Todd, 2026-12-10); a deletion cannot be undone, so it is always asked, below.
        const bool changes_structure = question.name == kMakeProjectName || question.name == kChangeProjectName
            || question.name == kRenameChatName;

        if ( changes_structure && question.exposure.empty() )
        {
            return ToolAnswer::Once;
        }

        // A note runs in every chat, waiting for the person when this one has read from outside; reading the project's
        // note changes nothing (5.6).
        if ( question.name == kNoteUnderstandingName || question.name == kReadProjectNotesName )
        {
            return ToolAnswer::Once;
        }

        if ( question.name == kOpenPlaceName )
        {
            places = question.exposure.empty() ? nlohmann::json::array() : placesFor( std::string( question.arguments ) );

            if ( places.size() < 2 )
            {
                return ToolAnswer::Once;
            }
        }

        if ( needs_folder && !conversation_folder_ )
        {
            return ToolAnswer::Once;
        }

        // What goes out is approved call by call (AssistantInterface.md 5.7), and a folder is chosen each time it is
        // asked for: no answer covers the conversation. Nor does one in a chat that has read from outside, for a
        // call that writes or runs (5.6), as the gate decides.
        const bool exposed_and_acting = !question.exposure.empty() && ( question.needs.writes_files || question.needs.runs_programs );
        // A program with a window can read the screen and draw over the person's windows, and a rebuild is a new one,
        // so it is asked every time (AssistantWindowPrograms.md 3).
        const bool window_program = question.name == ProgramTool::kName;
        const bool every_time = !offline_project_command && ( question.needs.uses_network || folder_asked || exposed_and_acting
            || question.name == kFindRecordsName || changes_structure || question.name == kDeleteName || !places.empty()
            || window_program );

        // A folder starts read-only, so the first call that changes a file also asks to change files there.
        const bool changes_folder = question.needs.writes_files && conversation_folder_
            && conversation_folder_access_ == Mila::Agents::FolderAccess::Read;

        const std::vector<std::string> choices = every_time
            ? std::vector<std::string>{ "allow_once", "deny" }
            : std::vector<std::string>{ "allow_once", "allow_conversation", "deny" };

        {
            std::lock_guard<std::mutex> lock( approval_mutex_ );

            if ( stop_asked_.load() )
            {
                return ToolAnswer::Deny;
            }

            chosen_folder_.reset();
            chosen_place_.reset();
            approval_.emplace( Approval{ turn_id_, call_id, std::move( answer ), !every_time, folder_asked, places } );
        }

        nlohmann::ordered_json approval = { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "call_id", call_id },
            { "choices", choices }, { "reaches", reaches( question ) },
            { "changes_folder", changes_folder ? conversationFolder() : nlohmann::json( nullptr ) },
            { "has_read", hasRead( question ) },
            { "not_in_your_words", notInPersonsWords( question ) } };

        // A session in a project of sessions alone is offered the project's own folder first (10.1); a chat in a project
        // that works in its folder holds it already and is never asked.
        if ( folder_asked )
        {
            nlohmann::json offered = nlohmann::json::array();
            const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

            if ( const std::string own = project.has_value() ? madeOrHeldFolder( *project ) : std::string{}; !own.empty() )
            {
                offered.push_back( { { "path", own }, { "access", "read_write" } } );
            }

            approval[ "folders" ] = std::move( offered );
        }

        // The project the call would make, where its folder would be, and that this chat moves into it, in place of the
        // call's arguments (AssistantProjects.md 7.4).
        if ( question.name == kMakeProjectName )
        {
            nlohmann::json proposed = projectProposal( question.arguments, {} );
            const std::string name = proposed.value( "name", std::string{} );

            try
            {
                const std::filesystem::path folder = projectFolderFor( newProjectsFolder(), name );

                // Named as it will be made: with its folder's number when the name's folder is taken (projectNameFor).
                proposed[ "folder" ] = utf8Of( folder );
                proposed[ "name" ] = projectNameFor( name, folder );
            }
            catch ( const std::exception& )
            {
                // No documents folder: the call says so when it runs, and the card shows no folder.
            }

            approval[ "project" ] = std::move( proposed );
        }

        if ( !places.empty() )
        {
            approval[ "places" ] = places;
        }

        send( "turn.tool_approval", std::move( approval ) );

        const ToolAnswer decided = decision.get();

        // A stop answers the wait with Deny that the person never gave, so the stored call keeps no decision.
        if ( !stop_asked_.load() )
        {
            storedCall( call_id )[ "decision" ] = answerName( decided );
        }

        if ( changes_folder && decided != ToolAnswer::Deny && !stop_asked_.load() )
        {
            allowChangesInFolder();
        }

        if ( offline_project_command && decided == ToolAnswer::ForConversation && !stop_asked_.load() )
        {
            commands_allowed_for_chat_ = true;
            sendState();
        }

        return decided;
    }

    void SessionProcess::allowChangesInFolder()
    {
        conversation_folder_access_ = Mila::Agents::FolderAccess::ReadWrite;

        try
        {
            grantChat();
        }
        catch ( const std::invalid_argument& )
        {
            // The folder has gone: the grant is unchanged, so the call fails and says why.
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
        }

        sendState();
    }

    nlohmann::json SessionProcess::reaches( const Mila::Agents::ToolQuestion& question )
    {
        const auto shown = []( const std::filesystem::path& path )
            {
                const std::u8string text = path.u8string();

                return std::string( text.begin(), text.end() );
            };

        nlohmann::json folders = nlohmann::json::array();

        for ( const Mila::Agents::GrantFolder& folder : question.grant.folders() )
        {
            folders.push_back( { { "path", shown( folder.folder ) },
                { "access", folder.access == Mila::Agents::FolderAccess::ReadWrite ? "read_write" : "read" } } );
        }

        nlohmann::json program_folders = nlohmann::json::array();

        for ( const std::filesystem::path& folder : question.grant.programFolders() )
        {
            // Windows' long-path prefix, which the person never wrote; a POSIX path never carries it.
            std::filesystem::path::string_type plain = folder.native();
            const std::filesystem::path::string_type long_path_prefix = std::filesystem::path( R"(\\?\)" ).native();

            if ( plain.starts_with( long_path_prefix ) )
            {
                plain.erase( 0, long_path_prefix.size() );
            }

            program_folders.push_back( shown( std::filesystem::path( plain ) ) );
        }

        const bool network = question.grant.network()
            && ( question.name != CommandTool::kName || CommandTool::asksForNetwork( question.arguments ) );

        return { { "folders", std::move( folders ) }, { "program_folders", std::move( program_folders ) },
            { "network", network }, { "runs_programs", question.grant.runsPrograms() } };
    }

    nlohmann::json SessionProcess::hasRead( const Mila::Agents::ToolQuestion& question ) const
    {
        if ( question.exposure.empty() )
        {
            return nullptr;
        }

        nlohmann::json sources = nlohmann::json::array();

        for ( auto source = question.exposure.rbegin(); source != question.exposure.rend() && sources.size() < 3; ++source )
        {
            // A conversation reopened from before the mark was stored knows only the tool.
            sources.push_back( {
                { "name", source->tool },
                { "summary", source->arguments.empty() ? source->tool : callSummary( prompt_tools_, source->tool, source->arguments ) },
                { "time", source->when ? nlohmann::json( std::format( "{:%FT%TZ}",
                    std::chrono::floor<std::chrono::milliseconds>( *source->when ) ) ) : nlohmann::json( nullptr ) } } );
        }

        return { { "count", question.exposure.size() }, { "latest", std::move( sources ) } };
    }

    nlohmann::json SessionProcess::notInPersonsWords( const Mila::Agents::ToolQuestion& question ) const
    {
        if ( question.exposure.empty() )
        {
            return nullptr;
        }

        const std::string_view argument = question.name == WebSearch::kName ? "query"
            : question.name == "read_web_page" ? "url" : std::string_view{};

        if ( argument.empty() )
        {
            return nullptr;
        }

        const nlohmann::json arguments = nlohmann::json::parse( question.arguments, nullptr, false );

        if ( !arguments.is_object() || !arguments.contains( argument ) || !arguments[ argument ].is_string() )
        {
            return nullptr;
        }

        const std::string sent = arguments[ argument ].get<std::string>();

        for ( const nlohmann::json& message : conversation_messages_ )
        {
            if ( message.value( "role", std::string{} ) == "user"
                && message.value( "content", std::string{} ).find( sent ) != std::string::npos )
            {
                return nullptr;
            }
        }

        return sent;
    }

    void SessionProcess::callAnswered( const ToolCall& call, std::string_view result, bool is_error, bool exposes )
    {
        // A call the rules decided was not asked about, so it has not been announced yet.
        const std::string call_id = announced_call_id_.empty() ? announceCall( call.name, call.arguments ) : announced_call_id_;
        announced_call_id_.clear();

        send( "turn.tool_result", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "call_id", call_id },
            { "result", result }, { "is_error", is_error } } );

        nlohmann::json& stored = storedCall( call_id );
        stored[ "result" ] = result;
        stored[ "is_error" ] = is_error;

        // Where the result came from, so the stored call says what exposed the chat (AssistantInterface.md 5.6).
        stored[ "exposes" ] = exposes;

        // The project it worked in, so a change there is that project's session for this chat (AssistantMasterSession.md
        // 4.3); null in the Workspace.
        stored[ "project" ] = conversation_project_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_project_ );

        // What a write made, read straight after it, so the drawer can say later whether the file changed and who
        // made it in which step (AssistantInterface.md 4.9).
        if ( const std::optional<std::string> path = writtenPath( stored ) )
        {
            const std::filesystem::path named( std::u8string( path->begin(), path->end() ) );
            const std::filesystem::path file = conversation_folder_
                ? std::filesystem::path( std::u8string( conversation_folder_->begin(), conversation_folder_->end() ) ) / named
                : named;

            stored[ "written" ] = fileRecord( file );
            stored[ "model" ] = model_.name();
            stored[ "step" ] = plan_.currentStep();
        }

        // The call is over and the gate holds none of its tools now, so a change it asked for can replace them.
        if ( std::exchange( tools_changed_in_call_, false ) )
        {
            offerTools();
        }
    }

    void SessionProcess::offerToolsWhenSafe()
    {
        // A call running is one of the gate's tools: replacing them under it would destroy the function being run.
        if ( work_ == Work::Turn )
        {
            tools_changed_in_call_ = true;

            return;
        }

        offerTools();
    }

    void SessionProcess::offerToolsAtTurnEnd()
    {
        const bool changed_in_call = std::exchange( tools_changed_in_call_, false );
        const bool changed_for_next_turn = std::exchange( tools_changed_for_next_turn_, false );

        if ( changed_in_call || changed_for_next_turn )
        {
            offerTools();
        }
    }

    void SessionProcess::unreadableCall( std::string_view span )
    {
        // A call the template's grammar could not read is said, never dropped, since the model meant to call something:
        // as a failed try of the tool it names, so it folds with the model's next try, and whole only to the log, since
        // template text is never the person's to read (Todd, 2026-12-12).
        send( "log", { { "level", "info" }, { "text", std::format( "A tool call could not be read: {}", span ) } } );

        const std::string named = toolNamedIn( prompt_tools_, span );
        const std::string call_id = named.empty() ? announceCall( "unreadable", "{}", "Something Mila tried" ) : announceCall( named, "{}" );
        announced_call_id_.clear();

        constexpr std::string_view kResult = "Mila wrote this step in a form that could not be read, so nothing ran.";

        send( "turn.tool_result", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "call_id", call_id },
            { "result", kResult }, { "is_error", true } } );

        nlohmann::json& stored = storedCall( call_id );
        stored[ "result" ] = kResult;
        stored[ "is_error" ] = true;
    }

    std::string SessionProcess::announceCall( std::string_view name, std::string_view arguments, std::string_view summary_given )
    {
        announced_call_id_ = std::format( "call-{}", ++call_number_ );
        const std::string summary = summary_given.empty() ? callSummary( prompt_tools_, name, arguments ) : std::string( summary_given );

        // A call before the turn's first round is one the app placed (placedCalls), never the model's: the page leaves it
        // out of Mila's work, since it is what Mila knows from the start (Todd, 2026-12-13).
        const bool placed = round_ == 0;

        send( "turn.tool_call", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "round", round_ },
            { "call_id", announced_call_id_ }, { "name", name }, { "summary", summary },
            { "arguments", arguments }, { "placed", placed } } );

        // Stored as announced, so a call the person stopped before it ran is kept with no result (6.3).
        turn_calls_.push_back( { { "call_id", announced_call_id_ }, { "name", name }, { "summary", summary },
            { "arguments", arguments }, { "time", timestamp() }, { "decision", nullptr }, { "result", nullptr },
            { "is_error", false }, { "placed", placed } } );

        return announced_call_id_;
    }

    nlohmann::json& SessionProcess::storedCall( const std::string& call_id )
    {
        for ( nlohmann::json& stored : turn_calls_ )
        {
            if ( stored[ "call_id" ] == call_id )
            {
                return stored;
            }
        }

        throw std::logic_error( std::format( "No call {} was announced in this turn.", call_id ) );
    }

    std::string_view SessionProcess::turnFinish() const
    {
        if ( turn_.rounds == 0 )
        {
            return "context";
        }

        if ( stop_asked_.load() && turn_.last_called )
        {
            return "cancelled";
        }

        return finishName( turn_.last_status );
    }

    void SessionProcess::recordTurn()
    {
        const double rate = turn_.decode_seconds > 0.0
            ? std::round( 10.0 * turn_.decoded_tokens / turn_.decode_seconds ) / 10.0 : 0.0;

        const nlohmann::json stats = { { "prefill_ms", std::round( turn_.prefill_ms ) }, { "tokens_per_second", rate },
            { "tokens", turn_.tokens }, { "rounds", turn_.rounds }, { "finish", turnFinish() } };

        conversation_messages_.push_back( {
            { "role", "assistant" },
            { "content", turn_.answer },
            { "thought", turn_.thought.empty() ? nlohmann::json( nullptr ) : nlohmann::json( turn_.thought ) },
            { "tool_calls", turn_calls_.empty() ? nlohmann::json( nullptr ) : turn_calls_ },
            { "attachments", nullptr },
            { "stats", stats },
            { "model", model_.name() } } );

        saveConversation();
    }
}
