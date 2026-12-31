/**
 * @file SessionProcess.Conversations.cpp
 * @brief The conversation the session holds: stored, opened, held, named and removed.
 *        Part of SessionProcess's bodies; the interface is Assistant.SessionProcess.ixx.
 */

module Assistant.SessionProcess;

import std;
import nlohmann.json;
import Assistant.SessionProcessDetail;
import Assistant.ChatNaming;
import Assistant.CommandShell;
import Assistant.CommandTool;
import Assistant.ContentMarks;
import Assistant.ConversationStore;
import Assistant.ConversationSummary;
import Assistant.Creations;
import Assistant.Journal;
import Assistant.IgnoreRules;
import Assistant.ProjectApp;
import Assistant.ProjectPlacement;
import Assistant.ProjectPlan;
import Assistant.ProjectStore;
import Assistant.ProjectsFolder;
import Assistant.WorkspaceFolder;
import Assistant.WorkspaceTools;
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
import Assistant.ProgramTool;
import Assistant.SettingsFile;
import Assistant.SetupSteps;
import Assistant.StoreFile;
import Assistant.TaskPlan;
import Assistant.Understanding;
import Assistant.AppLines;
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
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

    void SessionProcess::saveConversation( const Turn* sent )
    {
        nlohmann::json turns = nlohmann::json::array();

        try
        {
            for ( const Turn& turn : session().conversation() )
            {
                turns.push_back( turnToJson( turn ) );
            }

            if ( sent != nullptr )
            {
                turns.push_back( turnToJson( *sent ) );
            }
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "This conversation could not be saved: {}", failure.what() ), nullptr );

            return;
        }

        const nlohmann::json conversation = {
            { "v", 1 },
            { "id", conversation_id_ },
            { "title", conversation_title_ },
            { "named", conversation_named_ },
            { "named_by", conversation_named_by_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_named_by_ ) },
            { "title_marked", conversation_title_marked_ },
            { "ended", conversation_ended_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_ended_ ) },
            { "model", model_.name() },
            { "folder", conversationFolder() },
            { "folder_from_project", conversation_folder_ && conversation_folder_from_project_ },
            // The chat's context: the project it is kept in, or none for the Workspace.
            { "project", conversation_context_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_context_ ) },
            { "plan", conversation_plan_ },
            { "setup", setup_steps_ },
            { "created", conversation_created_ },
            { "updated", timestamp() },
            { "messages", conversation_messages_ },
            // Each message says where its parts came from: a string is all typed (Messages.md 8.3).
            { "sources_kept", true },
            { "links_opened", conversation_links_ },
            { "project_sessions", conversation_project_sessions_ },
            // The last entry of each project's journal the model was told of, the Workspace's under an empty name.
            { "actions_told", actions_told_ },
            // The results search_workspace gave the model an id for, by where each is.
            { "found", workspace_search_.found() },
            { "exposure", exposureToJson( session().exposure() ) },
            { "turns", std::move( turns ) } };

        try
        {
            store_.save( conversation );
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "This conversation could not be saved: {}", failure.what() ), nullptr );
        }
    }

    void SessionProcess::startNewConversation()
    {
        // Ends the tools allowed for the conversation with it.
        session().newConversation();
        forgetConversation();
    }

    void SessionProcess::forgetConversation()
    {
        conversation_id_.clear();
        conversation_title_.clear();
        conversation_named_ = true;
        conversation_named_by_.clear();
        conversation_title_marked_ = false;
        forgetWhatWasSaid();
        plan_ = {};
        conversation_plan_ = nullptr;
        conversation_created_.clear();
        conversation_ended_.clear();
        commands_allowed_for_chat_ = false;
        conversation_project_.clear();
        conversation_context_.clear();
        conversation_messages_ = nlohmann::json::array();
        conversation_links_ = nlohmann::json::array();
        conversation_project_sessions_ = nlohmann::json::object();
    }

    void SessionProcess::endChat()
    {
        // A chat that has a message is closed as it stands; one never begun leaves nothing (AssistantMasterSession.md 5).
        // Its project sessions end with it, each with Mila's summary, asked first while the chat is in the cache.
        if ( !conversation_id_.empty() && conversation_ended_.empty() && store_.holds( conversation_id_ ) )
        {
            summarizeProjectSessions();
            conversation_ended_ = timestamp();
            saveConversation();
        }

        conversation_project_.clear();
        startNewConversation();
    }

    void SessionProcess::rollOverChat()
    {
        const std::string title = conversation_title_;
        const bool named = conversation_named_;
        const std::string named_by = conversation_named_by_;

        const bool working = worksOnPlan();

        // Ended as endChat ends a chat, but the model's conversation is kept: it stays as compaction left it, the summary
        // first, and only the record is new.
        summarizeProjectSessions();
        conversation_ended_ = timestamp();
        saveConversation();

        conversation_ended_.clear();
        conversation_id_ = store_.newIdentifier();
        conversation_created_ = timestamp();
        conversation_title_ = title;
        conversation_named_ = named;
        conversation_named_by_ = named_by;
        conversation_messages_ = nlohmann::json::array();
        conversation_links_ = nlohmann::json::array();
        conversation_project_sessions_ = nlohmann::json::object();
        conversation_plan_ = nullptr;

        saveConversation();

        // The chat going on is the one that works on the plan now.
        if ( working )
        {
            try
            {
                keepPlan( plan_ );
            }
            catch ( const std::exception& failure )
            {
                Mila::Logging::Logger::warning( std::format( "The plan could not be passed to {}: {}", conversation_id_, failure.what() ) );
            }
        }

        Mila::Logging::Logger::info( std::format( "{}: the chat went on as {} after its context was compacted", turn_id_, conversation_id_ ) );
    }

    void SessionProcess::beginChatIn( const std::string& context )
    {
        conversation_ended_ = timestamp();
        saveConversation();

        conversation_ended_.clear();
        conversation_id_ = store_.newIdentifier();
        conversation_created_ = timestamp();
        conversation_context_ = context;
        conversation_named_by_.clear();
        conversation_messages_ = nlohmann::json::array();
        conversation_links_ = nlohmann::json::array();
        conversation_project_sessions_ = nlohmann::json::object();
        conversation_plan_ = nullptr;
        commands_allowed_for_chat_ = false;

        conversation_title_ = unnamedTitle( context );
        conversation_title_marked_ = false;
        conversation_named_ = false;

        Mila::Logging::Logger::info( std::format( "the chat went on as {} in {}", conversation_id_,
            context.empty() ? std::string( "the Workspace" ) : context ) );
    }

    void SessionProcess::summarizeProjectSessions()
    {
        if ( !model_.resident() || !conversationHasUserTurn() )
        {
            return;
        }

        // Each session as its calls prove it; only its summary is Mila's (AssistantProjects.md 7.2).
        const nlohmann::json sessions = summarizeConversation( { { "messages", conversation_messages_ } } )[ "sessions" ];
        const bool exposed = !session().exposure().empty();

        // Reasoning and the summary together: a starting value, not measured.
        static constexpr int kReplyTokens = 1024;

        for ( const nlohmann::json& each : sessions )
        {
            const std::string project_id = each.value( "project", std::string{} );
            const nlohmann::json kept = conversation_project_sessions_.value( project_id, nlohmann::json( nullptr ) );

            if ( project_id.empty() || ( kept.is_object() && kept.value( "summary", nlohmann::json( nullptr ) ).is_string() ) )
            {
                continue;
            }

            const std::optional<nlohmann::json> project = projectOf( project_id );
            const std::string name = project.has_value() ? project->value( "name", std::string{} ) : std::string( "the project" );
            const std::string question = std::format( "Summarize the work you did in the project \"{}\" in this conversation, for "
                "the project's list of sessions: what was done, what was decided with the user, and what is left open, in at most "
                "three short sentences in plain words. Do not call any tool. There is nothing to work out: write only the summary, at "
                "once.", name );

            const auto began = std::chrono::steady_clock::now();
            const std::expected<Mila::Dnn::Conversation::Reply, std::string> asked = askAside( question, kReplyTokens, std::stop_token{} );
            const double took = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - began ).count();
            const std::string summary = asked.has_value() ? trimmed( asked->content ) : std::string{};

            // A session left without Mila's words still shows what its records prove, so why is a warning, not an error.
            if ( !asked.has_value() || !asked->tool_calls.empty() || !asked->malformed_tool_calls.empty() || summary.empty() )
            {
                const std::string why = !asked.has_value() ? asked.error()
                    : !asked->tool_calls.empty() ? std::format( "the answer was a call of {}", asked->tool_calls.front().name )
                    : !asked->malformed_tool_calls.empty() ? std::string( "the answer was a call that could not be read" )
                    : std::string( "the answer was empty" );

                Mila::Logging::Logger::warning( std::format( "The summary of the session in {} could not be had in {:.0f} ms: {}",
                    project_id, took, why ) );

                continue;
            }

            Mila::Logging::Logger::info( std::format( "The session in {} summarized in {:.0f} ms", project_id, took ) );

            conversation_project_sessions_[ project_id ] = { { "summary", summary }, { "exposed", exposed }, { "model", model_.name() },
                { "written", timestamp() } };

            const nlohmann::json wrote = each.value( "wrote", nlohmann::json::array() );

            if ( ( wrote.is_array() && !wrote.empty() ) || each.value( "app", false ) == true )
            {
                renewProjectNote( project_id, name, exposed );
            }
        }
    }

    void SessionProcess::renewProjectNote( const std::string& project_id, const std::string& name, bool exposed )
    {
        static constexpr int kReplyTokens = 1024;

        nlohmann::json understanding = projects_.understanding( project_id );
        const nlohmann::json given = notesToRenewFrom( understanding, exposed, name );
        const std::string notes = given[ "text" ].get<std::string>();

        std::string question = std::format( "Your work in the project \"{}\" in this conversation changed it. Write the "
            "project's note again as it stands now, for the next chat there: what the project is and where it stands, "
            "what is still open, and the next step, which is never work already done. Answer with only a JSON object "
            "{{\"summary\": \"...\", \"questions\": [\"...\"], \"next\": \"...\"}}: the summary at most {} characters, at "
            "most {} questions, the next step one sentence. Do not call any tool.", name, kSummaryCharacters, kMostQuestions );

        if ( !notes.empty() )
        {
            question += "\n\nWhat was noted of it before; keep what still holds:\n\n" + notes;
        }

        const auto began = std::chrono::steady_clock::now();
        const std::expected<Mila::Dnn::Conversation::Reply, std::string> asked = askAside( question, kReplyTokens, std::stop_token{} );
        const double took = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - began ).count();

        // The object alone, should the model wrap it in a fence or a sentence.
        const std::string content = asked.has_value() ? asked->content : std::string{};
        const std::size_t open = content.find( '{' );
        const std::size_t close = content.rfind( '}' );
        const std::string object = open != std::string::npos && close != std::string::npos && close > open
            ? content.substr( open, close - open + 1 ) : std::string{};

        const nlohmann::json written = noteFromArguments( object, newStoreIdentifier( "note" ), conversation_id_, std::string{},
            given[ "derived_from" ], exposed, model_.name(), timestamp() );

        // The note the project has stays when no new one could be had, so why is a warning, not an error.
        if ( !asked.has_value() || !asked->tool_calls.empty() || !written.contains( "note" ) )
        {
            const std::string why = !asked.has_value() ? asked.error()
                : !asked->tool_calls.empty() ? std::format( "the answer was a call of {}", asked->tool_calls.front().name )
                : written.value( "result", std::string( "the answer was no note" ) );

            Mila::Logging::Logger::warning( std::format( "The note of {} could not be written again in {:.0f} ms: {}", project_id, took, why ) );

            return;
        }

        const std::string where = admitNote( understanding, written[ "note" ] );

        try
        {
            projects_.saveUnderstanding( project_id, understanding );
        }
        catch ( const std::exception& failure )
        {
            Mila::Logging::Logger::warning( std::format( "The note of {} could not be kept: {}", project_id, failure.what() ) );

            return;
        }

        Mila::Logging::Logger::info( std::format( "The note of {} written again in {:.0f} ms, {}", project_id, took, where ) );
        recordEvent( { { "kind", where == "marked" ? "understanding.marked" : "understanding.noted" }, { "who", "mila" },
            { "project", project_id }, { "conversation", conversation_id_ }, { "name", name } } );
        sendProjects();
    }

    void SessionProcess::useFocus( const std::string& project_id )
    {
        const std::optional<nlohmann::json> project = projectOf( project_id );
        const std::string focus = project.has_value() ? project_id : std::string{};

        const bool stays = focus == conversation_project_;
        conversation_project_ = focus;

        // Read again even where the chat stays, since the person may have put another version of the folder back.
        loadPlan();

        if ( stays )
        {
            return;
        }

        // The focused project's folder at the project's access; in the Workspace, no folder of a project's, a folder the
        // conversation was given itself staying (AssistantMasterSession.md 4.2).
        if ( project.has_value() && startingFolder( *project ).has_value() )
        {
            holdProjectRoot( *project );
        }
        else if ( conversation_folder_from_project_ )
        {
            conversation_folder_.reset();
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
            conversation_folder_from_project_ = false;
            grantChat();
        }

        offerToolsWhenSafe();
    }

    std::expected<Mila::Dnn::Conversation::Reply, std::string> SessionProcess::askAside( std::string_view question,
        int reply_tokens, std::stop_token stop )
    {
        return generateAside( model_.agent().prompt( question ), reply_tokens, stop );
    }

    std::expected<Mila::Dnn::Conversation::Reply, std::string> SessionProcess::generateAside(
        const Mila::Dnn::Conversation::Prompt& prompt, int reply_tokens, std::stop_token stop )
    {
        Mila::Agents::Agent& agent = model_.agent();
        auto& model = agent.model().model();
        const auto tokens = agent.model().tokenizer().encodeSegments( prompt.text, prompt.segments );

        if ( static_cast<dim_t>( tokens.size() ) + reply_tokens > agent.plan().contextLength() )
        {
            return std::unexpected( std::string( "the question does not fit the context" ) );
        }

        Mila::Dnn::GenerateParams params;
        params.sampling = agent.sampling();
        params.max_new_tokens = reply_tokens;

        const std::vector<Mila::Dnn::PreparedImage> images = agent.preparedImages( prompt );
        params.images = images;

        std::vector<std::int32_t> written;
        GenerateStatus status = GenerateStatus::ClientCancelled;

        memory_holder_.use( model.getDeviceId() );

        // The conversation is set aside and put back, so the person's next message is all the model reads: a model with
        // recurrent layers resumes only where it stopped, and one question in between has it read the whole chat again.
        Mila::Dnn::ModelState conversation;

        try
        {
            model.saveState( conversation );
        }
        catch ( const std::exception& failure )
        {
            // The answer is as good without it; only the next message waits longer.
            Mila::Logging::Logger::warning( std::format( "The conversation could not be set aside for a question: {}", failure.what() ) );
        }

        try
        {
            status = model.generate( tokens, [&written]( std::int32_t token ) { written.push_back( token ); }, params, stop ).status;
        }
        catch ( const DeviceOutOfMemoryError& )
        {
            status = GenerateStatus::ClientCancelled;
        }

        if ( conversation.holdsConversation() )
        {
            model.restoreState( conversation );
        }

        memory_holder_.idle();

        if ( status != GenerateStatus::Success )
        {
            return std::unexpected( std::format( "the reply ended with {} after {} tokens", static_cast<int>( status ), written.size() ) );
        }

        // Read by the template's own reader, so a thought is no part of the answer.
        Mila::Dnn::Conversation::ReplyReader reader = agent.model().protocol()->readReply( prompt );
        (void)reader.feed( agent.model().tokenizer().decode( std::span<const std::int32_t>( written ) ) );
        (void)reader.finish();

        return reader.reply();
    }

    std::expected<std::string, std::string> SessionProcess::askForChatName( std::stop_token stop )
    {
        // Room for a name of five words and a label before it.
        static constexpr int kReplyTokens = 64;

        const std::string question = chatNamingQuestion( conversation_messages_ );

        if ( question.empty() )
        {
            return std::string{};
        }

        // Thinking off, where the template has the choice: a title takes none.
        Mila::Dnn::Conversation::PromptOptions options;

        if ( templateVariable( "enable_thinking" ) != nullptr )
        {
            options.template_variables[ "enable_thinking" ] = "false";
        }

        const std::vector<Turn> turns{ { Role::System, std::string( kNamingSystemPrompt ) }, { Role::User, question } };
        const std::expected<Mila::Dnn::Conversation::Reply, std::string> asked =
            generateAside( model_.agent().model().protocol()->formatPrompt( turns, options ), kReplyTokens, stop );

        if ( !asked.has_value() )
        {
            return std::unexpected( asked.error() );
        }

        const std::string name = chatName( asked->content );

        if ( name.empty() || name.size() > kMostChatNameCharacters )
        {
            return std::unexpected( std::format( "the answer was no name: \"{}\"", asked->content.substr( 0, 120 ) ) );
        }

        // Nothing written yet says what the chat is about, as a greeting does not: asked again as the next reply ends.
        return name == kNoNameYet ? std::string{} : name;
    }

    void SessionProcess::nameUnnamedChat( std::stop_token stop )
    {
        if ( conversation_named_ || conversation_id_.empty() || !store_.holds( conversation_id_ ) )
        {
            return;
        }

        const auto began = std::chrono::steady_clock::now();
        const std::expected<std::string, std::string> name = askForChatName( stop );
        const double took = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - began ).count();

        // A chat left unnamed is a defect the person sees, so why is a warning, not a note.
        if ( !name.has_value() )
        {
            Mila::Logging::Logger::warning( std::format( "{}: the chat's name could not be had in {:.0f} ms: {}", turn_id_, took,
                name.error() ) );

            return;
        }

        if ( name->empty() )
        {
            Mila::Logging::Logger::info( std::format( "{}: nothing to name the chat for yet, asked in {:.0f} ms", turn_id_, took ) );

            return;
        }

        nameChat( *name );
        Mila::Logging::Logger::info( std::format( "{}: the chat named {} in {:.0f} ms", turn_id_, conversation_title_, took ) );

        // Shown and stored as a call of this reply's, which is how the window says who named the chat.
        const std::string arguments = nlohmann::json{ { "title", conversation_title_ } }.dump();

        announceCall( kNameChatName, arguments, std::format( "Naming this chat {}", conversation_title_ ) );
        callAnswered( ToolCall{ std::string( kNameChatName ), arguments }, std::format( "Named this chat {}.", conversation_title_ ), false, false );
    }

    void SessionProcess::forgetWhatWasSaid()
    {
        day_said_.clear();
        place_said_.clear();
        actions_told_.clear();
        actions_told_before_.clear();
        workspace_search_.forgetFound();
    }

    void SessionProcess::forgetWhatDidNotJoin()
    {
        day_said_.clear();
        place_said_.clear();

        // Put back rather than cleared: a place with no mark is taken for one the conversation has not been in, and what the
        // person did there would never be told.
        actions_told_ = actions_told_before_;
    }

    std::string SessionProcess::newActions( const std::string& project_id )
    {
        const std::vector<nlohmann::json> entries = project_id.empty() ? activity_.read() : projects_.history( project_id ).read();
        const auto told = actions_told_.find( project_id );
        std::string lines;

        if ( told != actions_told_.end() )
        {
            const nlohmann::json root = projectOf( project_id ).value_or( nlohmann::json::object() ).value( "root", nlohmann::json( nullptr ) );
            const bool writable = root.is_object() && root.value( "access", std::string{} ) == "read_write";

            lines = project_id.empty() ? rememberedLines( entries, told->second ) : projectLines( entries, told->second, writable );
        }

        actions_told_[ project_id ] = entries.empty() ? std::string{} : entries.back().value( "id", std::string{} );

        return lines;
    }

    std::string SessionProcess::appSays()
    {
        // A chat whose prompt says nothing of the day and the place, as the interview's, is told neither.
        if ( session().gate().find( WorkspaceTools::kWhereAndWhenName ) == nullptr )
        {
            return {};
        }

        const std::time_t now = std::chrono::system_clock::to_time_t( std::chrono::system_clock::now() );

        // As whereAndWhen reads the clock, and for its reason.
#pragma warning( suppress : 4996 )
        const std::tm local = *std::localtime( &now );

        char day[ 64 ]{};
        char zone[ 64 ]{};
        std::strftime( day, sizeof( day ), "%Y-%m-%d, %A", &local );
        std::strftime( zone, sizeof( zone ), "%Z (UTC%z)", &local );

        // Figures first: written as "Today is Wednesday, December 30, 2026", Qwen 4 35B-A3B often read it as a Tuesday, and
        // written this way never (AssistantWhatTheModelIsTold.md 12.2).
        const std::string day_now = std::format( "Date: {}. Time zone: {}.", day, zone );
        std::string place = "The user is in the Workspace, with no project in focus.";

        if ( const std::optional<nlohmann::json> project = projectOf( conversation_project_ ) )
        {
            const std::string purpose = quotable( project->value( "purpose", std::string{} ), kQuotedPurposeCharacters );
            const std::string instructions = trimmed( project->value( "instructions", std::string{} ) );

            place = std::format( "The user is in their project \"{}\".", quotable( project->value( "name", std::string{} ), kQuotedNameCharacters ) );

            if ( !purpose.empty() )
            {
                place += std::format( " Its purpose: \"{}\"", purpose );
            }

            if ( !instructions.empty() )
            {
                place += std::format( "\n{}:\n{}", project->value( "instructions_from", std::string{} ) == "mila"
                    ? "The instructions for work in it, which you suggested and the user agreed to" : "The user's instructions for work in it",
                    instructions );
            }
        }

        // A summary replaces the turns that said them, so both are kept beside it word for word (Compaction.md 4).
        if ( std::optional<Mila::Agents::CompactionPolicy> policy = session().compaction() )
        {
            policy->kept = { std::format( "{} {}", day_now, place ) };
            session().withCompaction( std::move( *policy ) );
        }

        std::string said;

        if ( day_now != day_said_ )
        {
            said = day_now;
            day_said_ = day_now;
        }

        if ( place != place_said_ )
        {
            said += ( said.empty() ? "" : " " ) + place;
            place_said_ = place;
        }

        // What the person did in the window since the model was last told, in the project in focus, and to what Mila remembers
        // of them wherever they are (AssistantWhatTheModelIsTold.md 7).
        actions_told_before_ = actions_told_;

        for ( const std::string& where : conversation_project_.empty() ? std::vector<std::string>{ std::string{} }
            : std::vector<std::string>{ conversation_project_, std::string{} } )
        {
            if ( const std::string lines = newActions( where ); !lines.empty() )
            {
                said += ( said.empty() ? "" : "\n" ) + lines;
            }
        }

        return said;
    }

    std::vector<std::pair<std::string, std::string>> SessionProcess::endingsToTell() const
    {
        std::vector<std::pair<std::string, std::string>> endings;
        const bool readable = session().gate().find( ProgramTool::kResultName ) != nullptr;

        for ( const auto& [ path, ending ] : program_results_.untold( conversation_id_ ) )
        {
            std::string line = ending.line;

            // The model reads the rest itself: what a program printed is outside content, which the app never says.
            if ( readable && ending.says_more )
            {
                line += std::format( " It left something you have not read: call program_result with the path \"{}\" before you reply.",
                    quotable( path, kQuotedNameCharacters ) );
            }

            endings.emplace_back( path, std::move( line ) );
        }

        return endings;
    }

    std::string SessionProcess::whereAndWhen() const
    {
        static constexpr std::array<std::string_view, 7> kDays{ "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday" };
        static constexpr std::array<std::string_view, 12> kMonths{ "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December" };

        const std::time_t now = std::chrono::system_clock::to_time_t( std::chrono::system_clock::now() );

        // The C library reads the machine's zone itself, where std::chrono::current_zone() throws on a zone the standard
        // library cannot name, as Windows' British Columbia Standard Time (Llama.ChatProtocol's today()). Called on the
        // turn's thread alone.
#pragma warning( suppress : 4996 )
        const std::tm local = *std::localtime( &now );

        char zone[ 64 ]{};
        char offset[ 16 ]{};
        std::strftime( zone, sizeof( zone ), "%Z", &local );
        std::strftime( offset, sizeof( offset ), "%z", &local );

        const std::string_view written( offset );
        const std::string utc = written.size() == 5
            ? std::format( "UTC{}{}:{}", written.substr( 0, 1 ), written.substr( 1, 2 ), written.substr( 3, 2 ) ) : std::string( "UTC" );
        const int hour = local.tm_hour % 12 == 0 ? 12 : local.tm_hour % 12;

        std::string text = std::format( "It is {}, {} {}, {}, {}:{:02} {} on the user's computer, in the time zone {} ({}).",
            kDays[ static_cast<std::size_t>( local.tm_wday ) ], kMonths[ static_cast<std::size_t>( local.tm_mon ) ], local.tm_mday,
            local.tm_year + 1900, hour, local.tm_min, local.tm_hour < 12 ? "AM" : "PM", zone[ 0 ] != '\0' ? zone : "unknown", utc );

        // Where the user is as they write: the Workspace, or one project, with only the person's own words about it -- its
        // name and purpose, which they wrote or accepted. Its instructions the app says itself (appSays), and Mila's notes
        // reach the conversation as a result, never here (5.6).
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        if ( !project.has_value() )
        {
            return text + " The user is in the Workspace, with no project in focus.";
        }

        const std::string purpose = trimmed( project->value( "purpose", std::string{} ) );

        text += std::format( " The user is in their project \"{}\"", project->value( "name", std::string{} ) );
        text += purpose.empty() ? std::string( "." ) : std::format( ": {}", purpose );

        if ( !purpose.empty() && std::string_view( ".!?" ).find( purpose.back() ) == std::string_view::npos )
        {
            text += '.';
        }

        return text;
    }

    void SessionProcess::recordLinkOpened( const std::string& url )
    {
        if ( url.empty() || conversation_id_.empty() )
        {
            return;
        }

        conversation_links_.push_back( { { "url", url }, { "time", timestamp() } } );
        saveConversation();
        sendConversations();
    }

    void SessionProcess::removeReach( const nlohmann::json& request )
    {
        const std::string kind = request.value( "kind", std::string{} );

        if ( kind == "allowed" )
        {
            const std::string name = request.value( "name", std::string{} );

            session().gate().withdrawAllowance( name );

            if ( name == CommandTool::kName )
            {
                commands_allowed_for_chat_ = false;
            }

            sendState();

            return;
        }

        if ( kind != "folder" )
        {
            return;
        }

        const std::string id = request.value( "id", std::string{} );

        if ( id.empty() || id == conversation_id_ )
        {
            conversation_folder_.reset();
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
            refreshTools();

            if ( !conversation_id_.empty() )
            {
                saveConversation();
            }
        }
        else if ( std::optional<nlohmann::json> stored = store_.load( id ) )
        {
            ( *stored )[ "folder" ] = nullptr;
            store_.save( *stored );
        }

        sendState();
        sendConversations();
    }

    void SessionProcess::openConversation( const std::string& id )
    {
        const std::optional<nlohmann::json> conversation = store_.load( id );

        if ( !conversation.has_value() )
        {
            sendError( "That conversation is no longer stored.", nullptr );

            return;
        }

        // A conversation stored with an activity opens as a chat like any other, its folder in its grant
        // (AssistantInterface.md 5.5); the activity is not read.
        const nlohmann::json stored_folder = conversation->value( "folder", nlohmann::json( nullptr ) );
        std::string folder = stored_folder.is_string() ? stored_folder.get<std::string>() : std::string{};

        // A chat in a project opens holding the project's root as it stands now, at the project's access
        // (AssistantProjects.md 2.1). In a project stored before it had a root, a folder the project let go is gone
        // from the chat. Any other folder opens read-only, as a chat reopened does.
        const nlohmann::json stored_project = conversation->value( "project", nlohmann::json( nullptr ) );
        const std::optional<nlohmann::json> project = projectOf( stored_project.is_string() ? stored_project.get<std::string>() : std::string{} );
        const bool stored_from_project = conversation->value( "folder_from_project", false );

        Mila::Agents::FolderAccess access = Mila::Agents::FolderAccess::Read;
        bool from_project = false;

        if ( project.has_value() )
        {
            if ( const auto root = startingFolder( *project ) )
            {
                folder = root->first;
                access = root->second;
                from_project = true;
            }
            else if ( stored_from_project )
            {
                folder.clear();
            }
        }
        else if ( stored_from_project )
        {
            // Its project has gone; a chat it held a folder for keeps the folder as its own, read-only.
            from_project = false;
        }

        useChat( folder, access, from_project );

        // The interview's chat goes on with the interview's prompt until it has ended.
        if ( id == settings_.interview_conversation && settings_.onboarding == "started" )
        {
            usePrompt( prompts_ / std::string( kInterviewPrompt ) );
        }

        conversation_plan_ = conversation->value( "plan", nlohmann::json( nullptr ) );
        setup_steps_ = conversation->value( "setup", nlohmann::json( nullptr ) );

        std::vector<Turn> turns;

        for ( const nlohmann::json& turn : conversation->value( "turns", nlohmann::json::array() ) )
        {
            turns.push_back( turnFromJson( turn, id ) );
        }

        // No tool is allowed for it yet: what the person allowed when it was written is asked about again. A
        // conversation stored before its exposure was counts every tool result in it as read from outside.
        if ( conversation->contains( "exposure" ) )
        {
            session().openConversation( std::move( turns ), exposureFromJson( ( *conversation )[ "exposure" ] ) );
        }
        else
        {
            session().openConversation( std::move( turns ) );
        }

        forgetWhatWasSaid();

        // Its turns are read again as they were, so what the person did since is still to be told.
        const nlohmann::json told = conversation->value( "actions_told", nlohmann::json::object() );

        for ( auto entry = told.begin(); told.is_object() && entry != told.end(); ++entry )
        {
            if ( entry.value().is_string() )
            {
                actions_told_[ entry.key() ] = entry.value().get<std::string>();
            }
        }

        workspace_search_.restoreFound( conversation->value( "found", nlohmann::json( nullptr ) ) );

        conversation_id_ = id;
        conversation_title_marked_ = nameIsMarked( *conversation );
        conversation_title_ = conversation->value( "title", std::string{} );
        conversation_named_ = conversation->value( "named", true );
        conversation_created_ = conversation->value( "created", std::string{} );

        const nlohmann::json named_by = conversation->value( "named_by", nlohmann::json( nullptr ) );
        conversation_named_by_ = named_by.is_string() ? named_by.get<std::string>() : std::string{};

        // Asked again in a chat opened again, as every allowance is.
        commands_allowed_for_chat_ = false;

        const nlohmann::json ended = conversation->value( "ended", nlohmann::json( nullptr ) );
        conversation_ended_ = ended.is_string() ? ended.get<std::string>() : std::string{};
        conversation_project_ = project.has_value() ? project->value( "id", std::string{} ) : std::string{};
        conversation_context_ = conversation_project_;
        loadPlan();
        conversation_messages_ = conversation->value( "messages", nlohmann::json::array() );

        // A chat stored before that cannot say what the person typed, so none of its messages counts as their words.
        if ( !conversation->value( "sources_kept", false ) )
        {
            for ( nlohmann::json& message : conversation_messages_ )
            {
                if ( message.is_object() && message.value( "role", std::string{} ) == "user" )
                {
                    message[ "unmarked" ] = true;
                }
            }
        }

        conversation_links_ = conversation->value( "links_opened", nlohmann::json::array() );

        const nlohmann::json project_sessions = conversation->value( "project_sessions", nlohmann::json( nullptr ) );
        conversation_project_sessions_ = project_sessions.is_object() ? project_sessions : nlohmann::json::object();
        offerTools();

        // A chat's call ids are its own, since an offer is answered by its call's id: numbering goes on past the highest
        // this chat holds, which an earlier run of the session may have given.
        for ( const nlohmann::json& message : conversation_messages_ )
        {
            const nlohmann::json calls = message.is_object() ? message.value( "tool_calls", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );

            for ( const nlohmann::json& call : calls.is_array() ? calls : nlohmann::json::array() )
            {
                const std::string id = call.is_object() ? call.value( "call_id", std::string{} ) : std::string{};
                int number = 0;

                if ( id.starts_with( "call-" ) && std::from_chars( id.data() + 5, id.data() + id.size(), number ).ec == std::errc{} )
                {
                    call_number_ = std::max( call_number_, number );
                }
            }
        }

        send( "conversation.loaded", { { "id", id }, { "title", conversation_title_ },
            { "model", conversation->value( "model", std::string{} ) },
            { "folder", conversationFolder() },
            { "project", conversation_project_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_project_ ) },
            { "plan", conversation_plan_ },
            { "messages", conversation_messages_ } } );

        sendState();
    }

    void SessionProcess::viewConversation( const std::string& id )
    {
        const std::optional<nlohmann::json> conversation = store_.load( id );

        if ( !conversation.has_value() )
        {
            sendError( "That conversation is no longer stored.", nullptr );

            return;
        }

        send( "conversation.loaded", viewedConversation( *conversation ) );
    }

    void SessionProcess::renameConversation( const std::string& id, std::string title )
    {
        const auto first = title.find_first_not_of( " \t\r\n" );
        const auto last = title.find_last_not_of( " \t\r\n" );

        if ( first == std::string::npos )
        {
            return;
        }

        title = title.substr( first, last - first + 1 );

        // No two chats share a name; the person's is refused rather than changed.
        if ( store_.titleTaken( title, id ) )
        {
            sendError( std::format( "Another chat is called {}. Give this one a name of its own.", title ), nullptr );

            return;
        }

        // The person's name for the open chat stands: Mila names only a chat that has none (AssistantInterface.md 4.7).
        if ( store_.rename( id, title, "person", false ) && id == conversation_id_ )
        {
            conversation_title_ = title;
            conversation_named_by_ = "person";
            conversation_title_marked_ = false;
            conversation_named_ = true;
        }

        sendConversations();
    }

    void SessionProcess::deleteConversation( const std::string& id )
    {
        if ( !store_.remove( id ) )
        {
            return;
        }

        removeCommandsHome( id );
        forgetEverywhere( id );
        clearNotesFrom( id );

        if ( id == conversation_id_ )
        {
            startNewConversation();
            sendState();
        }

        sendProjects();
        sendConversations();
        sendActivity( {} );
    }

    void SessionProcess::removeCommandsHome( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return;
        }

        std::error_code failed;
        std::filesystem::remove_all( commands_ / id, failed );
    }

    bool SessionProcess::conversationHasUserTurn() const
    {
        return std::ranges::any_of( session().conversation(), []( const Turn& turn ) { return turn.role == Role::User; } );
    }
}
