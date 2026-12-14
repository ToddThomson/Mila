/**
 * @file SessionProcess.Conversations.cpp
 * @brief The conversation the session holds: stored, opened, held, named and removed.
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

    void SessionProcess::saveConversation( const Turn* sent )
    {
        nlohmann::json turns = nlohmann::json::array();

        for ( const Turn& turn : session().conversation() )
        {
            if ( turn.role != Role::System )
            {
                turns.push_back( turnToJson( turn ) );
            }
        }

        if ( sent != nullptr )
        {
            turns.push_back( turnToJson( *sent ) );
        }

        const nlohmann::json conversation = {
            { "v", 1 },
            { "id", conversation_id_ },
            { "title", conversation_title_ },
            { "named", conversation_named_ },
            { "named_by", conversation_named_by_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_named_by_ ) },
            { "ended", conversation_ended_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_ended_ ) },
            { "model", model_.name() },
            { "folder", conversationFolder() },
            { "folder_from_project", conversation_folder_ && conversation_folder_from_project_ },
            // A chat is a stretch of the person's one conversation and belongs to no project; the project it worked in is
            // its focus, which each message carries (AssistantMasterSession.md 4.2).
            { "project", nullptr },
            { "plan", plan_.toJson() },
            { "setup", setup_steps_ },
            { "created", conversation_created_ },
            { "updated", timestamp() },
            { "messages", conversation_messages_ },
            { "links_opened", conversation_links_ },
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
        introduced_projects_.clear();
        conversation_created_.clear();
        conversation_ended_.clear();
        commands_allowed_for_chat_ = false;
        conversation_project_.clear();
        conversation_messages_ = nlohmann::json::array();
        conversation_links_ = nlohmann::json::array();
    }

    void SessionProcess::endChat()
    {
        // A chat that has a message is closed as it stands; one never begun leaves nothing (AssistantMasterSession.md 5).
        if ( !conversation_id_.empty() && conversation_ended_.empty() && store_.holds( conversation_id_ ) )
        {
            conversation_ended_ = timestamp();
            saveConversation();
        }

        conversation_project_.clear();
        startNewConversation();
    }

    void SessionProcess::useFocus( const std::string& project_id )
    {
        const std::optional<nlohmann::json> project = projectOf( project_id );
        const std::string focus = project.has_value() ? project_id : std::string{};

        if ( focus == conversation_project_ )
        {
            return;
        }

        conversation_project_ = focus;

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

    std::expected<std::string, std::string> SessionProcess::askForChatName( std::stop_token stop )
    {
        // A model that thinks thought 512 tokens over the first wording and wrote no name (Gemma 4 26B-A4B in Household
        // spending, 2026-12-13), so the question says there is nothing to work out.
        static constexpr std::string_view kQuestion = "Name this chat for the list of chats: two to five words from the user's "
            "own words for what they want in it, such as Lisbon Trip Dates or Budget App in Python. There is nothing to work "
            "out: write only the name, at once.";

        // Reasoning and the name together; a model that thinks spends some of it first (Agents/QuestionAside.md 5: a
        // starting value, to be measured, not a rule).
        static constexpr int kReplyTokens = 1024;

        Mila::Agents::Agent& agent = model_.agent();
        const Mila::Dnn::Conversation::Prompt prompt = agent.prompt( kQuestion );
        const auto tokens = agent.model().tokenizer().encode( prompt.text );

        if ( static_cast<dim_t>( tokens.size() ) + kReplyTokens > agent.plan().contextLength() )
        {
            return std::unexpected( std::string( "the question does not fit the context" ) );
        }

        Mila::Dnn::GenerateParams params;
        params.sampling = agent.sampling();
        params.max_new_tokens = kReplyTokens;

        std::vector<std::int32_t> written;
        GenerateStatus status = GenerateStatus::ClientCancelled;

        memory_holder_.use( agent.model().model().getDeviceId() );

        try
        {
            status = agent.model().model().generate( tokens, [&written]( std::int32_t token ) { written.push_back( token ); },
                params, stop );
        }
        catch ( const DeviceOutOfMemoryError& )
        {
            status = GenerateStatus::ClientCancelled;
        }

        memory_holder_.idle();

        if ( status != GenerateStatus::Success )
        {
            return std::unexpected( std::format( "the reply ended with {} after {} tokens", static_cast<int>( status ), written.size() ) );
        }

        // Read by the template's own reader, so a thought is no part of the name and a call is no name at all.
        Mila::Dnn::Conversation::ReplyReader reader = agent.model().protocol()->readReply( prompt );
        (void)reader.feed( agent.model().tokenizer().decode( std::span<const std::int32_t>( written ) ) );
        (void)reader.finish();

        const Mila::Dnn::Conversation::Reply& reply = reader.reply();

        // A model offered name_chat may answer by calling it, which gives the name as well as writing it does
        // (Gemma 4 26B-A4B, 2026-12-13); any other call is no name.
        std::string name = reply.content;

        if ( !reply.tool_calls.empty() || !reply.malformed_tool_calls.empty() )
        {
            const auto named = std::ranges::find( reply.tool_calls, kNameChatName, &Mila::Dnn::Conversation::ToolCall::name );

            if ( named == reply.tool_calls.end() || !reply.malformed_tool_calls.empty() )
            {
                return std::unexpected( std::string( "the model called another tool instead" ) );
            }

            const nlohmann::json given = nlohmann::json::parse( named->arguments, nullptr, false );
            name = given.is_object() ? given.value( "title", std::string{} ) : std::string{};
        }

        std::erase_if( name, []( char character ) { return character == '*' || character == '#' || character == '`'; } );
        name = chatName( name );

        if ( name.empty() || name.size() > kMostChatNameCharacters )
        {
            return std::unexpected( std::format( "the answer was no name: \"{}\"", reply.content.substr( 0, 120 ) ) );
        }

        return name;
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
        if ( name.has_value() )
        {
            Mila::Logging::Logger::info( std::format( "{}: the chat named {} in {:.0f} ms", turn_id_, *name, took ) );
        }
        else
        {
            Mila::Logging::Logger::warning( std::format( "{}: the chat's name could not be had in {:.0f} ms: {}", turn_id_, took,
                name.error() ) );
        }

        if ( !name.has_value() )
        {
            return;
        }

        const std::string arguments = nlohmann::json{ { "title", *name } }.dump();

        // Shown and stored as this reply's name_chat call, as a name the model gave in its reply is.
        announceCall( kNameChatName, arguments );
        nameChat( arguments );
        callAnswered( ToolCall{ std::string( kNameChatName ), arguments }, std::format( "Named this chat {}.", *name ), false, false );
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
        // name and purpose, which they wrote or accepted, and their instructions. Mila's notes reach the conversation as a
        // result, never here (5.6).
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        if ( !project.has_value() )
        {
            return text + " The user is in the Workspace, with no project open.";
        }

        const std::string purpose = trimmed( project->value( "purpose", std::string{} ) );
        const std::string instructions = trimmed( project->value( "instructions", std::string{} ) );

        text += std::format( " The user is in their project \"{}\"", project->value( "name", std::string{} ) );
        text += purpose.empty() ? std::string( "." ) : std::format( ": {}", purpose );

        if ( !purpose.empty() && std::string_view( ".!?" ).find( purpose.back() ) == std::string_view::npos )
        {
            text += '.';
        }

        if ( !instructions.empty() )
        {
            text += std::format( " The user's instructions for it:\n{}", instructions );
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

        plan_.restore( conversation->value( "plan", nlohmann::json( nullptr ) ) );
        setup_steps_ = conversation->value( "setup", nlohmann::json( nullptr ) );

        std::vector<Turn> turns;

        for ( const nlohmann::json& turn : conversation->value( "turns", nlohmann::json::array() ) )
        {
            turns.push_back( turnFromJson( turn ) );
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

        conversation_id_ = id;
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
        conversation_messages_ = conversation->value( "messages", nlohmann::json::array() );
        conversation_links_ = conversation->value( "links_opened", nlohmann::json::array() );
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

        // The person's name for the open chat ends Mila's offer to name it (AssistantInterface.md 4.7).
        if ( store_.rename( id, title, "person" ) && id == conversation_id_ )
        {
            conversation_title_ = title;
            conversation_named_by_ = "person";

            // name_chat leaves the prompt between turns, never in the middle of one (nameChat).
            if ( !std::exchange( conversation_named_, true ) )
            {
                if ( work_ == Work::Turn )
                {
                    tools_changed_for_next_turn_ = true;
                }
                else
                {
                    offerTools();
                }
            }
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
