/**
 * @file SessionProcess.ChatTools.cpp
 * @brief The chat's grant, its prompt and the tools it is offered.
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

    void SessionProcess::useChat( const std::string& folder, Mila::Agents::FolderAccess access, bool from_project )
    {
        // Read as the chat opens and kept for it: an entry added later would change its system prompt, and every turn
        // after it would prefill the conversation again. What this chat learns is in its own turns.
        person_view_ = person_record_.promptView();
        conversation_folder_.reset();
        conversation_folder_access_ = access;
        conversation_folder_from_project_ = from_project && !folder.empty();

        if ( !folder.empty() && !folders_enforced_ )
        {
            send( "info", { { "text", std::format(
                "This chat was started in the folder {}, and Mila cannot work in folders on this computer yet.", folder ) } } );
        }
        else if ( !folder.empty() )
        {
            conversation_folder_ = folder;
        }

        try
        {
            grantChat();
        }
        catch ( const std::invalid_argument& )
        {
            send( "info", { { "text", std::format( "The folder {} is not there any more, so this chat has none.", folder ) } } );
            conversation_folder_.reset();
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
            conversation_folder_from_project_ = false;
            grantChat();
        }

        usePrompt( prompts_ / "general.json" );
        session().withLimits( Mila::Agents::AgentLimits{} );

        // A plan is never a card: it reaches nothing, and each file it changes and command it runs is asked about as any
        // is (AssistantInterface.md 7, Todd, 2026-12-07).
        Mila::Agents::ToolRules rules;
        rules.add( { std::string( TaskPlan::kMakeName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( TaskPlan::kUpdateName ), Mila::Agents::ToolPermission::Allow, {} } );

        // The interview's tools keep what the person just said in the chat, so nothing is asked of them twice; they are
        // offered by the interview's prompt alone (AssistantOnboarding.md 4.4).
        rules.add( { std::string( kRememberNameName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( kSkipQuestionName ), Mila::Agents::ToolPermission::Allow, {} } );

        // It changes nothing outside Mila, its card shows in the chat and its entry in Settings, where the person deletes
        // it (AssistantPersonRecord.md 3).
        rules.add( { std::string( kRememberAboutUserName ), Mila::Agents::ToolPermission::Allow, {} } );
        session().withRules( std::move( rules ) );

        plan_.clear();
        setup_steps_ = nullptr;
    }

    void SessionProcess::grantChat()
    {
        std::vector<Mila::Agents::GrantFolder> folders;

        if ( conversation_folder_ )
        {
            folders.push_back( { std::filesystem::path( std::u8string( conversation_folder_->begin(), conversation_folder_->end() ) ),
                conversation_folder_access_ } );
        }

        if ( const std::optional<std::filesystem::path> home = commandsHome() )
        {
            std::filesystem::create_directories( *home );
            writeCommitIdentity( *home, settings_ );
            session().withGrant( Mila::Agents::ToolGrant( std::move( folders ), true, ProgramSetup::forHome( programs_, *home ), container_ ) );

            return;
        }

        session().withGrant( Mila::Agents::ToolGrant( std::move( folders ), true ) );
    }

    std::optional<std::filesystem::path> SessionProcess::commandsHome() const
    {
        // A project's chats share its commands' home, so its caches are kept between them; a loose chat has its own.
        const std::string& owner = conversation_project_.empty() ? conversation_id_ : conversation_project_;

        if ( !container_ || !conversation_folder_ || conversation_folder_access_ != Mila::Agents::FolderAccess::ReadWrite || owner.empty() )
        {
            return std::nullopt;
        }

        return commands_ / owner;
    }

    std::string SessionProcess::grantChosenFolder()
    {
        if ( conversation_folder_ )
        {
            return std::format( "This chat already works in the folder {}; paths are relative to it.", *conversation_folder_ );
        }

        std::optional<std::string> chosen;

        {
            std::lock_guard<std::mutex> lock( approval_mutex_ );
            chosen = std::exchange( chosen_folder_, std::nullopt );
        }

        if ( !chosen )
        {
            throw std::runtime_error( "no folder was chosen" );
        }

        // One of the project's folders is held at the project's access. The first folder a project's chat is given
        // becomes the project's, read and change from the start (Todd, 2026-11-28: "I also wanted the project dir to
        // have RW access to start"); any other is this chat's alone, read first.
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );
        const std::optional<Mila::Agents::FolderAccess> held = project.has_value() ? projectAccess( *project, *chosen ) : std::nullopt;
        const bool joins = !held.has_value() && project.has_value() && !startingFolder( *project ).has_value();

        // The project's own folder, which its sessions now work in (askAboutCall), rather than one the person chose.
        const bool own = project.has_value() && madeOrHeldFolder( *project ) == *chosen;

        conversation_folder_ = *chosen;
        conversation_folder_access_ = joins ? Mila::Agents::FolderAccess::ReadWrite : held.value_or( Mila::Agents::FolderAccess::Read );
        conversation_folder_from_project_ = held.has_value();

        try
        {
            grantChat();
        }
        catch ( const std::invalid_argument& refused )
        {
            conversation_folder_.reset();
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
            conversation_folder_from_project_ = false;

            throw std::runtime_error( std::format( "the folder {} cannot be used: {}", *chosen, refused.what() ) );
        }

        // The first folder a project's chat is given is the project's (Todd, 2026-11-27).
        std::string joined;

        if ( joins && adoptFolder( conversation_project_, *chosen, conversation_id_, false, Mila::Agents::FolderAccess::ReadWrite ) )
        {
            conversation_folder_from_project_ = true;
            joined = std::format( " It is now the folder of the project {} too, so its new chats start there.",
                project->value( "name", std::string{} ) );
            sendProjects();
        }

        // The file tools are offered from the next round, now that there is a folder for them to work in (5.5).
        offerToolsWhenSafe();
        sendState();

        if ( own )
        {
            return std::format( "You can now work in the project's own folder, {}: read, write and change its files there. "
                "Paths are relative to it, as list_folder shows them.{}", *chosen, folderToolsSentence() );
        }

        if ( conversation_folder_access_ == Mila::Agents::FolderAccess::ReadWrite )
        {
            return std::format( "The user gave you the folder {} to read and change. Paths are relative to it, as "
                "list_folder shows them.{}{}", *chosen, joined, folderToolsSentence() );
        }

        // Said as what may be done, since "to read" alone was taken as a folder Mila may not write to (2026-11-26).
        return std::format( "The user gave you the folder {}. Paths are relative to it, as list_folder shows them. You "
            "can read its files now, and write and change them too: the user is asked the first time you change one.{}{}",
            *chosen, joined, folderToolsSentence() );
    }

    std::string SessionProcess::folderToolsSentence() const
    {
        if ( !folders_enforced_ )
        {
            return {};
        }

        std::vector<std::string_view> names;

        for ( const PromptTool& described : prompt_tools_ )
        {
            const auto handler = handlers_.find( described.name );

            if ( handler == handlers_.end() )
            {
                continue;
            }

            const Mila::Agents::ToolNeeds& needs = handler->second.needs;

            if ( needs.reads_files || needs.writes_files || needs.runs_programs )
            {
                names.push_back( described.name );
            }
        }

        if ( names.empty() )
        {
            return {};
        }

        std::string listed( names.front() );

        for ( std::size_t index = 1; index < names.size(); ++index )
        {
            listed += index + 1 == names.size() ? " and " : ", ";
            listed += names[ index ];
        }

        return std::format( " From your next step you have {} for working there, whatever was noted earlier in this turn: "
            "do the work with them yourself.", listed );
    }

    nlohmann::json SessionProcess::placesFor( const std::string& arguments ) const
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string words = parsed.is_object() ? parsed.value( "place", std::string{} ) : std::string{};
        const std::vector<nlohmann::json> projects = projects_.list();

        return findPlaces( words, projects, store_.list(), conversation_id_ );
    }

    std::string SessionProcess::openPlace( const std::string& arguments )
    {
        std::optional<nlohmann::json> chosen;

        {
            std::lock_guard<std::mutex> lock( approval_mutex_ );
            chosen = std::exchange( chosen_place_, std::nullopt );
        }

        const bool names_allowed = session().exposure().empty();
        nlohmann::json place;

        if ( chosen )
        {
            place = std::move( *chosen );
        }
        else
        {
            const nlohmann::json places = placesFor( arguments );

            if ( places.empty() )
            {
                return "Nothing in the workspace is called that, and nothing was opened. The places are workspace, "
                    "projects, chats, activity and reach, or a project or chat by its name.";
            }

            if ( places.size() > 1 )
            {
                // In a chat that has read from outside the person was asked; one that has not asks them through the model.
                return names_allowed ? severalPlaces( places )
                    : std::format( "{} places fit, none was opened, and the user was not shown them.", places.size() );
            }

            place = places.front();
        }

        const std::string line = wentLine( place );
        const nlohmann::json where = { { "view", place[ "view" ] }, { "id", place[ "id" ] } };

        send( "turn.went", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "call_id", announced_call_id_ },
            { "place", where }, { "text", line } } );

        // Kept with the call, so the chat shows where Mila went when it is opened again.
        if ( !announced_call_id_.empty() )
        {
            storedCall( announced_call_id_ )[ "went" ] = { { "place", where }, { "text", line } };
        }

        const std::vector<nlohmann::json> projects = projects_.list();

        return describePlace( place, projects, store_.list(), conversation_id_, names_allowed );
    }

    Mila::Agents::ToolResult SessionProcess::findRecordsIn( const std::string& arguments ) const
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string words = parsed.is_object() ? parsed.value( "words", std::string{} ) : std::string{};
        const std::vector<nlohmann::json> conversations = store_.loadAll();
        const std::vector<nlohmann::json> projects = projects_.list();

        return findRecords( words, conversations, projects, conversation_id_ );
    }

    void SessionProcess::usePrompt( const std::filesystem::path& path )
    {
        prompt_ = PromptFile::load( path );
        prompt_tools_ = prompt_.tools;

        // A tool that runs commands names the platform's shell.
        for ( PromptTool& named : prompt_tools_ )
        {
            for ( std::string* text : { &named.description, &named.parameters } )
            {
                static constexpr std::string_view kShell = "{shell}";

                for ( std::size_t at = text->find( kShell ); at != std::string::npos; at = text->find( kShell ) )
                {
                    text->replace( at, kShell.size(), CommandShell::kName );
                }
            }
        }

        for ( PromptTool& named : prompt_tools_ )
        {
            if ( !named.description.empty() )
            {
                continue;
            }

            const auto tool = std::ranges::find( milo_tools_, named.name, &Mila::Agents::Tool::name );

            if ( tool == milo_tools_.end() )
            {
                const std::u8string file = path.u8string();

                throw std::runtime_error( std::format( "the prompt {} names a tool Mila does not have: {}",
                    std::string( file.begin(), file.end() ), named.name ) );
            }

            named.description = tool->description;
            named.parameters = tool->parameters;
            named.summary = tool->summary;
        }

        offerTools();
    }

    void SessionProcess::refreshTools()
    {
        grantChat();
        offerTools();
    }

    void SessionProcess::registerTool( std::string name, Mila::Agents::ToolNeeds needs, Handler handler,
        Mila::Agents::ResultOrigin origin )
    {
        handlers_.insert_or_assign( std::move( name ), RegisteredTool{ needs, std::move( handler ), origin } );
    }

    void SessionProcess::useMiloTool( Mila::Agents::Tool tool )
    {
        const bool writes = tool.name == "write_file" || tool.name == "edit_file";

        registerTool( tool.name, tool.needs,
            [this, run = tool.run, writes]( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token stop )
            {
                Mila::Agents::ToolResult result = run( arguments, grant, stop );

                if ( writes )
                {
                    result.text += ignoredNote( arguments );
                }

                return result;
            }, tool.result_origin );

        milo_tools_.push_back( std::move( tool ) );
    }

    std::string SessionProcess::ignoredNote( const std::string& arguments ) const
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string path = parsed.is_object() ? parsed.value( "path", std::string{} ) : std::string{};
        const std::size_t slash = path.find_last_of( "/\\" );
        std::string name = slash == std::string::npos ? path : path.substr( slash + 1 );

        std::ranges::transform( name, name.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

        // Only a write to an ignore file changes what is ignored.
        if ( name != ".gitignore" || !conversation_folder_ )
        {
            return {};
        }

        std::vector<std::string> written;

        const auto collect = [&written]( const nlohmann::json& calls )
            {
                for ( const nlohmann::json& call : calls.is_array() ? calls : nlohmann::json::array() )
                {
                    const std::string tool = call.is_object() ? call.value( "name", std::string{} ) : std::string{};

                    if ( ( tool != "write_file" && tool != "edit_file" ) || call.value( "is_error", false ) )
                    {
                        continue;
                    }

                    const nlohmann::json given = nlohmann::json::parse( call.value( "arguments", std::string{} ), nullptr, false );

                    if ( given.is_object() && given.value( "path", nlohmann::json( nullptr ) ).is_string() )
                    {
                        written.push_back( given[ "path" ].get<std::string>() );
                    }
                }
            };

        for ( const nlohmann::json& message : conversation_messages_ )
        {
            collect( message.is_object() ? message.value( "tool_calls", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr ) );
        }

        collect( turn_calls_ );

        const std::string& root = *conversation_folder_;
        const std::vector<std::string> ignored = ignoredOf( std::filesystem::path( std::u8string( root.begin(), root.end() ) ), written );

        if ( ignored.empty() )
        {
            return {};
        }

        std::string listed;

        for ( const std::string& each : ignored )
        {
            listed += listed.empty() ? each : ", " + each;
        }

        // Said as what the write did, not what to do about it (Todd's walk, 2026-12-07: Mila's .gitignore left out src/).
        return ignored.size() == 1
            ? std::format( " With this .gitignore, a file you wrote is now ignored, so git and the project's history will not "
                "keep it: {}.", listed )
            : std::format( " With this .gitignore, files you wrote are now ignored, so git and the project's history will not "
                "keep them: {}.", listed );
    }

    void SessionProcess::offerTools()
    {
        Mila::Agents::Session& offering = session();
        offering.withoutTools();

        std::set<std::string, std::less<>> offered;

        for ( const PromptTool& described : prompt_tools_ )
        {
            const auto handler = handlers_.find( described.name );

            if ( handler == handlers_.end() )
            {
                continue;
            }

            const Mila::Agents::ToolNeeds& needs = handler->second.needs;
            const bool works_in_folder = needs.reads_files || needs.writes_files || needs.runs_programs;
            const bool needs_folder = works_in_folder || described.name == kRequestFolderName;

            if ( needs_folder && !folders_enforced_ )
            {
                continue;
            }

            // A tool that works in a folder can do nothing in a chat that holds none, so it is offered once the chat has
            // one; until then the chat has request_folder (AssistantInterface.md 5.5).
            if ( works_in_folder && !conversation_folder_ )
            {
                continue;
            }

            // Work that needs a folder is a project's, so a chat in none has no folder at all, and only a session in a
            // project without one yet asks for its folder, which becomes the project's (AssistantProjects.md 7.4, Todd,
            // 2026-12-06: "A project can be just a set of sessions").
            if ( described.name == kRequestFolderName && ( conversation_project_.empty() || conversation_folder_ ) )
            {
                continue;
            }

            // A plan is a session's steps in a project; a chat in none has no plan (Todd, 2026-12-06: "multiple chat
            // sessions in a project is needed (not a plan)").
            if ( ( described.name == TaskPlan::kMakeName || described.name == TaskPlan::kUpdateName ) && conversation_project_.empty() )
            {
                continue;
            }

            // A project's note is a project's, so a chat in none is offered neither (phase 7's decisions).
            if ( ( described.name == kNoteUnderstandingName || described.name == kReadProjectNotesName ) && conversation_project_.empty() )
            {
                continue;
            }

            // The data tools read a project's records, so a chat in none has none to read (AssistantProjectApps.md 5).
            if ( DataTools::isDataTool( described.name ) && conversation_project_.empty() )
            {
                continue;
            }

            // A project's app is in the project's own folder, so only a chat working there reads or changes it (4.2).
            if ( ( described.name == AppChanges::kReadName || described.name == AppChanges::kChangeName )
                && ( conversation_project_.empty() || !conversation_folder_from_project_ ) )
            {
                continue;
            }

            // A chat already in a project is not offered a project to be made or moved into: with them came their passages,
            // and Todd's walk of 2026-12-06 read "I've created the project ... Shall I make it?" in one reply, the model
            // following the offer's script after making the project.
            if ( described.name == kMakeProjectName && !conversation_project_.empty() )
            {
                continue;
            }

            // Offered while the chat has no name, which a chat not yet begun has not either (4.7).
            if ( described.name == kNameChatName && ( conversation_named_ || conversation_id_.empty() ) )
            {
                continue;
            }

            offered.insert( described.name );

            Mila::Agents::Tool tool{
                described.name,
                described.description,
                described.parameters,
                [run = handler->second.run]( std::string_view arguments, const Mila::Agents::ToolGrant& grant, std::stop_token stop )
                {
                    return run( std::string( arguments ), grant, stop );
                } };

            tool.needs = handler->second.needs;
            tool.result_origin = handler->second.origin;
            offering.withTool( std::move( tool ) );
        }

        offering.withSystemPrompt( systemPrompt( offered ) );
        applyTemplateVariables();
    }


    std::string SessionProcess::systemPrompt( const std::set<std::string, std::less<>>& offered ) const
    {
        // The interview says what a chat on this computer can do, so its passages are kept by the tools a chat here is
        // offered, not by its own (AssistantOnboarding.md 4.4, round 11).
        std::set<std::string, std::less<>> kept = offered;

        if ( std::ranges::contains( prompt_tools_, kRememberNameName, &PromptTool::name ) )
        {
            kept.insert( "read_web_page" );

            // A project's folder, where its sessions work with files, on a computer that can hold Mila to one.
            if ( folders_enforced_ )
            {
                kept.insert( "project_files" );
            }

            if ( web_search_ )
            {
                kept.insert( "web_search" );
            }

            if ( settings_.run_commands && folders_enforced_ && container_ )
            {
                kept.insert( "run_command" );
            }
        }

        // What the model is told of run_command is its platform's shell's (ContainedPrograms.md 11.5).
        if ( kept.contains( "run_command" ) )
        {
            kept.insert( std::string( CommandShell::kPromptPart ) );
        }

        // Commands come with a folder, so a chat without one yet is told whether they will, and a plan made before the
        // folder is given counts on them, says where the person turns them on, or that this computer cannot run them.
        if ( folders_enforced_ )
        {
            kept.insert( !settings_.run_commands ? "commands_off" : container_ ? "commands_on" : "commands_unavailable" );
        }

        // A chat in no project asks before it plans; a project's session plans (Todd's walk, 2026-12-01: "Do chats have
        // a plan? I guess they can but it should be asked").
        kept.insert( conversation_project_.empty() ? "in_chat" : "in_project" );

        std::string prompt = prompt_.systemPromptFor( kept );

        if ( offered.contains( CommandTool::kName ) )
        {
            prompt += command_tools_;
        }

        // The person's own words from the interview (AssistantOnboarding.md 4.4).
        if ( !settings_.person_name.empty() )
        {
            prompt += std::format( "\n\nThe user asked to be called {}.", settings_.person_name );
        }

        // What Mila knows of them, learned in chats, each entry marked said or concluded (AssistantPersonRecord.md 4).
        if ( !person_view_.empty() )
        {
            prompt += "\n\n" + person_view_;
        }

        // The project in focus is told after each message (whereAndWhen), never here: the conversation moves between
        // projects, and the prompt before it must not change when it does (AssistantMasterSession.md 4.1).
        return prompt;
    }
}
