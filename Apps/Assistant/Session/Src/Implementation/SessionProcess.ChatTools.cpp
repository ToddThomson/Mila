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
import Assistant.ProjectApp;
import Assistant.ProjectPlacement;
import Assistant.ProjectStore;
import Assistant.ProjectsFolder;
import Assistant.WorkspaceFolder;
import Assistant.ExposureRecord;
import Assistant.MemoryHolder;
import Assistant.MilaFolder;
import Assistant.VersionOrigin;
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
        // is (AssistantInterface.md 7).
        Mila::Agents::ToolRules rules;
        rules.add( { std::string( TaskPlan::kMakeName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( TaskPlan::kUpdateName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( TaskPlan::kChangeName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( TaskPlan::kReadName ), Mila::Agents::ToolPermission::Allow, {} } );

        // The interview's tools keep what the person just said in the chat, so nothing is asked of them twice; they are
        // offered by the interview's prompt alone (AssistantOnboarding.md 4.4).
        rules.add( { std::string( kRememberNameName ), Mila::Agents::ToolPermission::Allow, {} } );
        rules.add( { std::string( kSkipQuestionName ), Mila::Agents::ToolPermission::Allow, {} } );

        // It changes nothing outside Mila, its card shows in the chat and its entry in Settings, where the person deletes
        // it (AssistantPersonRecord.md 3).
        rules.add( { std::string( kRememberAboutUserName ), Mila::Agents::ToolPermission::Allow, {} } );
        session().withRules( std::move( rules ) );

        plan_ = {};
        conversation_plan_ = nullptr;
        setup_steps_ = nullptr;
    }

    void SessionProcess::grantChat()
    {
        std::vector<Mila::Agents::GrantFolder> folders;
        std::string not_kept;

        if ( conversation_folder_ )
        {
            const std::filesystem::path folder = pathFromUtf8( *conversation_folder_ );
            const bool may_change = conversation_folder_from_project_ && conversation_folder_access_ == Mila::Agents::FolderAccess::ReadWrite;
            folders.push_back( { folder, conversation_folder_access_ } );

            try
            {
                folders.back().off_limits = MilaFolder::offLimits( folder, may_change );
            }
            catch ( const std::runtime_error& refused )
            {
                not_kept = refused.what();
            }
        }

        if ( const std::optional<std::filesystem::path> home = commandsHome() )
        {
            if ( not_kept.empty() )
            {
                std::filesystem::create_directories( *home );
                writeCommitIdentity( *home, settings_ );
                session().withGrant( Mila::Agents::ToolGrant( std::move( folders ), true, ProgramSetup::forHome( programs_, *home ), container_ ) );
                commands_withheld_in_.clear();

                return;
            }

            // A command could then reach the project's history, so none runs here; the file tools still work.
            if ( std::exchange( commands_withheld_in_, *conversation_folder_ ) != *conversation_folder_ )
            {
                send( "info", { { "text", std::format( "Mila cannot run commands in {}: {}.", *conversation_folder_, not_kept ) } } );
            }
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
        // becomes the project's, read and change from the start (2026-11-28: the project's folder is
        // read and write from the start); any other is this chat's alone, read first.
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

        // The first folder a project's chat is given is the project's.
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

        return findPlaces( words, projects, chatsListed(), conversation_id_ );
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

        return describePlace( place, projects, chatsListed(), conversation_id_, names_allowed );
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
            [this, name = tool.name, run = tool.run, writes]( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token stop )
            {
                // The project's app written as a file is written as write_app writes it: checked, kept only if it loads,
                // and shown.
                if ( writes && conversation_folder_ && conversation_folder_from_project_ )
                {
                    const std::optional<nlohmann::json> as_app = AppChanges::fromFileTool( name,
                        nlohmann::json::parse( arguments, nullptr, false ), pathFromUtf8( *conversation_folder_ ) );

                    if ( as_app.has_value() )
                    {
                        return changeApp( as_app->dump(), stop );
                    }
                }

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

        // Said as what the write did, not what to do about it (walk, 2026-12-07: Mila's .gitignore left out src/).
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
            const bool changes_files = needs.writes_files;
            const bool needs_folder = works_in_folder || described.name == kRequestFolderName;

            if ( needs_folder && !folders_enforced_ )
            {
                continue;
            }

            // A project's tools -- its files, plan, notes, records and app -- are offered in the Workspace as in a project,
            // and make_project in a project as in the Workspace: the conversation goes on through every project, and a
            // tool list that changed with the focus had the model read the whole chat again at each move
            // (AssistantMasterSession.md 4.1). What a call needs and the focus lacks, the call says (focusRefusal).

            offered.insert( described.name );

            Mila::Agents::Tool tool{
                described.name,
                described.description,
                described.parameters,
                [this, name = described.name, works_in_folder, changes_files, run = handler->second.run]( std::string_view arguments,
                    const Mila::Agents::ToolGrant& grant, std::stop_token stop ) -> Mila::Agents::ToolResult
                {
                    if ( std::optional<std::string> refused = focusRefusal( name, works_in_folder ) )
                    {
                        return Mila::Agents::ToolResult( std::move( *refused ), Mila::Agents::ResultOrigin::Application );
                    }

                    if ( changes_files && conversation_folder_ && conversation_folder_from_project_
                        && conversation_folder_access_ == Mila::Agents::FolderAccess::ReadWrite )
                    {
                        // A call allowed without a question has not been announced yet, and its version names it.
                        if ( announced_call_id_.empty() )
                        {
                            announceCall( name, arguments );
                        }

                        const VersionOrigin origin{ .by_mila = true, .chat = conversation_id_, .call = announced_call_id_,
                            .model = model_.name(), .step = worksOnPlan() ? plan_.steps.currentStepNumber() : std::string{} };

                        return change_recorder_.run( pathFromUtf8( *conversation_folder_ ), origin, stop,
                            [&] { return run( std::string( arguments ), grant, stop ); } );
                    }

                    return run( std::string( arguments ), grant, stop );
                } };

            tool.needs = handler->second.needs;
            tool.result_origin = handler->second.origin;
            offering.withTool( std::move( tool ) );
        }

        offering.withSystemPrompt( systemPrompt( offered ) );
        applyTemplateVariables();
    }


    std::optional<std::string> SessionProcess::focusRefusal( std::string_view name, bool works_in_folder ) const
    {
        const bool project_tool = works_in_folder || name == kRequestFolderName || name == TaskPlan::kMakeName
            || name == TaskPlan::kUpdateName || name == TaskPlan::kChangeName || name == TaskPlan::kReadName || name == kNoteUnderstandingName || name == kReadProjectNotesName
            || DataTools::isDataTool( name ) || name == AppChanges::kReadName || name == AppChanges::kChangeName;

        if ( !project_tool )
        {
            return std::nullopt;
        }

        // A folder the chat was given itself, before chats belonged to no project, still works in the Workspace.
        if ( works_in_folder && conversation_folder_ )
        {
            return std::nullopt;
        }

        if ( conversation_project_.empty() )
        {
            return std::format( "The user is in the Workspace, with no project in focus, so {} has no project to work in. It works "
                "in the project the user is in: say what you would do and in which project, or offer to make one.", name );
        }

        // A project's files and app are in its own folder, which its work asks for once (AssistantProjects.md 7.4).
        const bool needs_project_folder = works_in_folder || name == AppChanges::kReadName || name == AppChanges::kChangeName;

        if ( needs_project_folder && !( conversation_folder_ && conversation_folder_from_project_ ) )
        {
            return std::format( "This project does not work on files yet, so {} cannot run. Call request_folder first, with one "
                "line saying why.", name );
        }

        return std::nullopt;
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

        // Where the chat is offered no commands, it says where the person turns them on, or that this computer cannot run
        // them.
        if ( folders_enforced_ && !( settings_.run_commands && container_ ) )
        {
            kept.insert( settings_.run_commands ? "commands_unavailable" : "commands_off" );
        }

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
