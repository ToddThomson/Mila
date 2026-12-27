/**
 * @file SessionProcess.Projects.cpp
 * @brief Projects: made, changed, placed and deleted, and their journals.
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
import Assistant.ProjectPlan;
import Assistant.ProjectStore;
import Assistant.ProjectsFolder;
import Assistant.WorkspaceFolder;
import Assistant.ExposureRecord;
import Assistant.MemoryHolder;
import Assistant.MilaFolder;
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

    // ---- Projects ---------------------------------------------------------------------------

    void SessionProcess::newConversation( const nlohmann::json& request )
    {
        // *New chat* ends the one under way, which is kept as it stands; the new one begins with no folder and in no
        // project, its focus coming with its first message (AssistantMasterSession.md 4.2, 5).
        ( void )request;

        endChat();
        useChat( {} );
        offerTools();
        sendState();
        sendConversations();
    }

    void SessionProcess::newProject( const nlohmann::json& request )
    {
        const std::string name = trimmed( request.value( "name", std::string{} ) );

        if ( name.empty() )
        {
            sendError( "A project needs a name.", nullptr );

            return;
        }

        // The folder the person chose in the sheet, or none, for the one Mila proposes (AssistantProjects.md 2.1).
        const nlohmann::json chosen = request.value( "root", nlohmann::json( nullptr ) );
        std::string id;

        try
        {
            id = makeProject( name, trimmed( request.value( "purpose", std::string{} ) ), nullptr,
                chosen.is_string() ? chosen.get<std::string>() : std::string{} );
        }
        catch ( const std::exception& failed )
        {
            sendError( std::format( "The project was not made: {}.", failed.what() ), nullptr );

            return;
        }

        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
        send( "project.made", { { "id", id } } );
    }

    std::filesystem::path SessionProcess::newProjectsFolder() const
    {
        return projects_folder_ ? *projects_folder_ : proposedProjectsFolder();
    }

    std::string SessionProcess::makeProject( const std::string& name, const std::string& purpose, const nlohmann::json& suggested,
        const std::string& root, Mila::Agents::FolderAccess access, bool with_folder )
    {
        nlohmann::json held;
        std::string named = name;

        if ( root.empty() )
        {
            // Every project has its folder, named for it in the Workspace, since its memory is to live there; a project
            // of sessions alone keeps it from its sessions' file and command tools until one asks for a folder
            // (AssistantProjects.md 10.1, 2026-12-06: projects are made in Documents/Mila).
            const std::filesystem::path folder = makeProjectFolder( newProjectsFolder(), name );

            named = projectNameFor( name, folder );
            held = { { "path", utf8Of( folder ) }, { "access", "read_write" }, { "made", true } };

            if ( !with_folder )
            {
                held[ "files" ] = false;
            }
        }
        else
        {
            std::error_code missing;

            if ( !std::filesystem::is_directory( pathFromUtf8( root ), missing ) )
            {
                throw std::runtime_error( std::format( "{} is not a folder on this computer", root ) );
            }

            held = { { "path", root }, { "access", access == Mila::Agents::FolderAccess::ReadWrite ? "read_write" : "read" } };
        }

        const std::string now = timestamp();
        const std::string id = projects_.newIdentifier();

        nlohmann::json project = {
            { "v", 1 },
            { "id", id },
            { "name", named },
            { "purpose", purpose },
            { "instructions", "" },
            { "root", held },
            { "created", now },
            { "updated", now } };

        // Not its folder's path: the folder is named for the project, and a deleted project's name is forgotten. The
        // record as made is the journal's start, from which the record is rebuilt (AssistantWorkspaceNodes.md 4).
        nlohmann::json event = { { "kind", "project.made" }, { "project", id }, { "name", named } };

        // Kept so the project can be undone while nothing has changed it (AssistantInterface.md 6).
        if ( suggested.is_object() )
        {
            project[ "suggested" ] = suggested;
            event[ "suggested" ] = true;
            event[ "conversation" ] = suggested.value( "conversation_id", std::string{} );
        }

        event[ "record" ] = project;
        projects_.save( project );
        recordEvent( std::move( event ) );

        return id;
    }

    void SessionProcess::holdProjectRoot( const nlohmann::json& project )
    {
        const auto root = startingFolder( project );

        if ( !root.has_value() )
        {
            return;
        }

        conversation_folder_ = root->first;
        conversation_folder_access_ = root->second;
        conversation_folder_from_project_ = true;

        try
        {
            grantChat();
        }
        catch ( const std::invalid_argument& )
        {
            send( "info", { { "text", std::format( "The project's folder {} is not there any more, so this chat has none.", root->first ) } } );
            conversation_folder_.reset();
            conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
            conversation_folder_from_project_ = false;
            grantChat();
        }

        // The file tools reach the model from its next round, now that there is a folder for them (5.5).
        offerToolsWhenSafe();

        // A turn under way stores the chat when it ends.
        if ( !conversation_id_.empty() && work_ != Work::Turn )
        {
            saveConversation();
        }
    }

    void SessionProcess::updateProject( const nlohmann::json& request )
    {
        const std::string id = request.value( "id", std::string{} );
        std::optional<nlohmann::json> project = projectOf( id );

        if ( !project.has_value() )
        {
            sendError( "That project is no longer stored.", nullptr );

            return;
        }

        const nlohmann::json before = *project;
        std::vector<nlohmann::json> events;

        if ( request.contains( "within" ) )
        {
            const nlohmann::json named = request[ "within" ];
            const std::string within = named.is_string() ? named.get<std::string>() : std::string{};

            if ( const std::optional<std::string> problem = placementProblem( id, within, projects_.list() ) )
            {
                sendError( *problem, nullptr );
                sendProjects();

                return;
            }

            placeProject( *project, within, nlohmann::json::object() );
            sendProjects();
            sendActivity( {} );

            return;
        }
        else if ( request.contains( "name" ) )
        {
            const std::string name = trimmed( request[ "name" ].is_string() ? request[ "name" ].get<std::string>() : std::string{} );

            if ( name.empty() )
            {
                sendError( "A project needs a name.", nullptr );

                return;
            }

            ( *project )[ "name" ] = name;
            events.push_back( { { "kind", "project.renamed" }, { "name", name } } );
        }
        else if ( request.contains( "purpose" ) )
        {
            ( *project )[ "purpose" ] = trimmed( request[ "purpose" ].is_string() ? request[ "purpose" ].get<std::string>() : std::string{} );
            events.push_back( { { "kind", "project.purpose" }, { "name", project->value( "name", std::string{} ) } } );
        }
        else if ( request.contains( "instructions" ) )
        {
            ( *project )[ "instructions" ] = request[ "instructions" ].is_string() ? request[ "instructions" ].get<std::string>() : std::string{};
            events.push_back( { { "kind", "project.instructions" }, { "name", project->value( "name", std::string{} ) } } );
        }
        else if ( request.contains( "understanding" ) )
        {
            // The note is its own file and its own events; the project's record is not changed by it.
            changeUnderstanding( id, request[ "understanding" ] );
            sendProjects();
            sendActivity( {} );

            return;
        }
        else if ( request.contains( "root" ) )
        {
            std::string problem;
            std::optional<nlohmann::json> event = changeRoot( *project, request[ "root" ], problem );

            if ( !event.has_value() )
            {
                sendError( problem, nullptr );
                sendProjects();

                return;
            }

            events.push_back( std::move( *event ) );
        }
        else
        {
            return;
        }

        ( *project )[ "updated" ] = timestamp();
        projects_.save( *project );

        // What changed rides on the change's own entry, so the journal rebuilds the record.
        events.front().update( recordChanges( before, *project ) );

        for ( nlohmann::json& event : events )
        {
            event[ "project" ] = id;
            recordEvent( std::move( event ) );
        }

        // The open chat reads the project's name, purpose and instructions as they now stand from its next response; its
        // tools and what the person allowed for it stay.
        if ( conversation_project_ == id && ( request.contains( "instructions" ) || request.contains( "name" ) || request.contains( "purpose" ) ) )
        {
            std::set<std::string, std::less<>> offered;

            for ( const Mila::Agents::Tool& tool : session().tools() )
            {
                offered.insert( tool.name );
            }

            session().withSystemPrompt( systemPrompt( offered ) );
        }

        // The open chat holds the project's root as it now stands: at its new access, or in its new place. Requests
        // wait for any reply being written.
        if ( conversation_project_ == id && request.contains( "root" ) )
        {
            holdProjectRoot( *project );
        }

        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
    }

    void SessionProcess::deleteProject( const nlohmann::json& request )
    {
        const std::string id = request.value( "id", std::string{} );

        if ( !projectOf( id ).has_value() )
        {
            sendError( "That project is no longer stored.", nullptr );

            return;
        }

        const bool delete_chats = request.value( "conversations", std::string( "keep" ) ) == "delete";

        for ( const nlohmann::json& item : store_.list() )
        {
            if ( item.value( "project", nlohmann::json( nullptr ) ) != id )
            {
                continue;
            }

            const std::string chat = item.value( "id", std::string{} );

            if ( delete_chats )
            {
                store_.remove( chat );
                forgetEverywhere( chat );
                clearNotesFrom( chat );
            }
            else if ( std::optional<nlohmann::json> stored = store_.load( chat ) )
            {
                ( *stored )[ "project" ] = nullptr;
                ( *stored )[ "folder_from_project" ] = false;
                store_.save( *stored );
            }
        }

        // The open chat goes with the project's chats, or stays in no project keeping its folder as its own.
        if ( conversation_context_ == id && !delete_chats )
        {
            conversation_context_.clear();
        }

        if ( conversation_project_ == id || conversation_context_ == id )
        {
            if ( delete_chats )
            {
                useChat( {} );
                startNewConversation();
            }
            else
            {
                conversation_project_.clear();
                conversation_folder_from_project_ = false;
                loadPlan();
            }
        }

        releaseHeldProjects( id );
        projects_.remove( id );
        removeCommandsHome( id );
        forgetEverywhere( id );
        recordEvent( { { "kind", "project.deleted" } } );

        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
    }

    bool SessionProcess::adoptFolder( const std::string& project_id, const std::string& folder, const std::string& conversation, bool making,
        Mila::Agents::FolderAccess access )
    {
        std::optional<nlohmann::json> project = projectOf( project_id );

        if ( !project.has_value() || folder.empty() || startingFolder( *project ).has_value() )
        {
            return false;
        }

        const nlohmann::json before = *project;

        const std::string_view named = access == Mila::Agents::FolderAccess::ReadWrite ? "read_write" : "read";

        // A project of sessions alone already has the folder Mila made for it (10.1): its sessions now work in it, or in
        // the one the person chose instead, the made folder going while nothing is in it.
        const nlohmann::json was = project->value( "root", nlohmann::json( nullptr ) );
        const std::string made = was.is_object() && was.value( "made", false ) ? madeOrHeldFolder( *project ) : std::string{};

        ( *project )[ "root" ] = { { "path", folder }, { "access", named } };

        if ( !made.empty() && made == folder )
        {
            ( *project )[ "root" ][ "made" ] = true;
        }
        else if ( !made.empty() )
        {
            // The project's plan goes with it to the folder it works in now.
            if ( access == Mila::Agents::FolderAccess::ReadWrite )
            {
                ProjectPlan::move( pathFromUtf8( made ), pathFromUtf8( folder ) );
            }

            MilaFolder::removeUnused( pathFromUtf8( made ) );
        }

        if ( !making )
        {
            ( *project )[ "updated" ] = timestamp();
        }

        projects_.save( *project );

        nlohmann::json event = { { "kind", "project.folder_added" }, { "project", project_id }, { "path", folder },
            { "access", named }, { "conversation", conversation } };
        event.update( recordChanges( before, *project ) );

        if ( making )
        {
            event[ "suggested" ] = "project";
        }

        recordEvent( std::move( event ) );

        return true;
    }


    std::optional<nlohmann::json> SessionProcess::projectOf( const std::string& id ) const
    {
        if ( id.empty() )
        {
            return std::nullopt;
        }

        return projects_.load( id );
    }

    std::optional<std::pair<std::string, Mila::Agents::FolderAccess>> SessionProcess::startingFolder( const nlohmann::json& project )
    {
        const nlohmann::json root = project.value( "root", nlohmann::json( nullptr ) );

        // A project of sessions alone has its folder, but its sessions do not work in it until one asks (10.1).
        if ( !root.is_object() || !root.value( "files", true ) )
        {
            return std::nullopt;
        }

        const std::string path = madeOrHeldFolder( project );

        if ( path.empty() )
        {
            return std::nullopt;
        }

        return std::pair{ path, folderAccessOf( root ) };
    }

    std::string SessionProcess::madeOrHeldFolder( const nlohmann::json& project )
    {
        const nlohmann::json root = project.value( "root", nlohmann::json( nullptr ) );

        if ( !root.is_object() || !root.contains( "path" ) || !root[ "path" ].is_string() )
        {
            return {};
        }

        return root[ "path" ].get<std::string>();
    }

    std::optional<Mila::Agents::FolderAccess> SessionProcess::projectAccess( const nlohmann::json& project, std::string_view folder )
    {
        const auto root = startingFolder( project );

        if ( folder.empty() || !root.has_value() || root->first != folder )
        {
            return std::nullopt;
        }

        return root->second;
    }

    void SessionProcess::recordEvent( nlohmann::json event )
    {
        if ( !event.contains( "time" ) )
        {
            event[ "time" ] = timestamp();
        }

        if ( !event.contains( "who" ) )
        {
            event[ "who" ] = "you";
        }

        // Completed once, so an event kept in two journals has one id in both.
        completeAsAppFact( event );

        const auto storedProject = [this, &event]( const char* field )
            {
                return event.contains( field ) && event[ field ].is_string() && projectOf( event[ field ].get<std::string>() ).has_value()
                    ? event[ field ].get<std::string>() : std::string{};
            };

        const std::string to = storedProject( "project" );
        const std::string from = storedProject( "from" );

        try
        {
            if ( !to.empty() )
            {
                projects_.history( to ).append( event );
            }

            if ( !from.empty() && from != to )
            {
                projects_.history( from ).append( event );
            }

            if ( to.empty() && from.empty() )
            {
                activity_.append( event );
            }
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "This could not be kept in Activity: {}", failure.what() ), nullptr );
        }
    }

    void SessionProcess::forgetEverywhere( const std::string& id )
    {
        try
        {
            activity_.forget( id );

            for ( const nlohmann::json& project : projects_.list() )
            {
                projects_.history( project.value( "id", std::string{} ) ).forget( id );
            }
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "Activity could not forget what was deleted: {}", failure.what() ), nullptr );
        }
    }

    void SessionProcess::alignJournals()
    {
        try
        {
            activity_.upgrade();

            for ( const nlohmann::json& project : projects_.list() )
            {
                projects_.alignJournal( project.value( "id", std::string{} ) );
            }
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "A project's history could not be brought up to date: {}", failure.what() ), nullptr );
        }
    }

    void SessionProcess::placeProject( nlohmann::json project, const std::string& within, nlohmann::json details )
    {
        const nlohmann::json before = project;
        const nlohmann::json was = project.value( "within", nlohmann::json( nullptr ) );

        project[ "within" ] = within.empty() ? nlohmann::json( nullptr ) : nlohmann::json( within );
        project[ "updated" ] = timestamp();
        projects_.save( project );

        nlohmann::json event = { { "kind", "project.placed" }, { "project", project.value( "id", std::string{} ) },
            { "name", project.value( "name", std::string{} ) }, { "within", project[ "within" ] },
            { "from_within", was.is_string() ? was : nlohmann::json( nullptr ) } };

        // The holders' names as they were, for the line Activity shows; forgotten with the holder.
        for ( const auto& [ field, named ] : { std::pair{ "within_name", within }, std::pair{ "from_within_name", was.is_string() ? was.get<std::string>() : std::string{} } } )
        {
            if ( const std::optional<nlohmann::json> holder = projectOf( named ) )
            {
                event[ field ] = holder->value( "name", std::string{} );
            }
        }

        event.update( recordChanges( before, project ) );
        event.update( details );
        recordEvent( std::move( event ) );
    }

    void SessionProcess::releaseHeldProjects( const std::string& id )
    {
        const std::vector<nlohmann::json> projects = projects_.list();
        const auto going = std::ranges::find_if( projects, [&id]( const nlohmann::json& project ) { return project.value( "id", std::string{} ) == id; } );

        if ( going == projects.end() )
        {
            return;
        }

        const std::string to = holderOf( *going, projects );

        for ( const std::string& held : heldBy( id, projects ) )
        {
            if ( const std::optional<nlohmann::json> project = projectOf( held ) )
            {
                placeProject( *project, to, { { "because", "holder_removed" } } );
            }
        }
    }
}
