/**
 * @file SessionProcess.Offers.cpp
 * @brief What Mila does in the workspace on the person's word: names, projects made and moved, deletes.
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

    // ---- Offers ---------------------------------------------------------------------------

    void SessionProcess::startUnnamed()
    {
        // Only Mila or the person names a chat; until one does it is a new chat (Todd, 2026-11-29: "it certainly should
        // not have been the harness/app").
        conversation_title_ = unnamedTitle( conversation_project_ );
        conversation_named_ = false;

        // Before the turn's first round, so its prompt offers name_chat.
        if ( session().gate().find( kNameChatName ) == nullptr )
        {
            offerTools();
        }
    }

    std::string SessionProcess::nameChat( const std::string& arguments )
    {
        if ( conversation_id_.empty() || conversation_named_ )
        {
            return "This chat already has its name, so it was not changed. Go on with your reply.";
        }

        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string given = chatName( parsed.is_object() ? parsed.value( "title", std::string{} ) : std::string{} );

        if ( given.empty() || given.size() > kMostChatNameCharacters )
        {
            return "The chat was not named: give it a name of two to five words.";
        }

        // No two chats share a name (Todd, 2026-12-16): one Mila gives that another has takes the first number free.
        std::string name = given;

        for ( int number = 2; store_.titleTaken( name, conversation_id_ ); ++number )
        {
            name = std::format( "{} {}", given, number );
        }

        // The stored chat holds this turn's message already; the rest of the turn is stored when it ends.
        store_.rename( conversation_id_, name, "mila" );
        conversation_title_ = name;
        conversation_named_ = true;
        conversation_named_by_ = "mila";
        sendConversations();

        // Named once: the tool and its passage go when the turn ends, not after this call, so the turn's later rounds
        // keep the prompt they share; a second call is told the chat has its name.
        tools_changed_for_next_turn_ = true;

        return std::format( "Named this chat {}. Now write your reply.", name );
    }

    std::string SessionProcess::makeSuggestedProject( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();
        const std::vector<nlohmann::json> projects = projects_.list();
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );

        // The person has one conversation, and it belongs to no project: a project is made and the conversation turns to
        // it, and no chat moves (AssistantMasterSession.md 4.1).
        const nlohmann::json checked = projectToMake( arguments, store_.list(), projects, conversation_id_, names_allowed, false );

        if ( !checked[ "offer" ].is_object() )
        {
            return checked[ "result" ].get<std::string>();
        }

        // The project to hold it, found before anything is made, so a name that fits none or several makes nothing.
        const std::string within_words = parsed.is_object() && parsed.contains( "within" ) && parsed[ "within" ].is_string()
            ? parsed[ "within" ].get<std::string>() : std::string{};
        std::string within;

        if ( !namesWorkspace( within_words ) )
        {
            const nlohmann::json holder = projectNamed( within_words, projects, "nothing was made", names_allowed );

            if ( !holder.contains( "project" ) )
            {
                return holder[ "result" ].get<std::string>();
            }

            within = holder[ "project" ][ "id" ].get<std::string>();
        }

        nlohmann::json offer = checked[ "offer" ];
        const std::string name = offer.value( "name", std::string{} );

        // Mila makes the project's folder named for it in the Workspace, which the person can change while it is empty
        // (AssistantProjects.md 2.1, 10.1); a project of sessions alone has it too, its sessions working in it once one
        // asks (7.4). A call that does not say is taken to work in it, as software, the work that most often makes a
        // project, does. A folder the conversation was given goes with the project made while the Workspace is in focus,
        // as the work begun there is the project's.
        const nlohmann::json wants = parsed.is_object() ? parsed.value( "works_on_files", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );
        const bool with_folder = !wants.is_boolean() || wants.get<bool>();
        const bool takes_folder = conversation_project_.empty() && conversation_folder_.has_value();
        std::string made;

        try
        {
            made = makeProject( name, offer.value( "purpose", std::string{} ),
                { { "conversation_id", conversation_id_ }, { "call_id", announced_call_id_ } },
                takes_folder ? *conversation_folder_ : std::string{},
                takes_folder ? conversation_folder_access_ : Mila::Agents::FolderAccess::ReadWrite, with_folder );
        }
        catch ( const std::exception& failed )
        {
            return std::format( "The project was not made: {}. Tell the user, in a sentence.", failed.what() );
        }

        std::string placed;

        if ( !within.empty() )
        {
            if ( const std::optional<nlohmann::json> project = projectOf( made ) )
            {
                placeProject( *project, within, { { "who", "mila" } } );
                placed = std::format( ", within {}", projectOf( within ).value_or( nlohmann::json::object() ).value( "name", std::string{} ) );
            }
        }

        // The conversation turns to the project made, so the reply's next calls work in it: its folder and its tools from
        // the next round, as a focus the person gives does (useFocus).
        useFocus( made );

        // A Workspace chat the project was made from goes with it, whole (Todd, 2026-12-15: Learning about whales is a
        // Whale Studies chat). A chat already in a project stays there; the next message, in the new one, begins a chat.
        if ( conversation_context_.empty() )
        {
            conversation_context_ = made;
        }

        const std::optional<nlohmann::json> project = projectOf( made );
        const auto root = project.has_value() ? startingFolder( *project ) : std::nullopt;
        const std::string folder = project.has_value() ? madeOrHeldFolder( *project ) : std::string{};

        // The name it was made with: its folder's number joins it when the name was taken (projectNameFor).
        const std::string made_name = project.has_value() ? project->value( "name", name ) : name;

        if ( !folder.empty() )
        {
            offer[ "root" ] = folder;
        }

        offer.erase( "chats" );
        offer[ "moved" ] = false;
        offer[ "name" ] = made_name;
        offer[ "state" ] = "accepted";
        offer[ "project" ] = made;
        offer[ "decided" ] = timestamp();
        keepOffer( std::move( offer ) );

        // The window brings it into focus as well, so the person sees where Mila works and their next message goes on
        // there, as when they make a project themselves (Todd, 2026-12-15, the Frogs run: the focus moved and the window
        // did not).
        sendProjects();
        send( "project.made", { { "id", made } } );

        return std::format( "Made the project {}{}, in the folder {}, and you are working in it now.{} Go on with what the "
            "user asked in this same reply.", made_name, placed, folder,
            root.has_value() ? std::string( " You can work on files in its folder and run commands there from your next call." )
                : std::string() );
    }

    std::string SessionProcess::changeProjectByMila( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::vector<nlohmann::json> projects = projects_.list();
        const nlohmann::json found = projectNamed( argumentText( parsed, "project" ), projects, "nothing was changed", names_allowed );

        if ( !found.contains( "project" ) )
        {
            return found[ "result" ].get<std::string>();
        }

        const std::string id = found[ "project" ][ "id" ].get<std::string>();
        std::optional<nlohmann::json> project = projectOf( id );

        if ( !project.has_value() )
        {
            return "That project is no longer stored, and nothing was changed.";
        }

        std::vector<std::string> done;

        // Where it sits first, by the same check the person's own placing takes: never within itself or what it holds.
        if ( parsed.is_object() && parsed.contains( "within" ) && parsed[ "within" ].is_string() )
        {
            std::string within;

            if ( !namesWorkspace( parsed[ "within" ].get<std::string>() ) )
            {
                const nlohmann::json holder = projectNamed( parsed[ "within" ].get<std::string>(), projects, "nothing was changed", names_allowed );

                if ( !holder.contains( "project" ) )
                {
                    return holder[ "result" ].get<std::string>();
                }

                within = holder[ "project" ][ "id" ].get<std::string>();
            }

            if ( const std::optional<std::string> problem = placementProblem( id, within, projects ) )
            {
                return std::format( "{} was not moved: {}.", project->value( "name", std::string{} ), *problem );
            }

            placeProject( *project, within, { { "who", "mila" } } );
            project = projectOf( id );
            done.push_back( within.empty() ? std::string( "placed in the Workspace" )
                : std::format( "placed within {}", projectOf( within ).value_or( nlohmann::json::object() ).value( "name", std::string{} ) ) );
        }

        const nlohmann::json before = *project;
        std::vector<nlohmann::json> events;

        if ( const std::string name = trimmed( argumentText( parsed, "name" ) ); !name.empty() && name != project->value( "name", std::string{} ) )
        {
            ( *project )[ "name" ] = name;
            events.push_back( { { "kind", "project.renamed" }, { "name", name } } );
            done.push_back( std::format( "renamed {}", name ) );
        }

        if ( parsed.is_object() && parsed.contains( "purpose" ) && parsed[ "purpose" ].is_string() )
        {
            ( *project )[ "purpose" ] = trimmed( parsed[ "purpose" ].get<std::string>() );
            events.push_back( { { "kind", "project.purpose" }, { "name", project->value( "name", std::string{} ) } } );
            done.push_back( "its purpose written" );
        }

        // The instructions end every session's system prompt, so in a chat that has read from outside the person was
        // asked on the call's card before this ran (the gate's every-time rule).
        if ( parsed.is_object() && parsed.contains( "instructions" ) && parsed[ "instructions" ].is_string() )
        {
            ( *project )[ "instructions" ] = parsed[ "instructions" ].get<std::string>();
            events.push_back( { { "kind", "project.instructions" }, { "name", project->value( "name", std::string{} ) } } );
            done.push_back( "its instructions written" );
        }

        if ( !events.empty() )
        {
            ( *project )[ "updated" ] = timestamp();
            projects_.save( *project );
            events.front().update( recordChanges( before, *project ) );

            for ( nlohmann::json& event : events )
            {
                event[ "project" ] = id;
                event[ "who" ] = "mila";
                recordEvent( std::move( event ) );
            }

            // The open chat reads the project as it now stands from its next response, as a change in the window does.
            if ( conversation_project_ == id )
            {
                std::set<std::string, std::less<>> offered;

                for ( const Mila::Agents::Tool& tool : session().tools() )
                {
                    offered.insert( tool.name );
                }

                session().withSystemPrompt( systemPrompt( offered ) );
            }
        }

        if ( done.empty() )
        {
            return "Nothing was asked to change, so the project is as it was. Say what the user wants changed: name, purpose, "
                "instructions or within.";
        }

        std::string said;

        for ( const std::string& each : done )
        {
            said += said.empty() ? each : "; " + each;
        }

        return std::format( "Changed the project {}: {}. Say so in a sentence, then go on.", before.value( "name", std::string{} ), said );
    }

    std::string SessionProcess::renameChatByMila( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string name = chatName( argumentText( parsed, "name" ) );

        if ( name.empty() || name.size() > kMostChatNameCharacters )
        {
            return "The chat was not renamed: give it a name of two to five words.";
        }

        const std::string chat_words = trimmed( argumentText( parsed, "chat" ) );
        std::string id = conversation_id_;

        if ( !chat_words.empty() && !namesThisChat( chat_words ) )
        {
            const nlohmann::json found = chatNamedBy( chat_words, store_.list(), conversation_id_, "nothing was renamed", names_allowed );

            if ( !found.contains( "chat" ) )
            {
                return found[ "result" ].get<std::string>();
            }

            id = found[ "chat" ][ "id" ].get<std::string>();
        }

        if ( id.empty() || !store_.rename( id, name, "mila" ) )
        {
            return "That chat is not stored, so it was not renamed.";
        }

        if ( id == conversation_id_ )
        {
            conversation_title_ = name;
            conversation_named_by_ = "mila";

            // name_chat leaves the prompt between turns, never in the middle of one (nameChat).
            if ( !std::exchange( conversation_named_, true ) )
            {
                tools_changed_for_next_turn_ = true;
            }
        }

        sendConversations();

        return std::format( "Renamed {} to {}. Say so in a sentence, then go on.", id == conversation_id_ ? "this chat" : "the chat", name );
    }

    std::string SessionProcess::deleteByMila( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string kind = argumentText( parsed, "kind" );
        const std::string words = argumentText( parsed, "name" );

        if ( kind == "project" )
        {
            const nlohmann::json found = projectNamed( words, projects_.list(), "nothing was deleted", names_allowed );

            if ( !found.contains( "project" ) )
            {
                return found[ "result" ].get<std::string>();
            }

            // Its sessions are kept, in no project, and the projects it held move up to what held it, as the window's
            // *Delete, keep its chats* does; its folder and the files in it are not touched.
            deleteProject( { { "id", found[ "project" ][ "id" ] }, { "conversations", "keep" } } );

            return std::format( "Deleted the project {}. Its chats are kept, out of the project, the projects it held moved up, and "
                "its folder and files were not touched. Say so in a sentence.", found[ "project" ][ "name" ].get<std::string>() );
        }

        if ( kind == "chat" )
        {
            if ( namesThisChat( words ) )
            {
                return "This chat cannot delete itself; nothing was deleted. The user can delete it from its menu.";
            }

            const nlohmann::json found = chatNamedBy( words, store_.list(), conversation_id_, "nothing was deleted", names_allowed );

            if ( !found.contains( "chat" ) )
            {
                return found[ "result" ].get<std::string>();
            }

            deleteConversation( found[ "chat" ][ "id" ].get<std::string>() );

            return std::format( "Deleted the chat {}. Say so in a sentence.", found[ "chat" ][ "title" ].get<std::string>() );
        }

        return "Say whether a project or a chat is to be deleted; nothing was deleted.";
    }

    void SessionProcess::keepOffer( nlohmann::json offer )
    {
        offer[ "time" ] = timestamp();

        if ( announced_call_id_.empty() )
        {
            return;
        }

        storedCall( announced_call_id_ )[ "offer" ] = offer;

        send( "turn.offer", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "call_id", announced_call_id_ },
            { "offer", std::move( offer ) } } );
    }

    void SessionProcess::changeStoredOffer( const std::string& conversation_id, const std::string& call_id,
        const std::function<void( nlohmann::json& )>& change )
    {
        std::optional<nlohmann::json> stored = store_.load( conversation_id );

        if ( !stored.has_value() || !stored->contains( "messages" ) )
        {
            return;
        }

        if ( nlohmann::json* offer = offerOnCall( ( *stored )[ "messages" ], call_id ) )
        {
            change( *offer );
            store_.save( *stored );
        }
    }

    void SessionProcess::undoProject( const nlohmann::json& request )
    {
        const std::string id = request.value( "id", std::string{} );
        const std::optional<nlohmann::json> project = projectOf( id );

        if ( !project.has_value() || !undoable( *project, projects_.list() ) )
        {
            sendError( "That project can no longer be undone. It can be deleted from its page.", nullptr );
            sendProjects();

            return;
        }

        // Its chats go back to no project, where every chat a suggestion gathers came from.
        for ( const nlohmann::json& item : store_.list() )
        {
            if ( item.value( "project", nlohmann::json( nullptr ) ) != id )
            {
                continue;
            }

            if ( std::optional<nlohmann::json> stored = store_.load( item.value( "id", std::string{} ) ) )
            {
                ( *stored )[ "project" ] = nullptr;
                ( *stored )[ "folder_from_project" ] = false;
                store_.save( *stored );
            }
        }

        const nlohmann::json suggested = project->value( "suggested", nlohmann::json::object() );
        const std::string offered_in = suggested.value( "conversation_id", std::string{} );
        const std::string call_id = suggested.value( "call_id", std::string{} );

        if ( conversation_project_ == id )
        {
            conversation_project_.clear();
            conversation_folder_from_project_ = false;
        }

        if ( conversation_context_ == id )
        {
            conversation_context_.clear();
        }

        if ( !offered_in.empty() && offered_in == conversation_id_ )
        {
            if ( nlohmann::json* offer = offerOnCall( conversation_messages_, call_id ) )
            {
                ( *offer )[ "state" ] = "undone";
            }
        }
        else if ( !offered_in.empty() )
        {
            changeStoredOffer( offered_in, call_id, []( nlohmann::json& offer ) { offer[ "state" ] = "undone"; } );
        }

        if ( !conversation_id_.empty() )
        {
            saveConversation();
        }

        const std::string name = project->value( "name", std::string{} );

        // The folder Mila made for it goes too while nothing is in it; one with files, or the person's own, stays, and
        // a chat holding it keeps it as its own (AssistantProjects.md 2.1).
        if ( const std::string root = madeOrHeldFolder( *project );
            !root.empty() && project->value( "root", nlohmann::json::object() ).value( "made", false ) )
        {
            std::error_code failed;

            if ( std::filesystem::is_empty( pathFromUtf8( root ), failed ) && std::filesystem::remove( pathFromUtf8( root ), failed )
                && conversation_folder_ == root )
            {
                conversation_folder_.reset();
                conversation_folder_access_ = Mila::Agents::FolderAccess::Read;
                refreshTools();
            }
        }

        releaseHeldProjects( id );
        projects_.remove( id );
        forgetEverywhere( id );
        recordEvent( { { "kind", "project.undone" }, { "name", name } } );

        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
    }

    bool SessionProcess::undoable( const nlohmann::json& project, const std::vector<nlohmann::json>& projects ) const
    {
        try
        {
            return projectUndoable( project, projects_.history( project.value( "id", std::string{} ) ).read(), projects );
        }
        catch ( const std::invalid_argument& )
        {
            return false;
        }
    }
}
