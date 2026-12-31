/**
 * @file SessionProcess.Workspace.cpp
 * @brief What the page is sent about the session and the workspace: state, chats, projects, activity.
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
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

    void SessionProcess::sendState()
    {
        const bool resident = model_.resident();
        const bool thinking_capable = hasThinkingSwitch();
        const auto* effort = effortVariable();

        nlohmann::ordered_json effort_levels = nullptr;
        nlohmann::ordered_json effort_in_effect = nullptr;
        std::string thinking = "off";

        if ( effort != nullptr )
        {
            effort_levels = effort->values;
            effort_in_effect = std::string( Mila::Dnn::Conversation::resolveTemplateVariable(
                model_.agent().model().protocol()->templateVariables(), session().templateVariables(), "reasoning_effort" ) );
        }

        if ( thinking_capable && model_.agent().thinks() )
        {
            thinking = effort != nullptr ? effort_in_effect.get<std::string>() : "on";
        }

        nlohmann::ordered_json sampling = nlohmann::ordered_json::object();

        if ( resident )
        {
            const Mila::Dnn::SamplingParams effective = model_.agent().sampling();
            const Mila::Agents::SamplingOverride& chosen = settings_.sampling;

            sampling[ "temperature" ] = { { "value", effective.temperature }, { "is_model_default", !chosen.temperature } };
            sampling[ "top_k" ] = { { "value", effective.top_k }, { "is_model_default", !chosen.top_k } };
            sampling[ "top_p" ] = { { "value", effective.top_p }, { "is_model_default", !chosen.top_p } };
            sampling[ "presence_penalty" ] = { { "value", effective.presence_penalty },
                { "is_model_default", !chosen.presence_penalty } };
        }

        // The modalities this build runs for the resident model, from the library's own answer.
        nlohmann::ordered_json modalities = nlohmann::ordered_json::array();

        if ( resident )
        {
            for ( const std::string& modality : model_.agent().model().capabilities().modalities )
            {
                modalities.push_back( modality );
            }

            // Asked of the model itself, which reads pictures only where its package carries their weights.
            if ( model_.agent().model().model().readsImages() && !std::ranges::contains( modalities, nlohmann::ordered_json( "image" ) ) )
            {
                modalities.push_back( "image" );
            }
        }

        {
            const std::lock_guard<std::mutex> lock( picture_model_mutex_ );
            picture_model_ = resident ? model_.name() : std::string{};
            picture_model_reads_ = resident && model_.agent().model().model().readsImages();
        }

        // The setup's download runs on its own thread, and the session is at work while it does.
        const bool busy = busy_.load() || work_ != Work::None || installing_.load();

        const nlohmann::ordered_json stream = {
            { "stream_id", kStreamId },
            { "parent_stream_id", nullptr },
            { "conversation_id", conversation_id_.empty() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( conversation_id_ ) },
            { "busy", busy } };

        const dim_t context_length = resident ? model_.agent().plan().contextLength() : settings_.context_length.value_or( 0 );

        // Counted whole between turns; within one, each round's start says it (onAgentEvent).
        if ( work_ != Work::Turn )
        {
            measureContext();
        }

        const std::optional<dim_t> compacts_at = resident ? model_.agent().compactionThreshold() : std::nullopt;

        send( "session.state", {
            { "model", resident ? nlohmann::ordered_json( model_.name() ) : nlohmann::ordered_json( nullptr ) },
            { "loading", loading_.empty() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( loading_ ) },
            { "no_model_reason", no_model_reason_.empty() || resident
                ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( no_model_reason_ ) },
            { "context_length", context_length },
            { "context_automatic", !settings_.context_length.has_value() },
            { "context_used", context_used_ ? nlohmann::ordered_json( *context_used_ ) : nlohmann::ordered_json( nullptr ) },
            { "compacts_at", compacts_at ? nlohmann::ordered_json( *compacts_at ) : nlohmann::ordered_json( nullptr ) },
            { "thinking_capable", thinking_capable },
            { "thinking", thinking },
            { "effort", std::move( effort_in_effect ) },
            { "effort_levels", std::move( effort_levels ) },
            { "detail", settings_.detail },
            { "sampling", std::move( sampling ) },
            { "modalities", std::move( modalities ) },
            { "folder", conversationFolder() },
            { "folder_access", !conversation_folder_ ? nlohmann::ordered_json( nullptr )
                : nlohmann::ordered_json( conversation_folder_access_ == Mila::Agents::FolderAccess::ReadWrite ? "read_write" : "read" ) },
            { "allowed_for_chat", allowedForChat() },
            { "project", conversation_project_.empty() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( conversation_project_ ) },
            { "folder_from_project", conversation_folder_.has_value() && conversation_folder_from_project_ },
            { "ended", !conversation_ended_.empty() },
            { "web_search", web_search_.has_value() },
            { "run_commands", settings_.run_commands },
            { "person_name", settings_.person_name },
            { "person_record", [this]
                {
                    // Every entry, newest first, for Settings to show whole (AssistantPersonRecord.md 5).
                    nlohmann::ordered_json entries = nlohmann::ordered_json::array();

                    for ( const nlohmann::json& entry : person_record_.entries() )
                    {
                        entries.push_back( nlohmann::ordered_json::parse( entry.dump() ) );
                    }

                    return entries;
                }() },
            { "commit_name", settings_.commit_name },
            { "commit_email", settings_.commit_email },
            { "run_commands_problem", container_problem_.empty()
                ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( container_problem_ ) },
            { "program_folders", programFoldersShown() },
            { "busy", busy },
            { "license_accepted", licenseAccepted() },
            { "onboarding", onboardingState() },
            { "onboarding_agreed", settings_.download_agreed },
            { "panes_done", panes_done_ },
            { "setup_conversation", settings_.interview_conversation.empty()
                ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( settings_.interview_conversation ) },
            { "whats_new", [this]
                {
                    const std::string text = whatsNew();

                    return text.empty() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( text );
                }() },
            { "streams", nlohmann::ordered_json::array( { stream } ) } } );
    }

    void SessionProcess::measureContext()
    {
        if ( !model_.resident() )
        {
            context_used_.reset();

            return;
        }

        try
        {
            context_used_ = model_.agent().contextTokens();
        }
        catch ( const std::invalid_argument& )
        {
            // A template variable the template refuses is said where it is set; the count waits for it.
            context_used_.reset();
        }
    }

    nlohmann::ordered_json SessionProcess::programFoldersShown() const
    {
        nlohmann::ordered_json shown = nlohmann::ordered_json::array();

        if ( container_ )
        {
            for ( const std::filesystem::path& folder : programs_.folders )
            {
                const std::u8string text = folder.u8string();
                shown.push_back( std::string( text.begin(), text.end() ) );
            }
        }

        return shown;
    }

    nlohmann::json SessionProcess::conversationFolder() const
    {
        return conversation_folder_ ? nlohmann::json( *conversation_folder_ ) : nlohmann::json( nullptr );
    }

    nlohmann::ordered_json SessionProcess::allowedForChat() const
    {
        nlohmann::ordered_json allowed = nlohmann::ordered_json::array();

        for ( const std::string& name : session().gate().allowedForConversation() )
        {
            allowed.push_back( name );
        }

        if ( commands_allowed_for_chat_ )
        {
            allowed.push_back( std::string( CommandTool::kName ) );
        }

        return allowed;
    }

    nlohmann::json SessionProcess::chatsListed() const
    {
        nlohmann::json items = store_.list();

        for ( const nlohmann::json& project : projects_.list() )
        {
            const std::string folder = madeOrHeldFolder( project );

            if ( const auto plan = folder.empty() ? std::nullopt : ProjectPlan::read( pathFromUtf8( folder ) ) )
            {
                givePlan( items, project.value( "id", std::string{} ), plan->conversation, plan->steps );
            }
        }

        return items;
    }

    void SessionProcess::sendConversations()
    {
        nlohmann::json items = chatsListed();

        // Each file Mila wrote is compared with the disk as the list is drawn (AssistantInterface.md 4.3, *Needs you*).
        const auto compare = [this]( nlohmann::json& holder )
            {
                if ( !holder.contains( "wrote" ) || !holder[ "wrote" ].is_array() )
                {
                    return;
                }

                for ( nlohmann::json& file : holder[ "wrote" ] )
                {
                    file[ "disk" ] = diskState( file.value( "written", nlohmann::json( nullptr ) ) );
                    file.erase( "written" );
                }
            };

        for ( nlohmann::json& item : items )
        {
            compare( item );

            // A project session's files, the chat's own in one project (AssistantMasterSession.md 4.3).
            if ( item.contains( "sessions" ) && item[ "sessions" ].is_array() )
            {
                for ( nlohmann::json& session : item[ "sessions" ] )
                {
                    compare( session );
                }
            }
        }

        send( "conversations.list", { { "items", std::move( items ) } } );
    }

    void SessionProcess::openCreation( const nlohmann::json& request )
    {
        // Read from the store, on the request reader: between turns the open chat's file holds every message it has, and
        // during one every message before it, so a file this turn writes is not yet the chat's (nor marked so in the
        // explorer, which opens it as the project's).
        const std::string id = request.value( "conversation_id", std::string{} );
        const std::optional<nlohmann::json> conversation = id.empty() ? std::nullopt : store_.load( id );
        std::optional<nlohmann::json> creation;

        if ( conversation.has_value() && request.contains( "path" ) && request[ "path" ].is_string() )
        {
            creation = fileCreation( *conversation, request[ "path" ].get<std::string>() );
        }

        if ( !creation.has_value() )
        {
            sendError( "That file is no longer among what Mila created.", nullptr );

            return;
        }

        nlohmann::json content = { { "content", nullptr }, { "content_kind", nullptr } };
        nlohmann::json disk = nullptr;

        if ( ( *creation )[ "kind" ] == "file" )
        {
            const nlohmann::json location = ( *creation )[ "location" ];

            if ( location.is_string() )
            {
                const std::string text = location.get<std::string>();

                content = showableContent( std::filesystem::path( std::u8string( text.begin(), text.end() ) ) );
            }

            // The last write's record, which only the stored calls hold.
            for ( const nlohmann::json& file : summarizeConversation( *conversation )[ "wrote" ] )
            {
                if ( file[ "path" ] == ( *creation )[ "path" ] )
                {
                    disk = diskState( file[ "written" ] );
                }
            }
        }

        send( "creation.loaded", { { "creation", std::move( *creation ) }, { "content", content[ "content" ] },
            { "content_kind", content[ "content_kind" ] }, { "disk", std::move( disk ) } } );
    }

    void SessionProcess::sendWorkspace()
    {
        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
    }

    void SessionProcess::sendProjects()
    {
        nlohmann::json items = nlohmann::json::array();
        const std::vector<nlohmann::json> projects = projects_.list();

        // Whether a project made from Mila's suggestion can still be undone, which the overview's card offers.
        for ( const nlohmann::json& project : projects )
        {
            nlohmann::json item = project;
            item[ "undo" ] = undoable( project, projects );

            // Mila's notes of it, the clean one and the one that rests on content from outside, which its page shows.
            const nlohmann::json understanding = projects_.understanding( project.value( "id", std::string{} ) );
            item[ "understanding" ] = understanding.value( "current", nlohmann::json( nullptr ) );
            item[ "understanding_marked" ] = understanding.value( "marked", nlohmann::json( nullptr ) );

            // Instructions Mila suggested, which the person uses or declines there or on the call.
            item[ "suggested_instructions" ] = projects_.suggestion( project.value( "id", std::string{} ) );

            // Its plan, which its page and the explorer show: the steps, how far they came and the chat that last worked on
            // them.
            const std::string folder = madeOrHeldFolder( project );
            const auto plan = folder.empty() ? std::nullopt : ProjectPlan::read( pathFromUtf8( folder ) );
            item[ "plan" ] = !plan ? nlohmann::json( nullptr )
                : nlohmann::json{ { "id", plan->id }, { "updated", plan->updated }, { "conversation", plan->conversation },
                    { "steps", plan->steps.toJson() }, { "progress", plan->steps.progress() } };

            // The project's app by name, or null, so the Workspace can offer every app at a click (2026-12-12:
            // the Workspace shows the projects' apps, to reach them fast).
            const nlohmann::json root = project.value( "root", nlohmann::json( nullptr ) );

            const bool rooted = root.is_object() && root.value( "path", nlohmann::json( nullptr ) ).is_string();

            item[ "app" ] = rooted ? projectAppName( pathFromUtf8( root[ "path" ].get<std::string>() ) ) : nlohmann::json( nullptr );
            item[ "app_icon" ] = rooted ? projectAppIcon( pathFromUtf8( root[ "path" ].get<std::string>() ) ) : nlohmann::json( nullptr );
            items.push_back( std::move( item ) );
        }

        // The explorer is a project's view, so its roots are the projects' folders alone (walk 17, 2026-11-29).
        ProjectExplorer::Roots roots;
        DataTools::Projects data_projects;

        for ( const nlohmann::json& project : projects )
        {
            const nlohmann::json root = project.value( "root", nlohmann::json( nullptr ) );

            if ( root.is_object() && root.value( "path", nlohmann::json( nullptr ) ).is_string() )
            {
                const std::filesystem::path folder = pathFromUtf8( root[ "path" ].get<std::string>() );

                roots.emplace( project.value( "id", std::string{} ), std::pair{ folder, root.value( "access", std::string{} ) == "read_write" } );
                data_projects.emplace( project.value( "id", std::string{} ), DataTools::Project{ project.value( "name", std::string{} ), folder } );
            }
        }

        data_tools_.setProjects( std::move( data_projects ) );
        program_runner_.setRoots( roots );
        git_status_.setRoots( roots );
        record_maker_.setRoots( roots );
        explorer_.setRoots( std::move( roots ) );
        send( "projects.list", { { "items", std::move( items ) } } );
    }

    void SessionProcess::sendActivity( const std::string& before )
    {
        constexpr std::size_t kMostEvents = 200;

        std::vector<nlohmann::json> events = activity_.read();

        for ( const nlohmann::json& project : projects_.list() )
        {
            for ( nlohmann::json& event : projects_.history( project.value( "id", std::string{} ) ).read() )
            {
                events.push_back( std::move( event ) );
            }
        }

        // A chat moved between two projects is in the history of each, the same event twice.
        std::set<std::string> seen;
        std::vector<nlohmann::json> kept;

        for ( nlohmann::json& event : events )
        {
            const std::string time = event.value( "time", std::string{} );

            // The journal's starting record is the app's bookkeeping, not something that happened.
            if ( event.value( "kind", std::string{} ) == "project.recorded" )
            {
                continue;
            }

            if ( ( !before.empty() && !( time < before ) ) || !seen.insert( event.dump() ).second )
            {
                continue;
            }

            kept.push_back( std::move( event ) );
        }

        std::ranges::stable_sort( kept, []( const nlohmann::json& left, const nlohmann::json& right )
            {
                return left.value( "time", std::string{} ) > right.value( "time", std::string{} );
            } );

        const bool more = kept.size() > kMostEvents;
        kept.resize( std::min( kept.size(), kMostEvents ) );

        nlohmann::json items = nlohmann::json::array();

        for ( nlohmann::json& event : kept )
        {
            items.push_back( std::move( event ) );
        }

        const nlohmann::json earliest = more ? nlohmann::json( items.back().value( "time", std::string{} ) ) : nlohmann::json( nullptr );

        send( "activity.list", { { "items", std::move( items ) }, { "before", earliest } } );
    }
}
