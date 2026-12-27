/**
 * @file SessionProcess.ProjectData.cpp
 * @brief A project's records, app and notes, as the model reads and changes them.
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
    using Mila::Deployment::DeploymentRequest;
    using Mila::Deployment::DeploymentRefusedError;
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

    Mila::Agents::ToolResult SessionProcess::answerDataTool( std::string_view tool, const std::string& arguments ) const
    {
        const nlohmann::json given = arguments.empty() ? nlohmann::json::object() : nlohmann::json::parse( arguments, nullptr, false );

        if ( given.is_discarded() )
        {
            return Mila::Agents::ToolResult( std::format( "{}'s arguments are not JSON.", tool ), Mila::Agents::ResultOrigin::Application );
        }

        try
        {
            return Mila::Agents::ToolResult( data_tools_.answer( conversation_project_, tool, given, DataTools::Caller::Model ).dump(),
                Mila::Agents::ResultOrigin::Outside );
        }
        catch ( const std::exception& refused )
        {
            return Mila::Agents::ToolResult( refused.what(), Mila::Agents::ResultOrigin::Application );
        }
    }

    Mila::Agents::ToolResult SessionProcess::readApp()
    {
        if ( !conversation_folder_ || !conversation_folder_from_project_ )
        {
            return Mila::Agents::ToolResult( "This chat does not work in its project's folder, where the app is.", Mila::Agents::ResultOrigin::Application );
        }

        // As plain text, the app's files and the kit's description as they are written: as JSON the description was one
        // escaped string, which read as broken to the person and the model alike.
        const nlohmann::ordered_json read = app_changes_.read( pathFromUtf8( *conversation_folder_ ) );
        std::string text;

        if ( read.contains( "note" ) )
        {
            text += read[ "note" ].get<std::string>() + "\n\n";
        }

        if ( read[ "app_html" ].is_string() )
        {
            text += "app.json:\n" + read[ "app_json" ].dump( 2 ) + "\n\napp.html:\n" + read[ "app_html" ].get<std::string>() + "\n\n";
        }

        // The kit is given once a conversation, at its start (placedCalls): read again with every look at the app, the
        // same description would fill the conversation again each time.
        if ( read[ "kit_description" ].is_string() && kit_given_in_ != conversation_id_ )
        {
            text += read[ "kit_description" ].get<std::string>();
            kit_given_in_ = conversation_id_;
        }
        else if ( read[ "kit_description" ].is_string() )
        {
            text += "The kit's description was given at the start of this chat.";
        }

        // With no app there are only Mila's own words here, and a chat that read nothing else has read nothing from outside.
        return Mila::Agents::ToolResult( text, read[ "app_html" ].is_string() ? Mila::Agents::ResultOrigin::Outside
            : Mila::Agents::ResultOrigin::Application );
    }

    Mila::Agents::ToolResult SessionProcess::changeApp( const std::string& arguments, std::stop_token stop )
    {
        const auto inWords = []( std::string text ) { return Mila::Agents::ToolResult( std::move( text ), Mila::Agents::ResultOrigin::Application ); };

        if ( !conversation_folder_ || !conversation_folder_from_project_ )
        {
            throw std::runtime_error( "This chat does not work in its project's folder, where the app is." );
        }

        if ( conversation_folder_access_ != Mila::Agents::FolderAccess::ReadWrite )
        {
            throw std::runtime_error( "The project's folder is held to read only here, so its app cannot be changed." );
        }

        const nlohmann::json given = arguments.empty() ? nlohmann::json::object() : nlohmann::json::parse( arguments, nullptr, false );

        if ( given.is_discarded() )
        {
            throw std::runtime_error( "write_app's arguments are not JSON." );
        }

        const std::filesystem::path root = pathFromUtf8( *conversation_folder_ );

        // A wrong use throws, and a version not kept is thrown too, so the call fails as the model reads it: in the
        // first run (2026-12-12) a result saying the app was unchanged read as done, and the reply said it was made. A
        // failure's words are the tool's origin, from outside, since the check's came from running the app over the
        // project's records.
        // Three versions refused in one reply and it stops, to tell the person what went wrong: in the first run
        // (2026-12-12) the model rewrote the same mistake round after round (AssistantProjectApps.md 4.6, the ladder's
        // first step being the errors back to the model, its next a reflection).
        // Said as not checked: in the household spending run (2026-12-13) the model read "refused" after the limit as
        // its new version failing, and told him even a simple app was refused.
        if ( app_versions_refused_ >= kMostAppVersionsRefused )
        {
            throw std::runtime_error( std::format( "This version was not checked or kept: {} versions were already refused in this reply, so "
                "no more are tried now. Stop, and tell the user what went wrong and what you tried.", kMostAppVersionsRefused ) );
        }

        const auto refused = [ this ]( std::string text )
            {
                if ( ++app_versions_refused_ >= kMostAppVersionsRefused )
                {
                    text += std::format( "\nThat is {} versions refused in this reply: stop here, without trying again, and tell the user what "
                        "went wrong and what you tried.", kMostAppVersionsRefused );
                }

                return std::runtime_error( text );
            };

        AppChanges::Outcome outcome;

        try
        {
            outcome = app_changes_.change( conversation_project_, root, given, stop );
        }
        // Refused before it was loaded -- no kit.start, a script never closed -- it was never checked, so it costs no try:
        // the same run's first version had no kit and left two tries for the app itself.
        catch ( const std::invalid_argument& wrong )
        {
            throw std::runtime_error( wrong.what() );
        }

        if ( !outcome.kept )
        {
            throw refused( outcome.text );
        }

        send( "app.loaded", { { "project", conversation_project_ }, { "app", outcome.app } } );

        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        recordEvent( { { "kind", "app.changed" }, { "who", "mila" }, { "by", "model" }, { "exposed", !session().exposure().empty() },
            { "rests_on", nlohmann::json::array( { conversation_id_ } ) }, { "project", conversation_project_ }, { "conversation", conversation_id_ },
            { "name", project.has_value() ? project->value( "name", std::string{} ) : std::string{} } } );
        sendActivity( {} );

        // Kept: Mila's own words, which expose nothing.
        return inWords( outcome.text );
    }

    bool SessionProcess::lastWorkFailed() const
    {
        for ( auto stored = turn_calls_.rbegin(); stored != turn_calls_.rend(); ++stored )
        {
            const std::string name = stored->value( "name", std::string{} );

            if ( name == TaskPlan::kMakeName || name == TaskPlan::kUpdateName || name == TaskPlan::kChangeName || stored->value( "placed", false ) )
            {
                continue;
            }

            return stored->value( "is_error", false );
        }

        return false;
    }

    std::vector<ToolCall> SessionProcess::placedCalls() const
    {
        // Once a chat, the first time it turns to the project, not again while the chat stays with it.
        if ( conversation_project_.empty() || introduced_projects_.contains( conversation_project_ ) )
        {
            return {};
        }

        const auto offered = [ this ]( std::string_view name ) { return session().gate().find( name ) != nullptr; };
        std::vector<ToolCall> placed;

        if ( offered( kReadProjectNotesName )
            && projects_.understanding( conversation_project_ ).value( "current", nlohmann::json( nullptr ) ).is_object() )
        {
            placed.push_back( ToolCall{ std::string( kReadProjectNotesName ), "{}" } );
        }

        // Where its plan stands, while there is work left in it.
        if ( offered( TaskPlan::kReadName ) && plan_.steps.unfinished() )
        {
            placed.push_back( ToolCall{ std::string( TaskPlan::kReadName ), "{}" } );
        }

        // What the project's data is, known from the start rather than found: in the household spending run
        // (2026-12-13) every chat began by looking for the one file the project was made from ("Mila should not need to
        // find the data source for this project").
        if ( offered( "list_records" ) && hasRecords() )
        {
            placed.push_back( ToolCall{ "list_records", std::format( "{{\"limit\":{}}}", kRecordsPlaced ) } );
        }

        // The app as it is and the kit it is written with, before any version is written: the same run wrote its first
        // version with no kit, read the kit only when refused, and spent a try on it (the details came too late). A project
        // that has not worked on files yet has no app, and the call would only be refused.
        if ( offered( AppChanges::kReadName ) && offered( AppChanges::kChangeName )
            && !focusRefusal( AppChanges::kReadName, false ).has_value() )
        {
            placed.push_back( ToolCall{ std::string( AppChanges::kReadName ), "{}" } );
        }

        return placed;
    }

    bool SessionProcess::hasRecords() const
    {
        try
        {
            const nlohmann::json listed = data_tools_.answer( conversation_project_, "list_records", { { "limit", 1 } },
                DataTools::Caller::Model );

            return listed.contains( "records" ) && listed[ "records" ].is_array() && !listed[ "records" ].empty();
        }
        catch ( const std::exception& )
        {
            return false;
        }
    }

    Mila::Agents::ToolResult SessionProcess::readProjectNotes()
    {
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        if ( !project.has_value() )
        {
            return Mila::Agents::ToolResult( "This chat is in no project, so there are no notes to read.",
                Mila::Agents::ResultOrigin::Application );
        }

        const std::string name = project->value( "name", std::string{} );
        const nlohmann::json current = projects_.understanding( conversation_project_ ).value( "current", nlohmann::json( nullptr ) );

        // The app's call has no question before it, so it is announced here, as the model's calls are when asked.
        if ( announced_call_id_.empty() )
        {
            announceCall( kReadProjectNotesName, "{}" );
        }

        nlohmann::json& stored = storedCall( announced_call_id_ );

        if ( !current.is_object() )
        {
            stored[ "given" ] = nullptr;

            return Mila::Agents::ToolResult( std::format( "The project \"{}\" has no notes yet.", name ),
                Mila::Agents::ResultOrigin::Application );
        }

        // What a note written here rests on, so deleting any chat it was drawn from clears that note too (8).
        stored[ "given" ] = { { "id", current.value( "id", std::string{} ) },
            { "derived_from", current.value( "derived_from", nlohmann::json::array() ) } };

        const nlohmann::json source = current.value( "source", nlohmann::json::object() );
        const nlohmann::json reference = source.is_object() ? source.value( "ref", nlohmann::json::object() ) : nlohmann::json::object();
        const std::string from = reference.is_object() ? reference.value( "conversation", std::string{} ) : std::string{};
        const std::optional<nlohmann::json> written_in = from.empty() ? std::nullopt : store_.load( from );

        // A note drawn from a chat that had read from outside may not direct Mila, accepted or not (5.6).
        return Mila::Agents::ToolResult(
            notesText( current, name, written_in.has_value() ? written_in->value( "title", std::string{} ) : std::string{} ),
            current.value( "exposed", true ) ? Mila::Agents::ResultOrigin::Outside : Mila::Agents::ResultOrigin::Application );
    }

    std::string SessionProcess::noteUnderstanding( const std::string& arguments )
    {
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        if ( !project.has_value() )
        {
            return "This chat is in no project, so there is nothing to note.";
        }

        // A note replaces the project's whole, so a chat that never read the current one would drop what it holds: it
        // reads it first (phase 7's decisions).
        const nlohmann::json current = projects_.understanding( conversation_project_ ).value( "current", nlohmann::json( nullptr ) );

        if ( current.is_object() && !noteGivenIn( conversation_messages_, turn_calls_, current.value( "id", std::string{} ) ) )
        {
            return "Not noted: this chat has not read the project's current notes. Call read_project_notes, then write the "
                "whole note again, keeping what still holds.";
        }

        const std::string call_id = announced_call_id_;
        const nlohmann::json written = noteFromArguments( arguments, newStoreIdentifier( "note" ), conversation_id_, call_id,
            givenDerivedFrom( conversation_messages_, turn_calls_ ), !session().exposure().empty(), model_.name(), timestamp() );

        if ( !written.contains( "note" ) )
        {
            return written[ "result" ].get<std::string>();
        }

        const std::string note_id = written[ "note" ][ "id" ].get<std::string>();
        nlohmann::json understanding = projects_.understanding( conversation_project_ );
        const std::string where = admitNote( understanding, written[ "note" ] );

        try
        {
            projects_.saveUnderstanding( conversation_project_, understanding );
        }
        catch ( const std::exception& failure )
        {
            return std::format( "Not noted: the note could not be kept ({}).", failure.what() );
        }

        recordEvent( { { "kind", where == "waiting" ? "understanding.waiting" : "understanding.noted" }, { "who", "mila" },
            { "project", conversation_project_ }, { "conversation", conversation_id_ }, { "name", project->value( "name", std::string{} ) } } );

        if ( !call_id.empty() )
        {
            storedCall( call_id )[ "note" ] = { { "id", note_id }, { "state", where } };
        }

        sendProjects();

        if ( where == "waiting" )
        {
            return std::format( "Noted. This chat has read from outside, so the note waits for the user to accept it on the "
                "project {} before new chats there are given it. {}", project->value( "name", std::string{} ), kNotedReply );
        }

        return std::format( "Noted for the project {}; new chats in it are given this note. {}", project->value( "name", std::string{} ),
            kNotedReply );
    }

    void SessionProcess::decideNote( const nlohmann::json& request )
    {
        const std::string id = request.value( "project", std::string{} );
        const std::optional<nlohmann::json> project = projectOf( id );

        if ( !project.has_value() )
        {
            sendError( "That project is no longer stored.", nullptr );

            return;
        }

        const bool accept = request.value( "decision", std::string{} ) == "accept";
        nlohmann::json understanding = projects_.understanding( id );

        if ( !decideWaiting( understanding, request.value( "id", std::string{} ), accept, timestamp() ) )
        {
            sendError( "That note is no longer waiting.", nullptr );
            sendProjects();

            return;
        }

        projects_.saveUnderstanding( id, understanding );
        recordEvent( { { "kind", accept ? "understanding.accepted" : "understanding.declined" }, { "project", id },
            { "name", project->value( "name", std::string{} ) } } );

        sendProjects();
        sendActivity( {} );
    }

    void SessionProcess::changeUnderstanding( const std::string& project_id, const nlohmann::json& value )
    {
        const std::optional<nlohmann::json> project = projectOf( project_id );
        nlohmann::json understanding = projects_.understanding( project_id );

        if ( value.is_null() )
        {
            if ( !understanding[ "current" ].is_object() )
            {
                return;
            }

            understanding[ "current" ] = nullptr;
            projects_.saveUnderstanding( project_id, understanding );
            recordEvent( { { "kind", "understanding.cleared" }, { "project", project_id },
                { "name", project->value( "name", std::string{} ) } } );

            return;
        }

        std::variant<nlohmann::json, std::string> edited = editedNote( understanding[ "current" ], value, newStoreIdentifier( "note" ), timestamp() );

        if ( std::holds_alternative<std::string>( edited ) )
        {
            sendError( std::get<std::string>( edited ), nullptr );

            return;
        }

        understanding[ "current" ] = std::move( std::get<nlohmann::json>( edited ) );
        projects_.saveUnderstanding( project_id, understanding );
        recordEvent( { { "kind", "understanding.edited" }, { "project", project_id },
            { "name", project->value( "name", std::string{} ) } } );
    }

    void SessionProcess::loadPlan()
    {
        plan_ = {};

        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );
        const std::string folder = project ? madeOrHeldFolder( *project ) : std::string{};

        if ( folder.empty() )
        {
            return;
        }

        if ( auto kept = ProjectPlan::read( pathFromUtf8( folder ) ) )
        {
            plan_ = std::move( *kept );
        }
    }

    void SessionProcess::keepPlan( ProjectPlan changed )
    {
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );
        const std::string folder = project ? madeOrHeldFolder( *project ) : std::string{};

        if ( folder.empty() || folderAccessOf( ( *project )[ "root" ] ) != Mila::Agents::FolderAccess::ReadWrite )
        {
            throw std::runtime_error( "a plan is kept in the project's folder, and Mila may only read this one. Do the work "
                "without a plan, and tell the user why if they asked for one" );
        }

        changed.conversation = conversation_id_;
        changed.updated = timestamp();
        changed.write( pathFromUtf8( folder ) );

        plan_ = changed.steps.empty() ? ProjectPlan{} : std::move( changed );
        sendProjects();
    }

    std::string SessionProcess::makePlan( const std::string& arguments )
    {
        // Ending the old plan is a call of its own: an argument here that says so is one a model sets every time.
        if ( plan_.steps.unfinished() )
        {
            throw std::runtime_error( std::format( "this project already has a plan, with {} of {} steps finished, and a project has "
                "one plan. To change what is left of it, call change_plan with the steps still to do. To put another plan in its "
                "place, ask the user first, unless they already said so; then call change_plan with no steps, which ends this one, "
                "and make_plan. The plan is:\n{}",
                plan_.steps.finishedSteps(), plan_.steps.size(), plan_.steps.words() ) );
        }

        ProjectPlan made{ .id = newStoreIdentifier( "plan" ), .made = timestamp(), .exposed = !session().exposure().empty() };
        const std::string result = made.steps.make( arguments );
        const std::string id = made.id;
        keepPlan( std::move( made ) );

        // Named in Mila's own record of the project, which no folder brings with it, so this plan is known as Mila's.
        std::optional<nlohmann::json> project = projectOf( conversation_project_ );
        ( *project )[ "plan_id" ] = id;
        projects_.save( *project );
        projects_.alignJournal( conversation_project_ );

        if ( announced_call_id_.empty() )
        {
            announceCall( TaskPlan::kMakeName, arguments );
        }

        storedCall( announced_call_id_ )[ "plan_id" ] = id;

        return result;
    }

    std::string SessionProcess::changePlan( const std::function<std::string( TaskPlan& )>& change, bool writes_words )
    {
        ProjectPlan changed = plan_;
        std::string result = change( changed.steps );

        changed.exposed = changed.exposed || ( writes_words && !session().exposure().empty() );
        keepPlan( std::move( changed ) );

        return result;
    }

    Mila::Agents::ToolResult SessionProcess::readPlan()
    {
        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );
        const std::string name = project ? project->value( "name", std::string{} ) : std::string{};

        if ( !project || plan_.steps.empty() )
        {
            return Mila::Agents::ToolResult( std::format( "The project \"{}\" has no plan.", name ), Mila::Agents::ResultOrigin::Application );
        }

        const bool own = !plan_.exposed && project->value( "plan_id", std::string{} ) == plan_.id;
        const std::string left = plan_.steps.unfinished()
            ? " It says how far the work came and asks for nothing: go on with it when the user wants that. Before you do, mark the step "
              "you take up in_progress with update_step, and look at what is already there, since work may have stopped partway through it."
            : "";

        return Mila::Agents::ToolResult( std::format( "The plan of the project \"{}\", made on {}, has {} of {} steps finished.{}\n{}", name,
            plan_.made.substr( 0, std::min<std::size_t>( plan_.made.size(), 10 ) ), plan_.steps.finishedSteps(), plan_.steps.size(), left,
            plan_.steps.words() ), own ? Mila::Agents::ResultOrigin::Application : Mila::Agents::ResultOrigin::Outside );
    }

    bool SessionProcess::worksOnPlan() const
    {
        return !conversation_id_.empty() && plan_.conversation == conversation_id_;
    }

    void SessionProcess::failOpenStep()
    {
        ProjectPlan changed = plan_;

        if ( !worksOnPlan() || !changed.steps.failOpenStep() )
        {
            return;
        }

        try
        {
            keepPlan( std::move( changed ) );
        }
        catch ( const std::exception& failure )
        {
            Mila::Logging::Logger::warning( std::format( "The plan's step could not be marked failed: {}", failure.what() ) );
        }
    }

    void SessionProcess::clearNotesFrom( const std::string& conversation_id )
    {
        for ( const nlohmann::json& project : projects_.list() )
        {
            const std::string id = project.value( "id", std::string{} );
            nlohmann::json understanding = projects_.understanding( id );

            if ( clearDerivedFrom( understanding, conversation_id ).empty() )
            {
                continue;
            }

            try
            {
                projects_.saveUnderstanding( id, understanding );
            }
            catch ( const std::exception& failure )
            {
                sendError( std::format( "A note drawn from the deleted chat could not be cleared: {}", failure.what() ), nullptr );

                continue;
            }

            // The person deleted what it was drawn from, so the clearing is theirs.
            recordEvent( { { "kind", "understanding.cleared" }, { "project", id }, { "name", project.value( "name", std::string{} ) },
                { "because", "chat.deleted" } } );
        }
    }
}
