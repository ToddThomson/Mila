/**
 * @file SessionProcess.cpp
 * @brief The process's life and its protocol: construction, the reading thread, dispatch and writing.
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
import Assistant.StoredContent;
import Assistant.StoreFile;
import Assistant.SuggestedInstructions;
import Assistant.TaskPlan;
import Assistant.Understanding;
import Assistant.WebSearch;
import Assistant.WorkspaceTools;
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

    SessionProcess::SessionProcess( Settings settings, SettingsFile settings_file, std::vector<std::string> problems,
        std::expected<MilaLicense, std::string> license, Mila::Deployment::AllowedDevices devices,
        std::filesystem::path workspace_directory, std::optional<std::filesystem::path> projects_folder,
        std::filesystem::path prompt_directory, std::ostream& protocol_out )
        : settings_( std::move( settings ) ), settings_file_( std::move( settings_file ) ),
          settings_problems_( std::move( problems ) ), license_( std::move( license ) ), devices_( std::move( devices ) ),
          store_( chatsFolder( workspace_directory ) ), chat_pictures_( chatsFolder( workspace_directory ) ), projects_( projectsFolder( workspace_directory ) ),
          person_record_( workspace_directory / "person.json" ), commands_( commandsFolder( workspace_directory ) ), activity_( activityFile( workspace_directory ) ),
          projects_folder_( std::move( projects_folder ) ), prompts_( std::move( prompt_directory ) ), out_( protocol_out ),
          search_key_file_( workspace_directory / "search.json" )
    {
        session().onAsk( [this]( const Mila::Agents::ToolQuestion& question ) { return askAboutCall( question ); } );
        session().withSampling( settings_.sampling );
        useDetail( settings_.detail );

        attachment_worker_ = std::jthread( [this]
            {
                while ( const std::optional<nlohmann::json> request = attachment_queue_.pop() )
                {
                    if ( request->value( "type", std::string{} ) == "attachment.add" )
                    {
                        addAttachment( *request );
                    }
                    else
                    {
                        attached_pictures_.remove( request->value( "attachment_id", std::string{} ) );
                    }
                }
            } );

        // What an older setup kept about the person and what they wanted help with joins the record as said, once, and
        // leaves the settings, so no chat is given it as a fixed line again (AssistantPersonRecord.md 6).
        if ( !settings_.person_about.empty() || !settings_.person_uses.empty() )
        {
            try
            {
                const nlohmann::json from = { { "source", "setup" } };

                if ( !settings_.person_about.empty() )
                    person_record_.add( settings_.person_about, "said", from, "person" );

                if ( !settings_.person_uses.empty() )
                    person_record_.add( "Would like help with: " + settings_.person_uses, "said", from, "person" );

                settings_.person_about.clear();
                settings_.person_uses.clear();
                settings_file_.write( settings_ );
            }
            catch ( const std::exception& failure )
            {
                // Left in the settings, it is moved at the next launch; nothing the person said is lost.
                settings_problems_.push_back( std::format( "What you told Mila about yourself could not be moved yet: {}",
                    failure.what() ) );
            }
        }

        // What chats left in the record before entries could wait is sorted once (AssistantPersonRecord.md 3.1).
        try
        {
            person_record_.sortEarlier( [this]( const nlohmann::json& entry )
                {
                    const nlohmann::json from = entry.value( "from", nlohmann::json::object() );
                    const std::string chat = from.is_object() ? from.value( "conversation", std::string{} ) : std::string{};

                    return isFromThePersonAlone( entry, chat.empty() ? std::nullopt : store_.load( chat ) );
                } );
        }
        catch ( const std::exception& failure )
        {
            settings_problems_.push_back( std::format( "What Mila knows about you could not be checked: {}", failure.what() ) );
        }

        // The notes kept before a project had two are sorted once (AssistantWhatTheModelIsTold.md 5.1).
        for ( const nlohmann::json& project : projects_.list() )
        {
            const std::string id = project.value( "id", std::string{} );
            nlohmann::json understanding = projects_.understanding( id );

            if ( !sortEarlierNotes( understanding, [this]( const std::string& chat )
                {
                    return !chat.empty() && isFromThePersonAlone( nlohmann::json::object(), store_.load( chat ) );
                } ) )
            {
                continue;
            }

            try
            {
                projects_.saveUnderstanding( id, understanding );
            }
            catch ( const std::exception& failure )
            {
                settings_problems_.push_back( std::format( "What Mila noted of the project {} could not be checked: {}",
                    project.value( "name", std::string{} ), failure.what() ) );
            }
        }

        // While the person has given none, their own Git configuration's (MilaAssistant.md 3.7).
        if ( settings_.commit_name.empty() && settings_.commit_email.empty() )
        {
            std::tie( settings_.commit_name, settings_.commit_email ) = ProgramSetup::gitIdentity();
        }

        // The plan's tools and request_folder answer in Mila's own words, so they expose nothing (ToolCalling.md 3.3).
        registerTool( std::string( TaskPlan::kMakeName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return makePlan( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( TaskPlan::kUpdateName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = changePlan( [&arguments]( TaskPlan& steps ) { return steps.update( arguments ); }, false );

                // Asked for in the prompt and called in none of the HelloWorld walks (2026-11-27): the end of a plan
                // is when a project's note most needs bringing up to date.
                const bool notes = std::ranges::any_of( session().tools(), []( const Mila::Agents::Tool& tool )
                    {
                        return tool.name == WorkspaceTools::kNoteUnderstandingName;
                    } );

                if ( plan_.steps.finished() && notes )
                {
                    result += " Every step is finished. Before you say what you did, call note_understanding with what the "
                        "project now holds, what was decided and what comes next.";
                }

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( TaskPlan::kChangeName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return changePlan( [&arguments]( TaskPlan& steps ) { return steps.change( arguments ); }, true );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( TaskPlan::kReadName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return readPlan();
            }, Mila::Agents::ResultOrigin::Outside );

        useMiloTool( Mila::Agents::WebPageReader::tool() );

        // Registered once; each call reaches the folder of the conversation it belongs to, through its grant.
        for ( Mila::Agents::Tool& tool : Mila::Agents::FileTools::tools() )
        {
            useMiloTool( std::move( tool ) );
        }

        // Runs only once the person has chosen the folder, which their answer to the call carries.
        registerTool( std::string( WorkspaceTools::kRequestFolderName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return grantChosenFolder();
            }, Mila::Agents::ResultOrigin::Application );

        // open_place answers in Mila's words. A search's answer holds none from outside either, and what is opened of it says
        // per call whether it does (AssistantWhatTheModelIsTold.md 5).
        registerTool( std::string( WorkspaceTools::kOpenPlaceName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return openPlace( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        for ( const std::string_view name : { WorkspaceTools::kSearchWorkspaceName, WorkspaceTools::kReadFoundName } )
        {
            registerTool( std::string( name ), {}, [this, name]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
                {
                    return searchWorkspace( name, arguments );
                }, Mila::Agents::ResultOrigin::Outside );
        }

        // Mila asks, the person answers in words, and on their yes Mila makes or moves (AssistantInterface.md 5.4 and 6):
        // both answer in Mila's own words.
        // The workspace is told at once, as the page's own requests tell it: the project and the chat's place show while
        // the reply goes on (walk 15, 2026-11-29: the project was made and never shown).
        registerTool( std::string( WorkspaceTools::kMakeProjectName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = makeSuggestedProject( arguments );
                sendWorkspace();

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        // Mila changes the workspace as the person can in the window (AssistantWorkspaceNodes.md 5.2), and the window is
        // told at once, as for make_project.
        const auto workspaceTool = [this]( std::string_view name, std::string ( SessionProcess::*work )( const std::string& ) )
            {
                registerTool( std::string( name ), {}, [this, work]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
                    {
                        std::string result = ( this->*work )( arguments );
                        sendWorkspace();

                        return result;
                    }, Mila::Agents::ResultOrigin::Application );
            };

        workspaceTool( WorkspaceTools::kChangeProjectName, &SessionProcess::changeProjectByMila );
        workspaceTool( WorkspaceTools::kRenameChatName, &SessionProcess::renameChatByMila );
        workspaceTool( WorkspaceTools::kDeleteName, &SessionProcess::deleteByMila );

        // A note is written in Mila's own words about the store; the notes read say per call where they came from (5.6).
        registerTool( std::string( WorkspaceTools::kNoteUnderstandingName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return noteUnderstanding( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( WorkspaceTools::kReadProjectNotesName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return readProjectNotes( false );
            }, Mila::Agents::ResultOrigin::Outside );

        registerTool( std::string( WorkspaceTools::kReadMarkedNotesName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return readProjectNotes( true );
            }, Mila::Agents::ResultOrigin::Outside );

        registerTool( std::string( WorkspaceTools::kWhereAndWhenName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return whereAndWhen();
            }, Mila::Agents::ResultOrigin::Application );

        // A project's records are its files in another shape, so what they say is content from outside, as a file's is
        // (AssistantProjectApps.md 5, *How data is labelled*). Searching them is search_workspace's.
        for ( const std::string_view name : { DataTools::kListName, DataTools::kDescribeName, DataTools::kReadName } )
        {
            registerTool( std::string( name ), {}, [this, name]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
                {
                    return answerDataTool( name, arguments );
                }, Mila::Agents::ResultOrigin::Outside );
        }

        // The app is a file of the project's that only this tool writes (AssistantProjectApps.md 4.2, 4.6): reading it reads
        // the folder, and changing it is a write there, asked as any write in the project is.
        registerTool( std::string( AppChanges::kReadName ), Mila::Agents::ToolNeeds{ .reads_files = true },
            [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return readApp();
            }, Mila::Agents::ResultOrigin::Outside );

        registerTool( std::string( AppChanges::kChangeName ), Mila::Agents::ToolNeeds{ .writes_files = true },
            [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token stop )
            {
                return changeApp( arguments, stop );
            }, Mila::Agents::ResultOrigin::Outside );

        // The interview's own tools (AssistantOnboarding.md 4.4), offered by its prompt alone; each marks the setup's
        // steps, which are the app's, and answers in Mila's words.
        registerTool( std::string( WorkspaceTools::kRememberNameName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return rememberName( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        // Offered in every chat and the interview: a person tells Mila about themselves anywhere (AssistantPersonRecord.md 3).
        registerTool( std::string( WorkspaceTools::kRememberAboutUserName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return rememberAboutUser( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( WorkspaceTools::kSkipQuestionName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return skipQuestion( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        // A key kept in search.json before the credential store held it moves there once, and the file goes. Refused,
        // the file stays and its key is still used, so the person's key is never lost.
        if ( const std::optional<std::string> kept_in_file = search_key_file_.read() )
        {
            try
            {
                search_key_store_.write( *kept_in_file );
                search_key_file_.remove();
            }
            catch ( const std::runtime_error& refused )
            {
                Mila::Logging::Logger::info( std::format( "The search key stays in search.json: {}", refused.what() ) );
            }
        }

        std::optional<std::string> key = search_key_store_.read();

        if ( !key )
        {
            key = search_key_file_.read();
        }

        if ( key )
        {
            useSearchKey( *key );
        }

        if ( settings_.run_commands )
        {
            useCommands();
        }
    }

    int SessionProcess::run( std::istream& requests )
    {
        std::jthread reader( [this, &requests] { readRequests( requests ); } );

        for ( const std::string& problem : settings_problems_ )
        {
            sendError( problem, nullptr );
        }

        alignJournals();
        sortEarlierInstructions();
        useChat( {} );

        const std::string current_version = Mila::getAPIVersion().toString();

        // A person who went through the panes and stopped before the interview ended returns to its chat once Mila is
        // ready, not to the panes (AssistantOnboarding.md 4.4).
        panes_done_ = onboardingPanesGoneThrough( settings_, current_version );

        // The model hub is listed and the model for this computer picked at once, so *Getting Mila Ready* can say how
        // much space it needs; it downloads only once the person has agreed, and an agreed download goes on from where a
        // quit left it (AssistantOnboarding.md 4.3, round 9).
        if ( onboardingDue() )
        {
            startOnboarding( settings_.download_agreed && licenseAccepted() );
        }

        // A version with nothing new to say, or a person who had Mila before versions were kept, has nothing to go
        // through: it counts as gone through, so the next update's What's New shows.
        if ( settings_.last_version != current_version && !onboardingDue() && whatsNew().empty() )
        {
            settings_.last_version = current_version;
            saveSettings();
        }

        while ( const std::optional<nlohmann::json> request = queue_.pop() )
        {
            try
            {
                handle( *request );
            }
            catch ( const std::exception& failure )
            {
                // A request that fails says so and leaves the session answering the next.
                work_ = Work::None;
                busy_ = false;
                sendError( std::format( "Something went wrong: {}", failure.what() ), nullptr );
                sendState();
            }
        }

        return 0;
    }

    Mila::Agents::Session& SessionProcess::session() noexcept
    {
        return model_.session();
    }

    const Mila::Agents::Session& SessionProcess::session() const noexcept
    {
        return model_.session();
    }

    void SessionProcess::readRequests( std::istream& requests )
    {
        std::string line;

        while ( std::getline( requests, line ) )
        {
            if ( !line.empty() && line.back() == '\r' )
            {
                line.pop_back();
            }

            if ( line.empty() )
            {
                continue;
            }

            nlohmann::json request;

            try
            {
                request = nlohmann::json::parse( line );
            }
            catch ( const nlohmann::json::parse_error& )
            {
                std::cerr << "Ignored a request line that is not JSON.\n";
                continue;
            }

            if ( !request.is_object() || !request.contains( "type" ) || !request[ "type" ].is_string() )
            {
                std::cerr << "Ignored a request with no type.\n";
                continue;
            }

            const std::string type = request[ "type" ].get<std::string>();

            // The session's own threads hand work to it as internal requests; the page sends none.
            if ( type.starts_with( kInternalPrefix ) )
            {
                std::cerr << "Ignored an internal request from the page.\n";
                continue;
            }

            if ( type == "turn.stop" )
            {
                stopReply();
            }
            else if ( type == "model.install_stop" )
            {
                // Here rather than in the queue, since the session's thread is inside the install it stops. The
                // person's Cancel: what arrived is deleted.
                if ( installing_.load() )
                {
                    install_discard_asked_ = true;
                    install_stop_asked_ = true;
                }
            }
            else if ( type == "app.active" )
            {
                // Here rather than in the queue, so that a reply being written does not delay it.
                memory_holder_.activate();
            }
            else if ( type == "app.background" )
            {
                memory_holder_.deactivate();
            }
            else if ( type == "turn.tool_decision" )
            {
                decideToolCall( request );
            }
            else if ( explorer_.handle( request ) )
            {
                // The explorer's requests read and change the disk alone, so they are answered here, while a reply runs.
            }
            else if ( program_runner_.handle( request ) )
            {
                // A program, asked about or started in a window of its own, never waits on a reply either.
            }
            else if ( window_runs_.handle( request ) )
            {
                // The person's End on a program beside Mila, which a reply may be waiting on.
            }
            else if ( git_status_.handle( request ) )
            {
                // Queued for the reader's own thread: git's time is spent on neither this thread nor a reply.
            }
            else if ( record_maker_.handle( request ) )
            {
                // A project's app and its records, on the record maker's own thread.
            }
            else if ( data_tools_.handle( request ) )
            {
                // An app's call on the project's data reads a few records, so it is answered here, while a reply runs.
            }
            else if ( app_changes_.handle( request ) )
            {
                // The page's kit, and its check of a new version of an app, which a reply is waiting on.
            }
            else if ( type == "conversation.view" || type == "conversation.open" )
            {
                // An earlier chat opens to be read, at once, even while a reply is under way: the person has one
                // conversation, and an earlier stretch of it is never written in again (AssistantMasterSession.md 7).
                viewConversation( request.value( "id", std::string{} ) );
            }
            else if ( type == "creation.open" )
            {
                // Reads the stored conversations and the disk alone, never the reply being written, so a file Mila made
                // opens at once rather than when the reply ends (2026-12-01: the file viewer showed only
                // *Reading...*). The store keeps its reads and the reply's saves apart.
                openCreation( request );
            }
            else if ( type == "attachment.add" )
            {
                attachment_queue_.push( std::move( request ) );
            }
            else if ( type == "attachment.remove" )
            {
                // In the same line as adding it, so one taken out while it is opened goes too.
                attachment_queue_.push( std::move( request ) );
            }
            else if ( type == "turn.send" )
            {
                std::unique_lock<std::mutex> starting( reply_start_mutex_ );

                if ( busy_.exchange( true ) )
                {
                    // A reply Mila began on its own gives way to the person, who is answered next, never refused
                    // (2026-12-19: the conversation with the master is realtime).
                    if ( !own_reply_ )
                    {
                        starting.unlock();
                        sendError( "A reply is still being written. Stop it first, or wait for it to finish.", "turn" );
                        continue;
                    }

                    own_reply_ = false;
                    starting.unlock();
                    stopReply();
                }

                stop_asked_ = false;
                queue_.push( std::move( request ) );
            }
            else
            {
                queue_.push( std::move( request ) );
            }
        }

        // The window closing ends input: a reply stops, and so does an install, keeping what arrived for the next install
        // to continue from and letting go of the store's lock, so the process can end on its own.
        queue_.close();
        attachment_queue_.close();
        stopReply();

        if ( installing_.load() )
        {
            install_stop_asked_ = true;
        }
    }

    void SessionProcess::stopReply()
    {
        std::lock_guard<std::mutex> lock( approval_mutex_ );

        stop_asked_ = true;

        {
            std::lock_guard<std::mutex> stopping( stop_mutex_ );
            stop_.request_stop();
        }

        // The agent reads the stop before it runs the call, so this answer is never acted on.
        if ( approval_.has_value() )
        {
            approval_->answer.set_value( ToolAnswer::Deny );
            approval_.reset();
        }
    }

    void SessionProcess::decideToolCall( const nlohmann::json& request )
    {
        const std::string turn_id = request.value( "turn_id", std::string{} );
        const std::string call_id = request.value( "call_id", std::string{} );
        const std::string decision = request.value( "decision", std::string{} );

        std::optional<ToolAnswer> parsed;

        if ( decision == "allow_once" )
        {
            parsed = ToolAnswer::Once;
        }
        else if ( decision == "allow_conversation" )
        {
            parsed = ToolAnswer::ForConversation;
        }
        else if ( decision == "deny" )
        {
            parsed = ToolAnswer::Deny;
        }

        std::lock_guard<std::mutex> lock( approval_mutex_ );

        if ( !parsed.has_value() || !approval_.has_value()
            || approval_->turn_id != turn_id || approval_->call_id != call_id
            || ( *parsed == ToolAnswer::ForConversation && !approval_->conversation_offered ) )
        {
            std::cerr << "Ignored a tool decision for a call that is not waiting.\n";

            return;
        }

        if ( !approval_->places.empty() && *parsed != ToolAnswer::Deny )
        {
            // Only one of the places the person was shown, named by its view and id.
            const nlohmann::json named = request.value( "place", nlohmann::json( nullptr ) );
            const auto offered = std::ranges::find_if( approval_->places, [&named]( const nlohmann::json& place )
                {
                    return named.is_object() && named.value( "view", nlohmann::json( nullptr ) ) == place[ "view" ]
                        && named.value( "id", nlohmann::json( nullptr ) ) == place[ "id" ];
                } );

            if ( offered == approval_->places.end() )
            {
                std::cerr << "Ignored a place's answer that names none of the places offered.\n";

                return;
            }

            chosen_place_ = *offered;
        }

        if ( approval_->folder_asked && *parsed != ToolAnswer::Deny )
        {
            const std::string folder = request.contains( "folder" ) && request[ "folder" ].is_string()
                ? request[ "folder" ].get<std::string>() : std::string{};

            if ( folder.empty() )
            {
                std::cerr << "Ignored a folder request's answer that names no folder.\n";

                return;
            }

            chosen_folder_ = folder;
        }

        approval_->answer.set_value( *parsed );
        approval_.reset();
    }

    void SessionProcess::handle( const nlohmann::json& request )
    {
        const std::string type = request[ "type" ].get<std::string>();

        if ( type == "ready" )
        {
            // The remembered model opens once the page has what it shows first: loaded before, it held the window empty
            // for the whole load (walk 26, 2026-11-30: about six seconds passed between the window's frame and
            // the Workspace showing). The first state already says it is loading, so the page never asks for a model it
            // is about to have. A page loaded again sends `ready` again, and the model is not opened twice.
            const bool opening = !ready_answered_ && !settings_.model.empty() && licenseAccepted() && !model_.resident()
                && !onboarding_working_.load();

            ready_answered_ = true;

            if ( opening )
            {
                loading_ = settings_.model;
            }

            // The window serves a chat's pictures to the page from here (Messages.md 8.4). It keeps this from the page.
            send( "chats.folder", { { "location", utf8Of( store_.directory() ) } } );
            sendLicense();
            sendState();
            sendProjects();
            sendConversations();
            sendActivity( {} );
            sendModels( false );

            if ( opening )
            {
                openRemembered();
                loading_.clear();
                sendState();
            }
        }
        else if ( type == "license.accept" )
        {
            acceptLicense( request.value( "sha256", std::string{} ) );
        }
        else if ( type == "turn.send" )
        {
            respond( request );
        }
        else if ( type == "conversation.new" )
        {
            newConversation( request );
        }
        else if ( type == "project.new" )
        {
            newProject( request );
        }
        else if ( type == "project.update" )
        {
            updateProject( request );
        }
        else if ( type == "project.delete" )
        {
            deleteProject( request );
        }
        else if ( type == "project.undo" )
        {
            undoProject( request );
        }
        else if ( type == "instructions.decide" )
        {
            decideInstructions( request );
        }
        else if ( type == "person.add" )
        {
            addAboutPerson( request );
        }
        else if ( type == "person.keep" )
        {
            keepAboutPerson( request );
        }
        else if ( type == "person.forget" )
        {
            forgetAboutPerson( request );
        }
        else if ( type == "activity.open" )
        {
            const nlohmann::json before = request.value( "before", nlohmann::json( nullptr ) );
            sendActivity( before.is_string() ? before.get<std::string>() : std::string{} );
        }
        else if ( type == "conversation.rename" )
        {
            renameConversation( request.value( "id", std::string{} ), request.value( "title", std::string{} ) );
        }
        else if ( type == "conversation.delete" )
        {
            // What was remembered from the chat and the person chose not to keep goes with it (AssistantPersonRecord.md 3.1).
            for ( const nlohmann::json& entry : request.value( "forget", nlohmann::json::array() ) )
            {
                if ( entry.is_string() )
                {
                    forgetRemembered( entry.get<std::string>() );
                }
            }

            deleteConversation( request.value( "id", std::string{} ) );
            sendState();
        }
        else if ( type == "onboarding.download" )
        {
            agreeToDownload();
        }
        else if ( type == "onboarding.panes_done" )
        {
            panesDone();
        }
        else if ( type == kOnboardingListed )
        {
            onboardingListed( request );
        }
        else if ( type == kOnboardingInstalled )
        {
            onboardingInstalled( request );
        }
        else if ( type == kProgramClosed )
        {
            programClosed( request );
        }
        else if ( type == kFileChanged )
        {
            if ( const std::optional<nlohmann::json> project = projectOf( request.value( "project", std::string{} ) ) )
            {
                recordEvent( { { "kind", request.value( "made", false ) ? "file.made" : "file.renamed" }, { "project", project->value( "id", std::string{} ) },
                    { "name", project->value( "name", std::string{} ) }, { "file", request.value( "name", std::string{} ) } } );
                sendActivity( {} );
            }
        }
        else if ( type == "models.refresh" )
        {
            // The setup's Try again asks for the model for this computer again, the list and then its download.
            if ( request.value( "online", false ) && onboardingDue() && !model_.resident() && !onboarding_working_.load() )
            {
                startOnboarding( settings_.download_agreed && licenseAccepted() );
            }
            else
            {
                sendModels( request.value( "online", false ) );
            }
        }
        else if ( type == "model.load" )
        {
            loadModel( request );
        }
        else if ( type == "model.install" )
        {
            installModel( request.value( "name", std::string{} ) );
        }
        else if ( type == "model.remove" )
        {
            removeModel( request.value( "name", std::string{} ) );
        }
        else if ( type == "settings.set" )
        {
            work_ = Work::Settings;
            changeSetting( request );
            work_ = Work::None;
            sendState();
        }
        else if ( type == "reach.remove" )
        {
            removeReach( request );
        }
        else if ( type == "conversation.link_opened" )
        {
            recordLinkOpened( request.value( "url", std::string{} ) );
        }
        else if ( type == "link.open" )
        {
            // A link is the window's.
        }
        else
        {
            std::cerr << std::format( "Ignored a request of type {}.\n", type );
        }
    }


    void SessionProcess::sendError( std::string_view text, nlohmann::ordered_json during )
    {
        send( "error", { { "text", text }, { "during", std::move( during ) } } );
    }

    void SessionProcess::send( std::string_view type, nlohmann::ordered_json fields )
    {
        nlohmann::ordered_json message = { { "v", 1 }, { "type", type } };

        for ( auto field = fields.begin(); field != fields.end(); ++field )
        {
            message[ field.key() ] = std::move( field.value() );
        }

        const std::string line = message.dump( -1, ' ', false, nlohmann::ordered_json::error_handler_t::replace );

        std::lock_guard<std::mutex> lock( output_mutex_ );
        out_ << line << '\n' << std::flush;
    }

    nlohmann::ordered_json SessionProcess::workName() const
    {
        switch ( work_ )
        {
            case Work::Turn:     return "turn";
            case Work::Load:     return "load";
            case Work::Install:  return "install";
            case Work::Settings: return "settings";
            case Work::None:     break;
        }

        return nullptr;
    }

    std::string_view SessionProcess::loadTask() const
    {
        return work_ == Work::Settings ? "rebuild" : "load";
    }

    std::string_view SessionProcess::finishName( GenerateStatus status )
    {
        switch ( status )
        {
            case GenerateStatus::Success:             return "stop";
            case GenerateStatus::MaxNewTokensReached: return "length";
            case GenerateStatus::ContextOverflow:     return "context";
            case GenerateStatus::ClientCancelled:     return "cancelled";
        }

        return "error";
    }

    std::string_view SessionProcess::answerName( ToolAnswer answer )
    {
        switch ( answer )
        {
            case ToolAnswer::Once:            return "allow_once";
            case ToolAnswer::ForConversation: return "allow_conversation";
            case ToolAnswer::Deny:            break;
        }

        return "deny";
    }

    std::string SessionProcess::timestamp()
    {
        const auto now = std::chrono::floor<std::chrono::milliseconds>( std::chrono::system_clock::now() );

        return std::format( "{:%FT%TZ}", now );
    }

    std::string_view SessionProcess::roleName( Role role )
    {
        switch ( role )
        {
            case Role::System:    return "system";
            case Role::User:      return "user";
            case Role::Assistant: return "assistant";
            case Role::Tool:      return "tool";
        }

        return "user";
    }

    nlohmann::json SessionProcess::turnToJson( const Turn& turn )
    {
        nlohmann::json calls = nlohmann::json::array();

        for ( const ToolCall& call : turn.tool_calls )
        {
            calls.push_back( { { "name", call.name }, { "arguments", call.arguments } } );
        }

        return { { "role", roleName( turn.role ) },
            { "content", contentToJson( turn.content, turn.role, conversation_id_, chat_pictures_ ) }, { "tool_calls", std::move( calls ) },
            { "tool_name", turn.tool_name }, { "reasoning", turn.reasoning } };
    }

    Turn SessionProcess::turnFromJson( const nlohmann::json& stored, const std::string& chat ) const
    {
        const std::string role = stored.value( "role", std::string{} );

        Turn turn;
        turn.role = role == "assistant" ? Role::Assistant
            : role == "tool" ? Role::Tool
            : role == "system" ? Role::System
            : Role::User;
        turn.content = contentFromJson( stored.value( "content", nlohmann::json( std::string{} ) ), turn.role, chat, chat_pictures_ );
        turn.tool_name = stored.value( "tool_name", std::string{} );
        turn.reasoning = stored.value( "reasoning", std::string{} );

        for ( const nlohmann::json& call : stored.value( "tool_calls", nlohmann::json::array() ) )
        {
            turn.tool_calls.push_back( { call.value( "name", std::string{} ), call.value( "arguments", std::string{} ) } );
        }

        return turn;
    }
}
