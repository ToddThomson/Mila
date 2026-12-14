/**
 * @file SessionProcess.cpp
 * @brief The bodies of SessionProcess's members; the interface is Assistant.SessionProcess.ixx.
 */

module Assistant.SessionProcess;

import std;
import nlohmann.json;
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

    namespace
    {
        // A call always gets a round after it, so a model that wrote its reply before noting wrote it twice (the
        // HelloWorld walk, 2026-11-27).
        constexpr std::string_view kNotedReply = "Now write your reply, once; if you already wrote it this turn, end here.";

        /// The text without the white space around it.
        std::string trimmed( std::string_view text )
        {
            const auto first = text.find_first_not_of( " \t\r\n" );

            if ( first == std::string_view::npos )
            {
                return {};
            }

            const auto last = text.find_last_not_of( " \t\r\n" );

            return std::string( text.substr( first, last - first + 1 ) );
        }

        /// A workspace tool's text argument, or empty when the call gave none.
        std::string argumentText( const nlohmann::json& parsed, const char* key )
        {
            return parsed.is_object() && parsed.contains( key ) && parsed[ key ].is_string() ? parsed[ key ].get<std::string>() : std::string{};
        }

        /// Whether a workspace tool's words name the conversation the call is made in.
        bool namesThisChat( std::string_view words )
        {
            std::string lower = trimmed( words );

            std::ranges::transform( lower, lower.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

            return lower == "this chat" || lower == "this conversation" || lower == "this session";
        }

        // The most of the name Mila calls the person that every prompt carries.
        constexpr std::size_t kMostNameCharacters = 80;

        // The most of a commit's name or email Mila keeps: far past any real one, short enough to show in Settings.
        constexpr std::size_t kMostCommitCharacters = 200;

        /// A value as a quoted Git configuration value, so a quote or backslash in a name stays the name's.
        std::string gitConfigValue( std::string_view value )
        {
            std::string quoted = "\"";

            for ( const char character : value )
            {
                if ( character == '"' || character == '\\' )
                {
                    quoted += '\\';
                }

                quoted += character;
            }

            return quoted + "\"";
        }

        /**
         * @brief The person's commit name and email, and nothing else of their Git settings, as the configuration of a
         *        command's home, so a commit made there is theirs (ContainedPrograms.md 5); none when they gave neither,
         *        and git then says it does not know who they are.
         */
        void writeCommitIdentity( const std::filesystem::path& home, const Settings& settings )
        {
            const std::filesystem::path config = home / "Home" / ".gitconfig";
            std::error_code error;

            if ( settings.commit_name.empty() && settings.commit_email.empty() )
            {
                std::filesystem::remove( config, error );

                return;
            }

            std::filesystem::create_directories( config.parent_path(), error );
            std::ofstream stream( config, std::ios::binary | std::ios::trunc );
            stream << "[user]\n";

            if ( !settings.commit_name.empty() )
                stream << "\tname = " << gitConfigValue( settings.commit_name ) << "\n";

            if ( !settings.commit_email.empty() )
                stream << "\temail = " << gitConfigValue( settings.commit_email ) << "\n";
        }

        // A chat's name as the list shows it whole at the sidebar's usual width (AssistantInterface.md 4.7).
        constexpr std::size_t kMostChatNameCharacters = 60;

        /// A name the model gave a chat: its first line, without the quotes or full stop a model may put around it.
        std::string chatName( std::string_view text )
        {
            std::string name = trimmed( text.substr( 0, text.find( '\n' ) ) );

            while ( name.size() >= 2 && ( ( name.front() == '"' && name.back() == '"' ) || ( name.front() == '\'' && name.back() == '\'' ) ) )
            {
                name = trimmed( std::string_view( name ).substr( 1, name.size() - 2 ) );
            }

            while ( !name.empty() && name.back() == '.' )
            {
                name.pop_back();
            }

            return name;
        }

        /// A project's folder entry's access: `read_write` is *Read and change*, anything else reads.
        Mila::Agents::FolderAccess folderAccessOf( const nlohmann::json& folder )
        {
            return folder.is_object() && folder.value( "access", std::string{} ) == "read_write"
                ? Mila::Agents::FolderAccess::ReadWrite : Mila::Agents::FolderAccess::Read;
        }

        std::filesystem::path pathFromUtf8( const std::string& text )
        {
            return std::filesystem::path( std::u8string( text.begin(), text.end() ) );
        }

        std::string utf8Of( const std::filesystem::path& path )
        {
            const std::u8string text = path.u8string();

            return std::string( text.begin(), text.end() );
        }

        /**
         * @brief A change to a project's root as the page sent it, applied to the record: `{access}` narrows or widens
         *        it; `{path}` moves it, only while the root is the folder Mila made and nothing is in it yet, which is
         *        then removed (AssistantProjects.md 2.1).
         *
         * @return The event the change records, or nothing, with why in `problem`.
         */
        std::optional<nlohmann::json> changeRoot( nlohmann::json& project, const nlohmann::json& sent, std::string& problem )
        {
            nlohmann::json& root = project[ "root" ];

            if ( !sent.is_object() || !root.is_object() || !root.contains( "path" ) || !root[ "path" ].is_string() )
            {
                problem = "That project has no folder to change.";

                return std::nullopt;
            }

            const std::string was = root[ "path" ].get<std::string>();

            if ( sent.contains( "access" ) )
            {
                const nlohmann::json access = sent[ "access" ];

                if ( access != "read" && access != "read_write" )
                {
                    problem = "A project's folder is kept to read, or to read and change.";

                    return std::nullopt;
                }

                root[ "access" ] = access;

                return nlohmann::json{ { "kind", "project.folder_access" }, { "path", was }, { "access", access } };
            }

            const std::string path = sent.value( "path", std::string{} );
            std::error_code failed;

            if ( !root.value( "made", false ) || !std::filesystem::is_empty( pathFromUtf8( was ), failed ) )
            {
                problem = "Only the folder Mila made for a project, while it is still empty, can be changed. Move the "
                    "project's folder on disk instead.";

                return std::nullopt;
            }

            if ( path.empty() || path == was || !std::filesystem::is_directory( pathFromUtf8( path ), failed ) )
            {
                problem = "A project's folder must be a folder on this computer.";

                return std::nullopt;
            }

            // Only an empty folder is removed, so nothing anyone put there since is lost.
            std::filesystem::remove( pathFromUtf8( was ), failed );
            root = { { "path", path }, { "access", "read_write" } };

            return nlohmann::json{ { "kind", "project.folder_changed" }, { "path", path }, { "from", was } };
        }
    }

    SessionProcess::SessionProcess( Settings settings, SettingsFile settings_file, std::vector<std::string> problems,
        std::expected<MilaLicense, std::string> license, Mila::Deployment::AllowedDevices devices,
        std::filesystem::path workspace_directory, std::optional<std::filesystem::path> projects_folder,
        std::filesystem::path prompt_directory, std::ostream& protocol_out )
        : settings_( std::move( settings ) ), settings_file_( std::move( settings_file ) ),
          settings_problems_( std::move( problems ) ), license_( std::move( license ) ), devices_( std::move( devices ) ),
          store_( conversationsFolder( workspace_directory ) ), projects_( projectsFolder( workspace_directory ) ),
          person_record_( workspace_directory / "person.json" ), commands_( commandsFolder( workspace_directory ) ), activity_( activityFile( workspace_directory ) ),
          projects_folder_( std::move( projects_folder ) ), prompts_( std::move( prompt_directory ) ), out_( protocol_out ),
          search_key_file_( workspace_directory / "search.json" )
    {
        session().onAsk( [this]( const Mila::Agents::ToolQuestion& question ) { return askAboutCall( question ); } );
        session().withSampling( settings_.sampling );
        useDetail( settings_.detail );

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

        // While the person has given none, their own Git configuration's (MilaAssistant.md 3.7).
        if ( settings_.commit_name.empty() && settings_.commit_email.empty() )
        {
            std::tie( settings_.commit_name, settings_.commit_email ) = ProgramSetup::gitIdentity();
        }

        // A plan's change is shown at once, while the reply that made it is still running.
        // The plan's tools and request_folder answer in Mila's own words, so they expose nothing (ToolCalling.md 3.3).
        registerTool( std::string( TaskPlan::kMakeName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = plan_.make( arguments );
                sendState();

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( TaskPlan::kUpdateName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = plan_.update( arguments );
                sendState();

                // Asked for in the prompt and called in none of Todd's HelloWorld walks (2026-11-27): the end of a plan
                // is when a project's note most needs bringing up to date.
                const bool notes = std::ranges::any_of( session().tools(), []( const Mila::Agents::Tool& tool )
                    {
                        return tool.name == kNoteUnderstandingName;
                    } );

                if ( plan_.finished() && notes )
                {
                    result += " Every step is finished. Before you say what you did, call note_understanding with what the "
                        "project now holds, what was decided and what comes next.";
                }

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        useMiloTool( Mila::Agents::WebPageReader::tool() );

        // Registered once; each call reaches the folder of the conversation it belongs to, through its grant.
        for ( Mila::Agents::Tool& tool : Mila::Agents::FileTools::tools() )
        {
            useMiloTool( std::move( tool ) );
        }

        // Runs only once the person has chosen the folder, which their answer to the call carries.
        registerTool( std::string( kRequestFolderName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return grantChosenFolder();
            }, Mila::Agents::ResultOrigin::Application );

        // The workspace's own records: open_place answers in Mila's words, and find_records says per call whether a
        // match came from a chat that read from outside (AssistantInterface.md 5.2 and 5.6).
        registerTool( std::string( kOpenPlaceName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return openPlace( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( kFindRecordsName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return findRecordsIn( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        // Mila asks, the person answers in words, and on their yes Mila makes or moves (AssistantInterface.md 5.4 and 6):
        // both answer in Mila's own words.
        // The workspace is told at once, as the page's own requests tell it: the project and the chat's place show while
        // the reply goes on (Todd's walk 15, 2026-11-29: the project was made and never shown).
        registerTool( std::string( kMakeProjectName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = makeSuggestedProject( arguments );
                sendWorkspace();

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( kMoveToProjectName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                std::string result = moveToProject( arguments );
                sendWorkspace();

                return result;
            }, Mila::Agents::ResultOrigin::Application );

        // A chat is named by Mila in its first reply while nobody has named it (AssistantInterface.md 4.7).
        registerTool( std::string( kNameChatName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return nameChat( arguments );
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

        workspaceTool( kChangeProjectName, &SessionProcess::changeProjectByMila );
        workspaceTool( kMoveChatName, &SessionProcess::moveChatByMila );
        workspaceTool( kRenameChatName, &SessionProcess::renameChatByMila );
        workspaceTool( kDeleteName, &SessionProcess::deleteByMila );

        // A note is written in Mila's own words about the store; the notes read say per call where they came from (5.6).
        registerTool( std::string( kNoteUnderstandingName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return noteUnderstanding( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( kReadProjectNotesName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return readProjectNotes();
            }, Mila::Agents::ResultOrigin::Outside );

        registerTool( std::string( kWhereAndWhenName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return whereAndWhen();
            }, Mila::Agents::ResultOrigin::Application );

        // Each result says where it came from: a held chat's name may have been drawn from what it read from outside.
        registerTool( std::string( kChatOnHoldName ), {}, [this]( const std::string&, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return chatOnHold();
            }, Mila::Agents::ResultOrigin::Application );

        // A project's records are its files in another shape, so what they say is content from outside, as a file's is
        // (AssistantProjectApps.md 5, *How data is labelled*).
        for ( const std::string_view name : { DataTools::kListName, DataTools::kDescribeName, DataTools::kReadName, DataTools::kSearchName } )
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
        registerTool( std::string( kRememberNameName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return rememberName( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        // Offered in every chat and the interview: a person tells Mila about themselves anywhere (AssistantPersonRecord.md 3).
        registerTool( std::string( kRememberAboutUserName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
            {
                return rememberAboutUser( arguments );
            }, Mila::Agents::ResultOrigin::Application );

        registerTool( std::string( kSkipQuestionName ), {}, [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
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
            else if ( type == "conversation.view" || ( type == "conversation.open" && busy_.load() ) )
            {
                // Opening a chat only shows it, at once, even while a reply is under way or waits on a card; the session
                // keeps the active chat until the person writes in another (AssistantInterface.md 4.7, Todd, 2026-12-07).
                viewConversation( request.value( "id", std::string{} ) );
            }
            else if ( type == "creation.open" )
            {
                // Reads the stored conversations and the disk alone, never the reply being written, so a file Mila made
                // opens at once rather than when the reply ends (Todd, 2026-12-01: "The output from the file viewer is
                // just 'Reading...'"). The store keeps its reads and the reply's saves apart.
                openCreation( request );
            }
            else if ( type == "turn.send" )
            {
                if ( busy_.exchange( true ) )
                {
                    sendError( "A reply is still being written. Stop it first, or wait for it to finish.", "turn" );
                    continue;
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
            // for the whole load (Todd's walk 26, 2026-11-30: "about a 6 second wait from the app chrome to the Mila
            // Workspace showing"). The first state already says it is loading, so the page never asks for a model it
            // is about to have. A page loaded again sends `ready` again, and the model is not opened twice.
            const bool opening = !ready_answered_ && !settings_.model.empty() && licenseAccepted() && !model_.resident()
                && !onboarding_working_.load();

            ready_answered_ = true;

            if ( opening )
            {
                loading_ = settings_.model;
            }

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
        else if ( type == "conversation.move" )
        {
            moveConversation( request );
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
        else if ( type == "note.decide" )
        {
            decideNote( request );
        }
        else if ( type == "person.add" )
        {
            addAboutPerson( request );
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
        else if ( type == "conversation.open" )
        {
            openConversation( request.value( "id", std::string{} ) );
        }
        else if ( type == "conversation.rename" )
        {
            renameConversation( request.value( "id", std::string{} ), request.value( "title", std::string{} ) );
        }
        else if ( type == "conversation.delete" )
        {
            deleteConversation( request.value( "id", std::string{} ) );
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
        else if ( type == "attachment.add" )
        {
            refuseAttachment( request );
        }
        else if ( type == "reach.remove" )
        {
            removeReach( request );
        }
        else if ( type == "conversation.link_opened" )
        {
            recordLinkOpened( request.value( "url", std::string{} ) );
        }
        else if ( type == "attachment.remove" || type == "link.open" )
        {
            // Nothing is held for an attachment, which is refused when added; a link is the window's.
        }
        else
        {
            std::cerr << std::format( "Ignored a request of type {}.\n", type );
        }
    }

    void SessionProcess::respond( const nlohmann::json& request )
    {
        const std::string text = request.value( "text", std::string{} );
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

        if ( conversation_id_.empty() )
        {
            conversation_id_ = store_.newIdentifier();
            conversation_created_ = timestamp();
            conversation_messages_ = nlohmann::json::array();
            startUnnamed();
        }

        // Stored at once with the person's message, so the list shows the conversation on send and a quit during
        // the reply keeps what they wrote; the reply is stored when it ends (Todd, 2026-11-13).
        conversation_messages_.push_back( { { "role", "user" }, { "content", text }, { "thought", nullptr },
            { "tool_calls", nullptr }, { "attachments", nullptr }, { "stats", nullptr } } );

        // A reply to a request makes it a chat, stored whole from here (AssistantWorkspaceNodes.md 5.3).
        conversation_is_request_ = false;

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

        work_ = Work::Turn;
        sendState();

        Mila::Agents::Agent& agent = model_.agent();
        RoundTimer timer;

        const auto began = std::chrono::steady_clock::now();
        memory_holder_.use( agent.model().model().getDeviceId() );

        // What a person waits for before the round starts, which the round's own prefill time leaves out.
        Mila::Logging::Logger::info( std::format( "{}: the model's memory held after {:.0f} ms", turn_id_,
            std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - began ).count() ) );

        // After the hold, so the page shows "Getting ready" in the turn's place while memory comes back.
        send( "turn.begin", { { "stream_id", kStreamId }, { "turn_id", turn_id_ },
            { "conversation_id", conversation_id_ } } );

        std::optional<Mila::Agents::Response> responded;

        // A new chat in a project is given the project's note, records and app after its first message, as data (5.6).
        // The first message after a switch of chats is told of it first (AssistantWorkspaceNodes.md 5.3).
        std::vector<ToolCall> placed = placedCalls();

        if ( chat_switch_ != ChatSwitch::None && session().gate().find( kChatOnHoldName ) != nullptr )
        {
            placed.insert( placed.begin(), ToolCall{ std::string( kChatOnHoldName ), "{}" } );
        }

        // Every message is told the date and time it was written, after it, so the prompt before it never changes and
        // nothing is read again for the clock (AssistantWorkspaceNodes.md 5.3).
        if ( session().gate().find( kWhereAndWhenName ) != nullptr )
        {
            placed.insert( placed.begin(), ToolCall{ std::string( kWhereAndWhenName ), "{}" } );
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

        // Told once; a message refused for want of memory above is sent again, and told again.
        chat_switch_ = ChatSwitch::None;

        const Mila::Agents::Response& answered = *responded;

        // A reply that ended on a failed try, its step never marked, leaves no step in progress for work that stopped:
        // the step is closed as failed (Todd, 2026-12-13: "The plan WAS tried but it failed"). A step the reply left
        // open on a question to the person ended on no failure, and stays open.
        if ( lastWorkFailed() && plan_.failOpenStep() )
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
        // as this reply's and is stored with it. A request leaves no chat to name.
        if ( answered.status == GenerateStatus::Success && !stop.stop_requested() && !turnWasRequest() )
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

        // A request leaves no chat behind: what it changed is in Activity, and the exchange stays on screen until the
        // conversation is left (Todd, 2026-12-10: every request from the Workspace's box made a chat).
        if ( turnWasRequest() )
        {
            store_.remove( conversation_id_ );
            conversation_is_request_ = true;
        }

        busy_ = false;

        sendState();
        sendConversations();
    }

    bool SessionProcess::turnWasRequest() const
    {
        // Calls that only take the person somewhere or change the workspace's structure; anything else -- an answer
        // written, a page read, a file made -- is work, and work is kept.
        static const std::set<std::string_view> kRequestCalls{ kOpenPlaceName, kChangeProjectName, kMoveChatName,
            kRenameChatName, kDeleteName, kNameChatName, kMakeProjectName };

        const std::size_t people = static_cast<std::size_t>( std::ranges::count_if( conversation_messages_,
            []( const nlohmann::json& message ) { return message.value( "role", std::string{} ) == "user"; } ) );

        if ( people != 1 || turnFinish() != "stop" || conversation_id_.empty() )
        {
            return false;
        }

        bool any = false;

        for ( const nlohmann::json& call : turn_calls_ )
        {
            const std::string name = call.value( "name", std::string{} );

            if ( name == kNameChatName )
            {
                continue;
            }

            if ( !kRequestCalls.contains( name ) )
            {
                return false;
            }

            const nlohmann::json arguments = nlohmann::json::parse( call.value( "arguments", std::string{} ), nullptr, false );

            // A project made for this conversation's own work makes it the project's session, which is kept.
            if ( name == kMakeProjectName && ( !arguments.is_object() || arguments.value( "move_this_chat", true ) ) )
            {
                return false;
            }

            // Filing or naming this very conversation is keeping it.
            const bool about_this_chat = ( name == kMoveChatName || name == kRenameChatName ) && arguments.is_object()
                && ( !arguments.contains( "chat" ) || !arguments[ "chat" ].is_string()
                    || namesThisChat( arguments[ "chat" ].get<std::string>() ) || trimmed( arguments[ "chat" ].get<std::string>() ).empty() );

            if ( about_this_chat )
            {
                return false;
            }

            any = true;
        }

        return any;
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
        if ( question.name == kNameChatName || question.name == kChatOnHoldName || question.name == kWhereAndWhenName )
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
        const bool changes_structure = question.name == kMakeProjectName || question.name == kMoveToProjectName
            || question.name == kChangeProjectName || question.name == kMoveChatName || question.name == kRenameChatName;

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
        const bool every_time = !offline_project_command && ( question.needs.uses_network || folder_asked || exposed_and_acting
            || question.name == kFindRecordsName || changes_structure || question.name == kDeleteName || !places.empty() );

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
            { "project", conversation_project_.empty() ? nlohmann::json( nullptr ) : nlohmann::json( conversation_project_ ) },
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
        conversation_is_request_ = false;
        conversation_named_by_.clear();
        conversation_created_.clear();
        conversation_ended_.clear();
        commands_allowed_for_chat_ = false;
        conversation_project_.clear();
        conversation_messages_ = nlohmann::json::array();
        conversation_links_ = nlohmann::json::array();
    }

    void SessionProcess::holdConversation( const std::string& next )
    {
        const std::string previous = conversation_id_;

        if ( !previous.empty() && previous == next )
        {
            return;
        }

        // A request is no chat, and the setup's chat hands off rather than waits; neither is held.
        const bool kept = !previous.empty() && !conversation_is_request_ && conversation_ended_.empty()
            && store_.holds( previous );
        const bool coming_back = !next.empty() && next == settings_.held_conversation;
        const std::string held = kept ? previous : coming_back ? std::string{} : settings_.held_conversation;

        chat_switch_ = coming_back ? ChatSwitch::CameBack : kept ? ChatSwitch::SetAside : ChatSwitch::None;

        if ( held != settings_.held_conversation )
        {
            settings_.held_conversation = held;
            saveSettings();
        }
    }

    std::string SessionProcess::heldConversation() const
    {
        const std::string& held = settings_.held_conversation;

        return !held.empty() && held != conversation_id_ && store_.holds( held ) ? held : std::string{};
    }

    Mila::Agents::ToolResult SessionProcess::chatOnHold()
    {
        const std::string held = heldConversation();
        const std::optional<nlohmann::json> stored = held.empty() ? std::nullopt : store_.load( held );

        std::string named;
        bool exposed = false;

        if ( stored.has_value() )
        {
            const std::string title = stored->value( "named", true ) ? stored->value( "title", std::string{} ) : std::string{};
            const nlohmann::json in = stored->value( "project", nlohmann::json( nullptr ) );
            const std::optional<nlohmann::json> project = projectOf( in.is_string() ? in.get<std::string>() : std::string{} );
            const nlohmann::json exposure = stored->value( "exposure", nlohmann::json( nullptr ) );

            named = std::format( "{} {}", title.empty() ? std::string( "a new chat" ) : std::format( "the chat \"{}\"", title ),
                project.has_value() ? std::format( "in the project \"{}\"", project->value( "name", std::string{} ) )
                    : std::string( "in the Workspace" ) );
            exposed = !exposure.is_null() && !exposure.empty();
        }

        std::string text;

        switch ( chat_switch_ )
        {
            case ChatSwitch::SetAside:
                text = std::format( "The user set aside {} to start this chat. That chat is on hold as they left it, and they "
                    "can go back to it whenever they want.", named );
                break;

            case ChatSwitch::CameBack:
                // The effect of coming back: the model holds one conversation, so this one was read again from its start.
                text = std::format( "The user came back to this chat from another.{} To go on here you read this chat again "
                    "from its start, so this reply took longer to begin.",
                    named.empty() ? std::string{} : std::format( " They set aside {}, which is now on hold.", named ) );
                break;

            case ChatSwitch::None:
                text = named.empty() ? std::string( "No chat is on hold." ) : std::format( "On hold: {}.", named );
                break;
        }

        return Mila::Agents::ToolResult( text,
            exposed ? Mila::Agents::ResultOrigin::Outside : Mila::Agents::ResultOrigin::Application );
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

        holdConversation( id );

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
        conversation_is_request_ = false;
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
            if ( ( described.name == kMakeProjectName || described.name == kMoveToProjectName ) && !conversation_project_.empty() )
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
        // escaped string, which read as broken to the person and the model alike (Todd, 2026-12-12).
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

        return Mila::Agents::ToolResult( text, Mila::Agents::ResultOrigin::Outside );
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

        // A wrong use throws, and a version not kept is thrown too, so the call fails as the model reads it: in Todd's
        // first run (2026-12-12) a result saying the app was unchanged read as done, and the reply said it was made. A
        // failure's words are the tool's origin, from outside, since the check's came from running the app over the
        // project's records.
        // Three versions refused in one reply and it stops, to tell the person what went wrong: in Todd's first run
        // (2026-12-12) the model rewrote the same mistake round after round (AssistantProjectApps.md 4.6, the ladder's
        // first step being the errors back to the model, its next a reflection).
        // Said as not checked: in Todd's household spending run (2026-12-13) the model read "refused" after the limit as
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
        // Refused before it was loaded -- no kit.start, a script never closed -- it was never checked, so it costs no try
        // (Todd, 2026-12-13): the same run's first version had no kit and left two tries for the app itself.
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

            if ( name == TaskPlan::kMakeName || name == TaskPlan::kUpdateName || stored->value( "placed", false ) )
            {
                continue;
            }

            return stored->value( "is_error", false );
        }

        return false;
    }

    std::vector<ToolCall> SessionProcess::placedCalls() const
    {
        if ( conversation_project_.empty() || conversationHasUserTurn() )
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

        // What the project's data is, known from the start rather than found: in Todd's household spending run
        // (2026-12-13) every chat began by looking for the one file the project was made from ("Mila should not need to
        // find the data source for this project").
        if ( offered( "list_records" ) && hasRecords() )
        {
            placed.push_back( ToolCall{ "list_records", std::format( "{{\"limit\":{}}}", kRecordsPlaced ) } );
        }

        // The app as it is and the kit it is written with, before any version is written: the same run wrote its first
        // version with no kit, read the kit only when refused, and spent a try on it (Todd: the details "seem late").
        if ( offered( AppChanges::kReadName ) && offered( AppChanges::kChangeName ) )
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
        // reads it first (phase 7's decisions, Todd, 2026-11-21).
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

        const std::optional<nlohmann::json> project = projectOf( conversation_project_ );

        if ( !project.has_value() )
        {
            return prompt;
        }

        // Only the person's own words go here, and last: the project's name and purpose, which they wrote or accepted, and
        // their instructions. Mila's notes reach a chat as a result, never as the prompt (5.6).
        const std::string purpose = trimmed( project->value( "purpose", std::string{} ) );
        const std::string instructions = trimmed( project->value( "instructions", std::string{} ) );

        prompt += std::format( "\n\nThis chat is in the user's project \"{}\"", project->value( "name", std::string{} ) );
        prompt += purpose.empty() ? std::string( "." ) : std::format( ": {}", purpose );

        if ( !purpose.empty() && std::string_view( ".!?" ).find( purpose.back() ) == std::string_view::npos )
        {
            prompt += '.';
        }

        if ( !instructions.empty() )
        {
            prompt += std::format( " The user's instructions for it:\n{}", instructions );
        }

        return prompt;
    }

    DeploymentRequest SessionProcess::requestFor( std::optional<WeightQuantization> quantization ) const
    {
        DeploymentRequest request;
        request.withAllowedDevices( devices_ )
            .withKvCacheCompression( Mila::Dnn::KvCacheCompression::None );

        if ( quantization && *quantization != WeightQuantization::None )
        {
            request.withWeightQuantization( *quantization );
        }

        if ( settings_.context_length )
        {
            request.withContextLength( *settings_.context_length );
        }
        else
        {
            request.withAutomaticContextLength();
        }

        return request;
    }

    DeploymentRequest SessionProcess::requestForModel( const std::string& name, std::optional<WeightQuantization> quantization )
    {
        const DeploymentRequest uncompressed = requestFor( quantization );
        DeploymentRequest compressed = uncompressed;
        compressed.withKvCacheCompression( Mila::Dnn::KvCacheCompression::FP8 );

        // The best context each format plans on the card as it is free now, which is what the load gets, so the caller
        // releases a resident model first; nothing when it fits nowhere, or the model cannot be priced, which its load
        // says. Planning on the whole card is no guide: it priced the 26B-A4B uncompressed at 95,232 where its load got
        // 37,888 (round 12's run).
        const auto best = [this, &name]( const DeploymentRequest& request, std::string_view format ) -> std::optional<dim_t>
            {
                try
                {
                    const auto planned = Mila::Deployment::ModelHandle::planFor( name, request );

                    if ( !planned )
                    {
                        send( "log", { { "level", "info" }, { "text", std::format( "{} with the {} cache fits nowhere: {}", name,
                            format, planned.error().toString() ) } } );

                        return std::nullopt;
                    }

                    return planned->best().contextLength();
                }
                catch ( const std::exception& error )
                {
                    send( "log", { { "level", "info" }, { "text", std::format( "{} with the {} cache could not be priced: {}", name, format,
                        error.what() ) } } );

                    return std::nullopt;
                }
            };

        // An automatic context is asked for at the agentic depth first, with each cache (Deployment.md 12.10): unasked,
        // the planner gives up context for a full prefill chunk, which planned Qwen 3.8 fp4-cb3's FP8 cache below 65,536,
        // so it ran uncompressed at 32,768; asked for the floor it loads at 79,872 (2026-11-30). A model neither cache
        // takes there runs at the most that fits.
        if ( uncompressed.isContextLengthAutomatic() )
        {
            DeploymentRequest deep = uncompressed;
            deep.withAutomaticContextLength( Mila::Deployment::kAgenticContextLength );
            DeploymentRequest deep_fp8 = deep;
            deep_fp8.withKvCacheCompression( Mila::Dnn::KvCacheCompression::FP8 );

            if ( const std::optional<dim_t> plain = best( deep, "uncompressed" ) )
            {
                send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}; runs with it", name, *plain ) } } );

                return deep;
            }

            const std::optional<dim_t> fp8 = best( deep_fp8, "FP8" );
            const bool chosen = chooseKvCache( std::nullopt, fp8 ) == Mila::Dnn::KvCacheCompression::FP8;

            send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache short of {}, FP8 cache {}; runs with "
                "the {} cache", name, Mila::Deployment::kAgenticContextLength,
                fp8 ? std::to_string( *fp8 ) : std::format( "short of {}", Mila::Deployment::kAgenticContextLength ),
                chosen ? "FP8" : "uncompressed" ) } } );

            return chosen ? deep_fp8 : uncompressed;
        }

        const std::optional<dim_t> plain = best( uncompressed, "uncompressed" );

        // A model the uncompressed cache already takes to the agentic depth is not priced twice.
        if ( plain && *plain >= Mila::Deployment::kAgenticContextLength )
        {
            send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}; runs with it", name, *plain ) } } );

            return uncompressed;
        }

        const std::optional<dim_t> fp8 = best( compressed, "FP8" );
        const bool chosen = chooseKvCache( plain, fp8 ) == Mila::Dnn::KvCacheCompression::FP8;

        send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}, FP8 cache {}; runs with the {} cache",
            name, plain ? std::to_string( *plain ) : std::string( "none" ), fp8 ? std::to_string( *fp8 ) : std::string( "none" ),
            chosen ? "FP8" : "uncompressed" ) } } );

        return chosen ? compressed : uncompressed;
    }

    void SessionProcess::openRemembered()
    {
        const DeploymentRequest request = requestForModel( settings_.model, std::nullopt );

        if ( auto refusal = Mila::Agents::Agent::check( settings_.model, request ) )
        {
            no_model_reason_ = refusalText( *refusal );

            return;
        }

        work_ = Work::Load;
        open( settings_.model, std::nullopt, request );
        work_ = Work::None;
    }

    void SessionProcess::loadModel( const nlohmann::json& request )
    {
        if ( !licenseAccepted() )
        {
            sendError( std::string( kLicenseFirst ), "load" );

            return;
        }

        std::optional<WeightQuantization> quantization;

        if ( request.contains( "quantization" ) && request[ "quantization" ].is_string() )
        {
            quantization = parseLoadQuantization( request[ "quantization" ].get<std::string>() );

            if ( !quantization.has_value() )
            {
                sendError( "Quantization is none, fp8, fp4 or q4_0.", "load" );

                return;
            }
        }

        const std::string asked = request.value( "name", std::string{} );
        const std::string name = InstalledModel::find( asked )
            .transform( []( const InstalledModel& model ) { return model.name(); } )
            .value_or( asked );

        if ( model_.resident() && model_.name() == name && ( !quantization || quantization == loaded_quantization_ ) )
        {
            send( "info", { { "text", std::format( "{} is already loaded.", name ) } } );

            return;
        }

        work_ = Work::Load;
        switchModel( name, quantization );
        work_ = Work::None;

        sendState();
    }

    void SessionProcess::switchModel( const std::string& name, std::optional<WeightQuantization> quantization )
    {
        const bool had_model = model_.resident();
        const std::string previous = model_.name();
        const std::optional<WeightQuantization> previous_quantization = loaded_quantization_;
        const DeploymentRequest previous_request = had_model ? model_.request() : DeploymentRequest{};

        if ( auto refusal = Mila::Agents::Agent::check( name, requestFor( quantization ) ) )
        {
            sendError( refusalText( *refusal ), workName() );

            return;
        }

        // Priced on the card the resident model leaves, so the cache chosen is the one this load gets there; a model
        // that then does not open puts the one it replaced back, below.
        if ( had_model )
        {
            model_.release();
        }

        const DeploymentRequest request = requestForModel( name, quantization );

        if ( !open( name, quantization, request ) )
        {
            if ( had_model && open( previous, previous_quantization, previous_request ) )
            {
                send( "info", { { "text", std::format( "{} is loaded again.", previous ) }, { "during", workName() } } );
            }

            return;
        }

        startNewConversation();

        // Said during the load or install, so a conversation that has not begun keeps its home screen.
        send( "info", { { "text", had_model ? "Model switched. Conversation history cleared." : "Model loaded." },
            { "during", workName() } } );

        if ( !settings_.context_length )
        {
            send( "info", { { "text", std::format( "Context {} (auto).", model_.agent().plan().contextLength() ) },
                { "during", workName() } } );
        }
    }

    bool SessionProcess::open( const std::string& name, std::optional<WeightQuantization> quantization, const DeploymentRequest& request )
    {
        const bool applied_at_load = quantization && *quantization != WeightQuantization::None;

        // The quantization is quoted only when it is applied as the weights load: a pre-quantized model already
        // carries it in its name. The model is named as a person reads it.
        const std::string shown = displayName( name );
        load_label_ = applied_at_load
            ? std::format( "Loading {} ({})", shown, quantizationWord( *quantization ) )
            : std::format( "Loading {}", shown );

        loading_ = name;
        sendState();
        send( "progress", { { "task", loadTask() }, { "label", load_label_ }, { "done", nullptr }, { "total", nullptr } } );

        std::string failure;

        try
        {
            model_.open( name, request );
        }
        catch ( const Mila::Deployment::OpenRefusedError& error )
        {
            failure = refusalText( error.refusal() );
        }
        catch ( const DeploymentRefusedError& error )
        {
            const std::optional<InstalledModel> installed = InstalledModel::find( name );
            const bool quantizable = !applied_at_load && installed
                && installed->storedWeightQuantization() == WeightQuantization::None;

            failure = refusalText( error.refusal(), quantizable );
        }
        catch ( const std::exception& error )
        {
            failure = error.what();
        }

        loading_.clear();
        send( "progress", { { "task", loadTask() }, { "label", load_label_ }, { "done", 1 }, { "total", 1 } } );

        if ( !failure.empty() )
        {
            loaded_quantization_.reset();
            sendError( std::format( "Could not load {}: {}", name, failure ), workName() );

            return false;
        }

        loaded_quantization_ = quantization;
        no_model_reason_.clear();
        settings_.model = model_.name();
        saveSettings();

        applyTemplateVariables();

        if ( settings_.detail == "all" )
        {
            send( "log", { { "level", "info" }, { "text", model_.agent().model().model().toString() } } );
            send( "log", { { "level", "info" }, { "text", model_.agent().model().model().getMemoryStats().toString() } } );
        }

        // A model just loaded is about to be used: held from now, so the first prompt starts at once.
        memory_holder_.use( model_.agent().model().model().getDeviceId() );
        memory_holder_.idle();

        return true;
    }

    void SessionProcess::installModel( const std::string& name )
    {
        if ( !licenseAccepted() )
        {
            sendError( std::string( kLicenseFirst ), "install" );

            return;
        }

        install_model_ = name;
        install_name_ = name;
        install_download_bytes_ = 0;
        install_finished_bytes_ = 0;
        install_per_mille_ = -1;

        // What the publisher's list said of it: the name a person reads, and the whole download, which the progress
        // counts against so that one bar covers every file.
        if ( published_.is_array() )
        {
            for ( const auto& model : published_ )
            {
                if ( model.value( "name", std::string{} ) != name )
                {
                    continue;
                }

                const std::string display_name = model.value( "display_name", std::string{} );
                install_name_ = display_name.empty() ? name : display_name;
                install_download_bytes_ = model.value( "size_bytes", std::uint64_t{ 0 } );
            }
        }

        // Cleared before the reading thread can see the install, so a stop it accepts is for this one.
        install_stop_asked_ = false;
        install_discard_asked_ = false;
        installing_ = true;
        work_ = Work::Install;
        sendState();

        bool installed = false;

        try
        {
            for ( const std::string& line : Mila::Assistant::installModel( name,
                [this]( std::uint64_t received, std::uint64_t total ) { return installProgress( received, total ); },
                [this]() { return install_discard_asked_.load(); } ) )
            {
                send( "info", { { "text", line }, { "during", "install" } } );
            }

            installed = true;
        }
        catch ( const Mila::Distribution::TransferInProgressError& )
        {
            sendError( std::format( "Another Mila program is installing {}. Install it again once it has finished.", install_name_ ),
                "install" );
        }
        catch ( const std::exception& error )
        {
            // A Cancel is not a failure and says nothing more: the card the person pressed it on shows the model
            // uninstalled again. A stop from the window closing has no one to tell.
            if ( !install_stop_asked_.load() )
            {
                sendError( std::format( "Install failed: {}", error.what() ), "install" );
            }
        }

        installing_ = false;

        // A session with nothing resident wants the model it just installed; a load that fails is said as part of
        // the install.
        if ( installed && !model_.resident() )
        {
            switchModel( name, std::nullopt );
        }

        work_ = Work::None;

        sendModels( false );
        sendState();
    }

    bool SessionProcess::installProgress( std::uint64_t received, std::uint64_t total )
    {
        if ( install_stop_asked_.load() )
        {
            return false;
        }

        if ( total == 0 )
        {
            return true;
        }

        // A file's last report ends it, so the next report is the next file's. A file already in the store reports
        // nothing, and its bytes are never counted: the bar then ends short and the install's end closes it.
        const std::uint64_t file_done = std::min( received, total );
        const bool whole_known = install_download_bytes_ > 0;
        const std::uint64_t whole = whole_known ? install_download_bytes_ : total;
        const std::uint64_t done = std::min( whole_known ? install_finished_bytes_ + file_done : file_done, whole );

        if ( file_done == total )
        {
            install_finished_bytes_ += total;
        }

        // One message per tenth of a percent, and the last.
        const int per_mille = static_cast<int>( ( done * 1000 ) / whole );

        if ( per_mille == install_per_mille_ && done < whole )
        {
            return true;
        }

        install_per_mille_ = per_mille;

        send( "progress", { { "task", "install" }, { "name", install_model_ }, { "label", std::format( "Installing {}", install_name_ ) },
            { "done", done }, { "total", whole } } );

        return true;
    }

    void SessionProcess::removeModel( const std::string& name )
    {
        try
        {
            for ( const std::string& line : Mila::Assistant::removeModel( name ) )
            {
                send( "info", { { "text", line } } );
            }
        }
        catch ( const std::exception& error )
        {
            sendError( std::format( "Remove failed: {}", error.what() ), nullptr );
        }

        sendModels( false );
    }

    bool SessionProcess::onboardingDue() const
    {
        return settings_.onboarding == "started" || ( settings_.onboarding.empty() && settings_.model.empty() );
    }

    nlohmann::ordered_json SessionProcess::onboardingState() const
    {
        if ( settings_.onboarding == "done" )
        {
            return "done";
        }

        if ( !onboardingDue() )
        {
            return nullptr;
        }

        return settings_.onboarding.empty() ? "due" : "started";
    }

    void SessionProcess::startOnboarding( bool download )
    {
        if ( onboarding_working_.exchange( true ) )
        {
            return;
        }

        // The request is made here, on the session's thread, which owns the settings it reads.
        const DeploymentRequest request = requestFor( std::nullopt );

        if ( onboarding_worker_.joinable() )
        {
            onboarding_worker_.join();
        }

        onboarding_worker_ = std::jthread( [this, request, download]() { prepareOnboarding( request, download ); } );
    }

    void SessionProcess::prepareOnboarding( DeploymentRequest request, bool download )
    {
        nlohmann::json listed;

        try
        {
            listed = publishedModels( request );
        }
        catch ( const std::exception& failure )
        {
            queue_.push( { { "type", kOnboardingListed }, { "error", failure.what() } } );
            onboarding_working_ = false;

            return;
        }

        const nlohmann::json pick = listed.value( "onboarding", nlohmann::json( nullptr ) );
        std::string name;
        std::string shown;
        std::uint64_t download_bytes = 0;

        if ( pick.is_string() )
        {
            name = pick.get<std::string>();

            for ( const auto& model : listed[ "models" ] )
            {
                if ( model.value( "name", std::string{} ) == name )
                {
                    shown = model.value( "display_name", std::string{} );
                    download_bytes = model.value( "size_bytes", std::uint64_t{ 0 } );
                }
            }
        }

        // Nothing comes onto the computer until the person has agreed on *Getting Mila Ready*. The worker is done before
        // its list is handed over, so an agreement given while it listed can start the download from there.
        if ( name.empty() || !download )
        {
            onboarding_working_ = false;
            queue_.push( { { "type", kOnboardingListed }, { "listed", std::move( listed ) } } );

            return;
        }

        queue_.push( { { "type", kOnboardingListed }, { "listed", std::move( listed ) } } );

        const bool installed_already = std::ranges::any_of( installedModels(),
            [&name]( const nlohmann::json& stored ) { return stored.value( "name", std::string{} ) == name; } );

        std::string failure;

        if ( !installed_already )
        {
            install_model_ = name;
            install_name_ = shown.empty() ? name : shown;
            install_download_bytes_ = download_bytes;
            install_finished_bytes_ = 0;
            install_per_mille_ = -1;
            install_stop_asked_ = false;
            install_discard_asked_ = false;
            installing_ = true;

            // From the start, so the bar moves before the first bytes arrive.
            send( "progress", { { "task", "install" }, { "name", name }, { "label", std::format( "Installing {}", install_name_ ) },
                { "done", 0 }, { "total", download_bytes > 0 ? nlohmann::ordered_json( download_bytes ) : nlohmann::ordered_json( nullptr ) } } );

            try
            {
                // What the install says is not shown: the setup's pane shows the download, and the chat has not begun.
                static_cast<void>( Mila::Assistant::installModel( name,
                    [this]( std::uint64_t received, std::uint64_t total ) { return installProgress( received, total ); },
                    [this]() { return install_discard_asked_.load(); } ) );
            }
            catch ( const Mila::Distribution::TransferInProgressError& )
            {
                failure = std::format( "Another Mila program is installing {}. Try again once it has finished.", install_name_ );
            }
            catch ( const std::exception& error )
            {
                failure = install_stop_asked_.load() ? std::string{} : std::format( "The download stopped: {}", error.what() );

                if ( install_stop_asked_.load() )
                {
                    // The window is closing; there is no one to tell, and the next launch continues the download.
                    installing_ = false;
                    onboarding_working_ = false;

                    return;
                }
            }

            installing_ = false;
        }

        queue_.push( { { "type", kOnboardingInstalled }, { "name", name },
            { "error", failure.empty() ? nlohmann::json( nullptr ) : nlohmann::json( failure ) } } );
        onboarding_working_ = false;
    }

    void SessionProcess::onboardingListed( const nlohmann::json& request )
    {
        if ( request.contains( "error" ) )
        {
            published_ = nullptr;
            published_suggested_ = nullptr;
            published_onboarding_ = nullptr;
            sendError( std::format( "Could not list the models that can be installed: {}", request.value( "error", std::string{} ) ),
                "models" );
            sendModels( false );

            return;
        }

        const nlohmann::json& listed = request[ "listed" ];
        published_ = listed.value( "models", nlohmann::json( nullptr ) );
        published_suggested_ = listed.value( "suggested", nlohmann::json( nullptr ) );
        published_onboarding_ = listed.value( "onboarding", nlohmann::json( nullptr ) );

        // Begun once a model is picked, so a person who stops part way returns to the setup.
        if ( published_onboarding_.is_string() && settings_.onboarding.empty() )
        {
            settings_.onboarding = "started";
            saveSettings();
        }

        sendModels( false );
        sendState();

        // The person agreed while the list was being read.
        if ( std::exchange( agree_pending_, false ) && published_onboarding_.is_string() )
        {
            startOnboarding( true );
        }
    }

    void SessionProcess::onboardingInstalled( const nlohmann::json& request )
    {
        const std::string name = request.value( "name", std::string{} );
        const nlohmann::json failure = request.value( "error", nlohmann::json( nullptr ) );

        if ( failure.is_string() )
        {
            sendError( failure.get<std::string>(), "install" );
            sendModels( false );
            sendState();

            return;
        }

        // Loaded before the terms are accepted: nothing runs on the model until they are.
        if ( !model_.resident() )
        {
            // A person returned to the interview's chat keeps it: the load starts a new conversation, so it opens again.
            const bool on_interview = !conversation_id_.empty() && conversation_id_ == settings_.interview_conversation;

            work_ = Work::Load;
            switchModel( name, std::nullopt );
            work_ = Work::None;

            // The page clears its transcript when told of a new model, so it is told first, and the chat drawn after.
            if ( on_interview && model_.resident() )
            {
                sendState();
                openConversation( settings_.interview_conversation );
            }
        }

        sendModels( false );
        sendState();
        beginInterview();
    }

    void SessionProcess::agreeToDownload()
    {
        if ( !licenseAccepted() )
        {
            sendError( std::string( kLicenseFirst ), "install" );

            return;
        }

        if ( !settings_.download_agreed )
        {
            settings_.download_agreed = true;
            saveSettings();
        }

        // A worker still listing carries no download; it ends in moments, and the download starts on its own then.
        if ( onboarding_working_.load() )
        {
            agree_pending_ = true;
            sendState();

            return;
        }

        startOnboarding( true );
        sendState();
    }

    void SessionProcess::panesDone()
    {
        panes_done_ = true;

        const std::string current = Mila::getAPIVersion().toString();

        if ( settings_.last_version != current )
        {
            settings_.last_version = current;
            saveSettings();
        }

        sendState();

        if ( onboardingDue() )
        {
            beginInterview();
        }
    }

    std::string SessionProcess::whatsNew() const
    {
        if ( settings_.last_version.empty() || settings_.last_version == Mila::getAPIVersion().toString() )
        {
            return {};
        }

        std::ifstream file( prompts_ / std::string( kWhatsNew ), std::ios::binary );
        std::string text( ( std::istreambuf_iterator<char>( file ) ), std::istreambuf_iterator<char>() );

        while ( !text.empty() && std::isspace( static_cast<unsigned char>( text.back() ) ) )
        {
            text.pop_back();
        }

        return text;
    }

    void SessionProcess::beginInterview()
    {
        // The interview waits for the terms, the model, and the person reaching the end of the panes.
        if ( !licenseAccepted() || !model_.resident() || settings_.onboarding != "started" || !panes_done_ )
        {
            return;
        }

        // A person who stopped part way finds the interview's chat under Needs you: a launch opens the Workspace, not the
        // chat (Todd's walk, 2026-12-01: "What should Mila open with when not started with a specific chat or project. I
        // think it should be the Workspace").
        if ( !settings_.interview_conversation.empty() && store_.load( settings_.interview_conversation ).has_value() )
        {
            return;
        }

        std::ifstream file( prompts_ / std::string( kInterviewOpening ), std::ios::binary );
        std::string opening( ( std::istreambuf_iterator<char>( file ) ), std::istreambuf_iterator<char>() );

        while ( !opening.empty() && std::isspace( static_cast<unsigned char>( opening.back() ) ) )
        {
            opening.pop_back();
        }

        if ( opening.empty() )
        {
            sendError( std::format( "Mila could not begin setting itself up: the prompts folder has no {}.", kInterviewOpening ), nullptr );

            return;
        }

        useChat( {} );
        usePrompt( prompts_ / std::string( kInterviewPrompt ) );

        // What the setup has to accomplish, kept by the app with its chat and never drawn in it (round 11).
        setup_steps_ = SetupSteps::fresh().toJson();

        // Mila's opening words are the chat's first message, and the model takes over from the person's answer.
        Turn opened;
        opened.role = Role::Assistant;
        opened.content = opening;
        session().openConversation( { opened } );

        conversation_id_ = store_.newIdentifier();
        conversation_title_ = std::string( kSetupChatTitle );
        conversation_named_ = true;
        conversation_created_ = timestamp();
        conversation_project_.clear();
        conversation_messages_ = nlohmann::json::array();
        conversation_messages_.push_back( { { "role", "assistant" }, { "content", opening }, { "thought", nullptr },
            { "tool_calls", nullptr }, { "attachments", nullptr }, { "stats", nullptr } } );
        conversation_links_ = nlohmann::json::array();
        saveConversation();

        settings_.interview_conversation = conversation_id_;
        saveSettings();

        send( "interview", { { "conversation_id", conversation_id_ } } );

        turn_id_ = std::format( "turn-{}", ++turn_number_ );
        round_ = 1;
        send( "turn.begin", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "conversation_id", conversation_id_ } } );
        sendText( "answer", opening );
        send( "turn.end", { { "stream_id", kStreamId }, { "turn_id", turn_id_ }, { "finish", "stop" },
            { "answer", opening }, { "message", conversation_messages_.size() } } );

        sendConversations();
        sendState();
    }

    std::string SessionProcess::rememberName( const std::string& arguments )
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        std::string name = parsed.is_object() ? parsed.value( "name", std::string{} ) : std::string{};

        while ( !name.empty() && std::isspace( static_cast<unsigned char>( name.back() ) ) )
        {
            name.pop_back();
        }

        name.erase( 0, std::min( name.find_first_not_of( " \t\r\n" ), name.size() ) );

        if ( name.empty() || name.size() > kMostNameCharacters )
        {
            return "Nothing was saved: give the name the user asked to be called, in a few words.";
        }

        settings_.person_name = name;
        saveSettings();

        // The system prompt says the name from the next turn on.
        tools_changed_for_next_turn_ = true;

        if ( !inSetup() )
        {
            return std::format( "Saved. Mila will call the user {}.", name );
        }

        SetupSteps steps = SetupSteps::fromJson( setup_steps_ );
        steps.done( SetupSteps::Step::Name, name );
        setup_steps_ = steps.toJson();
        sendState();

        return afterStep( steps, std::format( "Saved. Mila will call the user {}. Greet them back by that name.", name ) );
    }

    bool SessionProcess::inSetup() const
    {
        return settings_.onboarding == "started" && !conversation_id_.empty() && conversation_id_ == settings_.interview_conversation;
    }

    std::string SessionProcess::rememberAboutUser( const std::string& arguments )
    {
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string text = parsed.is_object() ? parsed.value( "text", std::string{} ) : std::string{};
        const std::string kind = parsed.is_object() ? parsed.value( "kind", std::string{} ) : std::string{};
        const nlohmann::json from = { { "conversation", conversation_id_ }, { "title", conversation_title_ } };

        try
        {
            const nlohmann::json kept = person_record_.add( text, kind, from, settings_.model );
            sendState();

            // The chat's own turns hold it from here; later chats are given it with the record (AssistantPersonRecord.md 4).
            return kept.value( "kind", std::string{} ) == kind
                ? std::format( "Kept as {}; the user can see and delete it in Settings. Go on with what you were doing.",
                    kind == "said" ? "something they said" : "your conclusion" )
                : "Already kept. Go on with what you were doing.";
        }
        catch ( const std::invalid_argument& refused )
        {
            return std::format( "Nothing was kept: {}. Give one short statement about the user, and kind said or inferred.",
                refused.what() );
        }
        catch ( const std::exception& failure )
        {
            return std::format( "Nothing was kept: {}.", failure.what() );
        }
    }

    void SessionProcess::addAboutPerson( const nlohmann::json& request )
    {
        const std::string text = request.value( "text", std::string{} );

        try
        {
            person_record_.add( text, "said", { { "source", "settings" } }, "person" );
            sendState();
        }
        catch ( const std::invalid_argument& )
        {
            sendError( std::format( "Write one statement about yourself, of at most {} characters.",
                PersonRecord::kMostEntryCharacters ), "settings" );
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "That could not be kept: {}", failure.what() ), "settings" );
        }
    }

    void SessionProcess::forgetAboutPerson( const nlohmann::json& request )
    {
        const std::string id = request.value( "id", std::string{} );

        try
        {
            if ( !person_record_.remove( id ) )
            {
                sendError( "Mila keeps nothing about you under that entry.", "settings" );

                return;
            }

            sendState();
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "That could not be deleted: {}", failure.what() ), "settings" );
        }
    }

    std::string SessionProcess::skipQuestion( const std::string& arguments )
    {
        if ( !inSetup() )
        {
            return "There is no setup under way.";
        }

        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string question = parsed.is_object() ? parsed.value( "question", std::string{} ) : std::string{};
        SetupSteps steps = SetupSteps::fromJson( setup_steps_ );

        if ( question == "setup" )
        {
            if ( steps.pending( SetupSteps::Step::Name ) )
            {
                steps.skip( SetupSteps::Step::Name );
            }

            setup_steps_ = steps.toJson();

            return afterStep( steps, "The user skipped the rest of the setup." );
        }

        if ( question != "name" )
        {
            return "Nothing was skipped: the question is name or setup.";
        }

        steps.skip( SetupSteps::Step::Name );
        setup_steps_ = steps.toJson();
        sendState();

        return afterStep( steps, "Skipped." );
    }

    std::string SessionProcess::afterStep( const SetupSteps& steps, std::string_view kept )
    {
        if ( !steps.finished() )
        {
            return std::format( "{} Then go on with the next question.", kept );
        }

        endSetup();

        // The model says the setup's last words itself; the chat ends after them, with no line from the app, and the
        // person's next message begins their first chat of their own (AssistantOnboarding.md 4.4, 2026-11-29).
        // Greetings is for the introductions alone, so its last reply asks nothing: a question here would be answered in a
        // chat that takes no more messages (Todd's walk, 2026-12-06: "This was a real setback").
        return std::format( "{} The introductions are done, and this chat ends with this reply, so ask no question in it. In "
            "a few sentences, greet them by the name you kept, if any, and tell them in plain words what you can do, from "
            "the list. Then end your reply with this sentence, word for word and nothing after it: When you're ready, let's "
            "start a new chat: just ask me anything.", kept );
    }

    void SessionProcess::endSetup()
    {
        settings_.onboarding = "done";
        saveSettings();
        setup_ended_in_turn_ = true;
        sendState();
    }

    void SessionProcess::endSetupChat()
    {
        // Kept as the record of the setup, under its own name (Todd, 2026-11-29: "This is a handoff point to a "new" chat
        // or a chat within a project").
        conversation_ended_ = timestamp();
        saveConversation();
        sendConversations();
    }

    void SessionProcess::reopen( const DeploymentRequest& request, std::string_view done )
    {
        const std::string name = model_.name();
        const DeploymentRequest previous = model_.request();

        if ( open( name, loaded_quantization_, request ) )
        {
            send( "info", { { "text", std::format( "Context {}{}. Conversation kept.", model_.agent().plan().contextLength(), done ) } } );

            return;
        }

        if ( open( name, loaded_quantization_, previous ) )
        {
            send( "info", { { "text", std::format( "{} is loaded again at context {}.", name,
                model_.agent().plan().contextLength() ) } } );
        }
    }

    void SessionProcess::changeSetting( const nlohmann::json& request )
    {
        if ( request.contains( "context" ) )
        {
            changeContext( request[ "context" ] );
        }
        else if ( request.contains( "thinking" ) )
        {
            changeThinking( request[ "thinking" ] );
        }
        else if ( request.contains( "effort" ) )
        {
            changeEffort( request[ "effort" ] );
        }
        else if ( request.contains( "detail" ) )
        {
            const nlohmann::json& value = request[ "detail" ];

            if ( !value.is_string() || !std::ranges::contains( kDetailLevels, value.get<std::string>() ) )
            {
                sendError( "Detail is off, thoughts or all.", "settings" );

                return;
            }

            settings_.detail = value.get<std::string>();
            useDetail( settings_.detail );
            saveSettings();
        }
        else if ( request.contains( "sampling" ) )
        {
            changeSampling( request[ "sampling" ] );
        }
        else if ( request.contains( "seed" ) )
        {
            changeSeed( request[ "seed" ] );
        }
        else if ( request.contains( "search_key" ) )
        {
            changeSearchKey( request[ "search_key" ] );
        }
        else if ( request.contains( "run_commands" ) )
        {
            changeRunCommands( request[ "run_commands" ] );
        }
        else if ( request.contains( "person_name" ) )
        {
            changePerson( request );
        }
        else if ( request.contains( "commit_name" ) || request.contains( "commit_email" ) )
        {
            changeCommitIdentity( request );
        }
        else
        {
            sendError( "That is not a setting this session has.", "settings" );
        }
    }

    void SessionProcess::changeCommitIdentity( const nlohmann::json& request )
    {
        const bool name = request.contains( "commit_name" );
        const nlohmann::json& value = request[ name ? "commit_name" : "commit_email" ];

        if ( !value.is_string() && !value.is_null() )
        {
            sendError( "A commit's name and email are text, or nothing.", "settings" );

            return;
        }

        const std::string kept = value.is_null() ? std::string{} : trimmed( value.get<std::string>() );

        if ( kept.size() > kMostCommitCharacters )
        {
            sendError( std::format( "That is longer than the {} characters Mila keeps.", kMostCommitCharacters ), "settings" );

            return;
        }

        if ( std::ranges::any_of( kept, []( const char character ) { return static_cast<unsigned char>( character ) < 0x20; } ) )
        {
            sendError( "A commit's name and email are one line each.", "settings" );

            return;
        }

        ( name ? settings_.commit_name : settings_.commit_email ) = kept;
        saveSettings();

        // The open chat's commands carry it from their next command; another's when it is next opened.
        if ( const std::optional<std::filesystem::path> home = commandsHome() )
        {
            writeCommitIdentity( *home, settings_ );
        }

        sendState();
    }

    void SessionProcess::changePerson( const nlohmann::json& request )
    {
        const nlohmann::json& value = request[ "person_name" ];

        if ( !value.is_string() && !value.is_null() )
        {
            sendError( "What Mila calls you is text, or nothing.", "settings" );

            return;
        }

        const std::string kept = value.is_null() ? std::string{} : trimmed( value.get<std::string>() );

        if ( kept.size() > kMostNameCharacters )
        {
            sendError( std::format( "That is longer than the {} characters Mila keeps.", kMostNameCharacters ), "settings" );

            return;
        }

        settings_.person_name = kept;
        saveSettings();

        // Every chat's prompt says it, the open one's from its next round.
        offerToolsWhenSafe();
        sendState();
    }

    void SessionProcess::changeContext( const nlohmann::json& value )
    {
        if ( value.is_string() && value.get<std::string>() == "auto" )
        {
            settings_.context_length.reset();
            saveSettings();

            if ( !model_.resident() )
            {
                send( "info", { { "text", "Context set to auto; it is measured when a model loads." } } );

                return;
            }

            // Measured again: the card's free memory may have changed since the model loaded.
            // The cache it was loaded with stays: a context changes, the harness's choice for the model does not.
            DeploymentRequest automatic = requestFor( loaded_quantization_ );
            automatic.withKvCacheCompression( model_.request().getKvCacheCompression() );
            reopen( automatic, " (auto)" );

            return;
        }

        if ( !value.is_number_unsigned() || value.get<std::uint64_t>() == 0
            || value.get<std::uint64_t>() > static_cast<std::uint64_t>( std::numeric_limits<dim_t>::max() ) )
        {
            sendError( "A context window is a number of tokens, or auto.", "settings" );

            return;
        }

        const dim_t length = value.get<dim_t>();

        if ( !model_.resident() )
        {
            settings_.context_length = length;
            saveSettings();
            send( "info", { { "text", std::format( "Context set to {}; it applies when a model loads.", length ) } } );

            return;
        }

        Mila::Agents::Agent& agent = model_.agent();

        if ( length == agent.plan().contextLength() )
        {
            const bool was_fixed = settings_.context_length.has_value();

            settings_.context_length = length;
            saveSettings();

            // The buffers are this size already, so pinning the number auto chose rebuilds nothing.
            send( "info", { { "text", was_fixed
                ? std::format( "Context is already {}.", length )
                : std::format( "Context {} is now pinned.", length ) } } );

            return;
        }

        // Refused below what the conversation already holds, which would load and then have no room to answer.
        const dim_t held = static_cast<dim_t>( agent.model().tokenizer().encode( agent.prompt().text ).size() );

        if ( length <= held )
        {
            sendError( std::format( "This conversation is already {} tokens, so a context of {} has no room to "
                "answer. Start a new conversation, or choose a longer context.", held, length ), "settings" );

            return;
        }

        const std::optional<dim_t> previous = settings_.context_length;
        settings_.context_length = length;

        DeploymentRequest request = requestFor( loaded_quantization_ );
        request.withKvCacheCompression( model_.request().getKvCacheCompression() );

        reopen( request, "" );

        // A context that did not fit is not the one the person has.
        if ( !model_.resident() || model_.agent().plan().contextLength() != length )
        {
            settings_.context_length = previous;
        }

        saveSettings();
    }

    void SessionProcess::changeThinking( const nlohmann::json& value )
    {
        if ( !value.is_boolean() || !hasThinkingSwitch() )
        {
            sendError( "This model has no reasoning channel.", "settings" );

            return;
        }

        settings_.thinking = value.get<bool>();
        saveSettings();
        applyTemplateVariables();
    }

    void SessionProcess::changeEffort( const nlohmann::json& value )
    {
        const Mila::Dnn::Conversation::TemplateVariable* effort = effortVariable();

        if ( effort == nullptr )
        {
            sendError( "This model's thinking is on or off; it has no effort levels.", "settings" );

            return;
        }

        if ( !value.is_string() || !std::ranges::contains( effort->values, value.get<std::string>() ) )
        {
            std::string levels;

            for ( const std::string& level : effort->values )
            {
                levels += levels.empty() ? "" : ", ";
                levels += level;
            }

            sendError( std::format( "Effort is one of {}.", levels ), "settings" );

            return;
        }

        settings_.effort = value.get<std::string>();
        saveSettings();
        applyTemplateVariables();
    }

    void SessionProcess::changeSampling( const nlohmann::json& change )
    {
        const std::string key = change.is_object() ? change.value( "key", std::string{} ) : std::string{};
        const nlohmann::json value = change.is_object() && change.contains( "value" ) ? change[ "value" ] : nlohmann::json{};
        const bool follow_model = value.is_string() && value.get<std::string>() == "model";

        if ( !std::ranges::contains( kSamplingKeys, key ) )
        {
            sendError( "That is not a sampling setting.", "settings" );

            return;
        }

        const bool whole = key != "top_k" || value.is_number_integer();

        if ( !follow_model && ( !value.is_number() || !whole || !samplingValueAllowed( key, value.get<double>() ) ) )
        {
            sendError( samplingBounds( key ), "settings" );

            return;
        }

        Mila::Agents::SamplingOverride& sampling = settings_.sampling;

        if ( key == "temperature" )
            sampling.temperature = follow_model ? std::nullopt : std::optional<float>( value.get<float>() );
        else if ( key == "top_k" )
            sampling.top_k = follow_model ? std::nullopt : std::optional<int>( value.get<int>() );
        else if ( key == "top_p" )
            sampling.top_p = follow_model ? std::nullopt : std::optional<float>( value.get<float>() );
        else
            sampling.presence_penalty = follow_model ? std::nullopt : std::optional<float>( value.get<float>() );

        session().withSampling( sampling );
        saveSettings();
    }

    std::string_view SessionProcess::samplingBounds( std::string_view key ) noexcept
    {
        if ( key == "temperature" )
            return "Temperature is from 0 to 5; 0 always picks the likeliest word.";

        if ( key == "top_k" )
            return "top_k is a whole number, 0 or more; 0 turns it off.";

        if ( key == "top_p" )
            return "top_p is from 0 to 1; 1 turns it off.";

        return "presence_penalty is from -2 to 2; 0 turns it off.";
    }

    void SessionProcess::changeSeed( const nlohmann::json& value )
    {
        if ( !value.is_number_unsigned() )
        {
            sendError( "A seed is a whole number, 0 or more.", "settings" );

            return;
        }

        if ( !model_.resident() )
        {
            sendError( "No model is loaded.", "settings" );

            return;
        }

        const std::uint64_t seed = value.get<std::uint64_t>();
        model_.agent().model().model().seedSampler( seed );

        send( "info", { { "text", std::format( "Sampler reseeded ({}).", seed ) } } );
    }

    void SessionProcess::changeSearchKey( const nlohmann::json& value )
    {
        const std::string key = value.is_string() ? value.get<std::string>() : std::string{};
        const auto first = key.find_first_not_of( " \t\r\n" );
        const auto last = key.find_last_not_of( " \t\r\n" );
        const std::string trimmed = first == std::string::npos ? std::string{} : key.substr( first, last - first + 1 );

        if ( trimmed.empty() )
        {
            search_key_store_.remove();
            search_key_file_.remove();
            web_search_.reset();
            handlers_.erase( std::string( WebSearch::kName ) );
            refreshTools();

            return;
        }

        search_key_store_.write( trimmed );
        search_key_file_.remove();
        useSearchKey( trimmed );
        refreshTools();
    }

    void SessionProcess::useSearchKey( const std::string& key )
    {
        web_search_.emplace( key );

        Mila::Agents::ToolNeeds network;
        network.uses_network = true;

        // Registered once; a later key replaces the search it runs.
        registerTool( std::string( WebSearch::kName ), network,
            [this]( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token )
            {
                if ( !web_search_ )
                {
                    throw std::runtime_error( "web search is not set up" );
                }

                return web_search_->search( arguments, grant );
            } );
    }

    void SessionProcess::changeRunCommands( const nlohmann::json& value )
    {
        if ( !value.is_boolean() )
        {
            sendError( "Running commands is on or off.", "settings" );

            return;
        }

        settings_.run_commands = value.get<bool>();
        saveSettings();

        if ( !settings_.run_commands )
        {
            // Off at once, in the open conversation too: no prompt names the tool and nothing runs it.
            container_.reset();
            container_problem_.clear();
            handlers_.erase( std::string( CommandTool::kName ) );

            refreshTools();

            return;
        }

        useCommands();

        if ( container_ )
        {
            refreshTools();
            send( "info", { { "text", "Mila can run commands in a chat's folder now." } } );
        } else {
            sendError( std::format( "Commands cannot be run here: {}", container_problem_ ), "settings" );
        }
    }

    std::expected<ProgramRunner::Setup, std::string> SessionProcess::openProgramSetup() const
    {
        auto opened = Mila::Agents::MxcProgramContainer::open( prompts_.parent_path() / ProgramSetup::kMxcLibrary );

        if ( !opened )
        {
            return std::unexpected( opened.error() );
        }

        return ProgramRunner::Setup{ std::move( *opened ), ProgramSetup::find() };
    }

    void SessionProcess::useCommands()
    {
        auto opened = Mila::Agents::MxcProgramContainer::open( prompts_.parent_path() / ProgramSetup::kMxcLibrary );

        if ( !opened )
        {
            container_.reset();
            container_problem_ = opened.error();

            return;
        }

        container_ = std::move( *opened );
        container_problem_.clear();
        programs_ = ProgramSetup::find();
        command_tools_ = ProgramSetup::toolsLine( programs_ );

        registerTool( std::string( CommandTool::kName ), CommandTool::needs(),
            []( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token stop )
            {
                return CommandTool::run( arguments, grant, stop );
            } );
    }

    void SessionProcess::useDetail( const std::string& detail )
    {
        Mila::Logging::Logger::defaultLogger().setLevel( detail == "all"
            ? Mila::Logging::LogLevel::Info
            : Mila::Logging::LogLevel::Warning );
    }

    bool SessionProcess::licenseAccepted() const
    {
        return license_.has_value() && !settings_.license_accepted.empty()
            && settings_.license_accepted == license_->sha256;
    }

    void SessionProcess::sendLicense()
    {
        if ( !license_.has_value() )
        {
            send( "license", { { "text", nullptr }, { "sha256", nullptr }, { "accepted", false },
                { "problem", license_.error() } } );

            return;
        }

        send( "license", { { "text", license_->text }, { "sha256", license_->sha256 },
            { "accepted", licenseAccepted() }, { "problem", nullptr } } );
    }

    void SessionProcess::acceptLicense( const std::string& sha256 )
    {
        if ( !license_.has_value() )
        {
            sendError( license_.error(), "license" );

            return;
        }

        if ( sha256 != license_->sha256 )
        {
            sendError( "The license shown is not the one Mila carries. Close Mila and open it again.", "license" );
            sendLicense();

            return;
        }

        if ( !licenseAccepted() )
        {
            const auto now = std::chrono::floor<std::chrono::seconds>( std::chrono::system_clock::now() );
            settings_.license_accepted = license_->sha256;
            settings_.license_accepted_at = std::format( "{:%FT%TZ}", now );
            saveSettings();
        }

        sendLicense();
        sendState();

        if ( !settings_.model.empty() && !model_.resident() && !onboarding_working_.load() )
        {
            openRemembered();
            sendState();
        }

        // The terms were the last thing the first chat waited on, once the setup's model is loaded.
        if ( onboardingDue() )
        {
            beginInterview();
        }
    }

    void SessionProcess::saveSettings()
    {
        try
        {
            settings_file_.write( settings_ );
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "This setting applies now but could not be kept: {}", failure.what() ), "settings" );
        }
    }

    const Mila::Dnn::Conversation::TemplateVariable* SessionProcess::templateVariable( std::string_view name ) const
    {
        if ( !model_.resident() )
        {
            return nullptr;
        }

        const auto variables = model_.agent().model().protocol()->templateVariables();
        const auto found = std::ranges::find( variables, name, &Mila::Dnn::Conversation::TemplateVariable::name );

        return found == variables.end() ? nullptr : &*found;
    }

    bool SessionProcess::hasThinkingSwitch() const
    {
        return model_.resident() && model_.agent().model().capabilities().thinking
            && templateVariable( "enable_thinking" ) != nullptr;
    }

    const Mila::Dnn::Conversation::TemplateVariable* SessionProcess::effortVariable() const
    {
        return hasThinkingSwitch() ? templateVariable( "reasoning_effort" ) : nullptr;
    }

    void SessionProcess::applyTemplateVariables()
    {
        if ( !model_.resident() )
        {
            return;
        }

        std::map<std::string, std::string> variables;

        if ( templateVariable( "enable_thinking" ) != nullptr )
        {
            variables[ "enable_thinking" ] = settings_.thinking ? "true" : "false";
        }

        if ( const auto* effort = templateVariable( "reasoning_effort" );
            effort != nullptr && settings_.thinking && std::ranges::contains( effort->values, settings_.effort ) )
        {
            variables[ "reasoning_effort" ] = settings_.effort;
        }

        if ( templateVariable( "tools_in_user_message" ) != nullptr && !session().tools().empty() )
        {
            variables[ "tools_in_user_message" ] = "false";
        }

        model_.agent().withTemplateVariables( std::move( variables ) );

        // Thinking off: Qwen 3.8 at its default effort ran out of 8192 tokens writing a summary, in 4 of 6
        // (Notebooks/CompactionSummaries.md). 6000 is above the longest thinking-off summary measured, from a small
        // sample (Agents/Compaction.md, decision 8); a quarter of a short context leaves it room to answer.
        session().withCompaction( {
            .summary_tokens = std::min<Mila::Dnn::dim_t>( 6000, model_.agent().plan().contextLength() / 4 ),
            .template_variables = { { "enable_thinking", "false" } } } );
    }

    void SessionProcess::refuseAttachment( const nlohmann::json& request )
    {
        const std::string kind = request.value( "kind", std::string{} );

        std::string reason;

        if ( !model_.resident() )
        {
            reason = "No model is loaded to read it.";
        }
        else if ( kind == "image" || kind == "audio" )
        {
            reason = std::format( "{} cannot take {}.", model_.name(), kind == "image" ? "images" : "audio" );
        }
        else
        {
            reason = "Only PNG and JPEG images and WAV audio can be attached.";
        }

        send( "attachment.refused", { { "attachment_id", request.value( "attachment_id", std::string{} ) },
            { "reason", reason } } );
    }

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
            { "plan", plan_.toJson() },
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
            { "held_conversation", [this]
                {
                    const std::string held = heldConversation();

                    return held.empty() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( held );
                }() },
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

    void SessionProcess::sendConversations()
    {
        nlohmann::json items = store_.list();

        // Each file Mila wrote is compared with the disk as the list is drawn (AssistantInterface.md 4.3, *Needs you*).
        for ( nlohmann::json& item : items )
        {
            if ( !item.contains( "wrote" ) || !item[ "wrote" ].is_array() )
            {
                continue;
            }

            for ( nlohmann::json& file : item[ "wrote" ] )
            {
                file[ "disk" ] = diskState( file.value( "written", nlohmann::json( nullptr ) ) );
                file.erase( "written" );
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

            // What Mila understands, and a note waiting for the person, which the project's page shows in full (5.6).
            const nlohmann::json understanding = projects_.understanding( project.value( "id", std::string{} ) );
            item[ "understanding" ] = understanding.value( "current", nlohmann::json( nullptr ) );
            item[ "waiting" ] = understanding.value( "waiting", nlohmann::json( nullptr ) );

            // The project's app by name, or null, so the Workspace can offer every app at a click (Todd, 2026-12-12:
            // "the workspace should show project apps for fast access").
            const nlohmann::json root = project.value( "root", nlohmann::json( nullptr ) );

            item[ "app" ] = root.is_object() && root.value( "path", nlohmann::json( nullptr ) ).is_string()
                ? projectAppName( pathFromUtf8( root[ "path" ].get<std::string>() ) ) : nlohmann::json( nullptr );
            items.push_back( std::move( item ) );
        }

        // The explorer is a project's view, so its roots are the projects' folders alone (Todd's walk 17, 2026-11-29).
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

    // ---- Projects ---------------------------------------------------------------------------

    void SessionProcess::newConversation( const nlohmann::json& request )
    {
        const nlohmann::json named = request.value( "project", nlohmann::json( nullptr ) );
        const std::optional<nlohmann::json> project = projectOf( named.is_string() ? named.get<std::string>() : std::string{} );

        // A chat begins with no folder, whatever an older page asks for (AssistantInterface.md 5.5), unless its project
        // holds one (10).
        const auto starting = project.has_value() ? startingFolder( *project ) : std::nullopt;

        holdConversation( {} );

        if ( starting.has_value() )
        {
            useChat( starting->first, starting->second, true );
        }
        else
        {
            useChat( {} );
        }

        startNewConversation();
        conversation_project_ = project.has_value() ? project->value( "id", std::string{} ) : std::string{};

        // Granted again now that the chat's project is set: its commands' home is named after the project (grantChat),
        // and the grant above was made before it was, with no home or the chat open before this one's.
        if ( conversation_folder_ )
        {
            grantChat();
        }

        // The project's instructions and its note's tools, which a chat in no project is not offered.
        offerTools();
        sendState();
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

        for ( const nlohmann::json& moved : request.value( "conversation_ids", nlohmann::json::array() ) )
        {
            if ( moved.is_string() )
            {
                moveOne( moved.get<std::string>(), id );
            }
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
            // (AssistantProjects.md 10.1, Todd, 2026-12-06: "make sure that projects are made in Documents/Mila").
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
        if ( conversation_project_ == id )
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

    void SessionProcess::moveConversation( const nlohmann::json& request )
    {
        const nlohmann::json named = request.value( "project", nlohmann::json( nullptr ) );
        const std::string project = named.is_string() ? named.get<std::string>() : std::string{};

        if ( !project.empty() && !projectOf( project ).has_value() )
        {
            sendError( "That project is no longer stored.", nullptr );

            return;
        }

        moveOne( request.value( "id", std::string{} ), project );

        sendProjects();
        sendConversations();
        sendState();
        sendActivity( {} );
    }

    void SessionProcess::moveOne( const std::string& id, const std::string& project, const nlohmann::json& details )
    {
        std::optional<nlohmann::json> stored = store_.load( id );

        if ( !stored.has_value() )
        {
            return;
        }

        const nlohmann::json was = stored->value( "project", nlohmann::json( nullptr ) );
        const std::string from = was.is_string() ? was.get<std::string>() : std::string{};

        if ( from == project )
        {
            return;
        }

        // One field moves it, and the chat's last change stays when it was.
        ( *stored )[ "project" ] = project.empty() ? nlohmann::json( nullptr ) : nlohmann::json( project );
        ( *stored )[ "folder_from_project" ] = false;

        // Unnamed, it is a session in a project and a chat in none (AssistantProjects.md 7.1).
        if ( !stored->value( "named", true ) )
        {
            ( *stored )[ "title" ] = unnamedTitle( project );
        }

        store_.save( *stored );

        if ( id == conversation_id_ )
        {
            conversation_project_ = project;
            conversation_folder_from_project_ = false;

            if ( !conversation_named_ )
            {
                conversation_title_ = unnamedTitle( project );
            }

            // The project's instructions from the chat's next round, and no note: the chat has its own context (phase
            // 7's decisions).
            offerToolsWhenSafe();
        }

        nlohmann::json event = { { "kind", "chat.moved" }, { "conversation", id }, { "name", stored->value( "title", std::string{} ) },
            { "project", project.empty() ? nlohmann::json( nullptr ) : nlohmann::json( project ) },
            { "from", from.empty() ? nlohmann::json( nullptr ) : nlohmann::json( from ) } };

        const bool making = details.is_object() && details.value( "suggested", std::string{} ) == "project";

        if ( details.is_object() )
        {
            event.update( details );
        }

        recordEvent( std::move( event ) );

        // A chat moved into a project holds its root from then on (AssistantProjects.md 2.1).
        if ( const std::optional<nlohmann::json> joined = projectOf( project ); joined.has_value() && startingFolder( *joined ).has_value() )
        {
            ( *stored )[ "folder" ] = startingFolder( *joined )->first;
            ( *stored )[ "folder_from_project" ] = true;
            store_.save( *stored );

            if ( id == conversation_id_ )
            {
                holdProjectRoot( *joined );
            }

            return;
        }

        // In a project stored before it had a root, the chat's folder becomes it. The open chat's folder is the one it
        // holds now; a stored one's is the one it was saved with.
        const nlohmann::json held = id == conversation_id_
            ? ( conversation_folder_ ? nlohmann::json( *conversation_folder_ ) : nlohmann::json( nullptr ) )
            : stored->value( "folder", nlohmann::json( nullptr ) );

        // A chat's folder joins at the access the chat held it with: what the person allowed carries over, and no more.
        const Mila::Agents::FolderAccess access = id == conversation_id_ ? conversation_folder_access_ : Mila::Agents::FolderAccess::Read;

        if ( !project.empty() && held.is_string() && adoptFolder( project, held.get<std::string>(), id, making, access ) )
        {
            ( *stored )[ "folder_from_project" ] = true;
            store_.save( *stored );

            if ( id == conversation_id_ )
            {
                conversation_folder_from_project_ = true;
            }
        }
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
            std::error_code failed;

            if ( std::filesystem::is_empty( pathFromUtf8( made ), failed ) )
            {
                std::filesystem::remove( pathFromUtf8( made ), failed );
            }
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
        const std::string name = chatName( parsed.is_object() ? parsed.value( "title", std::string{} ) : std::string{} );

        if ( name.empty() || name.size() > kMostChatNameCharacters )
        {
            return "The chat was not named: give it a name of two to five words.";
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

        // A project made to hold other work leaves this chat where it is (Todd, 2026-12-10: "create a "Health" project
        // and move the "Running" project into it"); a call that does not say moves it, as a project made for this
        // chat's work does.
        const nlohmann::json keeps = parsed.is_object() ? parsed.value( "move_this_chat", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );
        const bool moves_this_chat = !keeps.is_boolean() || keeps.get<bool>();
        const nlohmann::json checked = projectToMake( arguments, store_.list(), projects, conversation_id_, names_allowed, moves_this_chat );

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
        // project, does. A project this chat does not move into takes nothing of this chat's folder.
        const nlohmann::json wants = parsed.is_object() ? parsed.value( "works_on_files", nlohmann::json( nullptr ) ) : nlohmann::json( nullptr );
        const bool with_folder = !wants.is_boolean() || wants.get<bool>();
        const bool takes_folder = moves_this_chat && conversation_folder_.has_value();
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

        if ( !moves_this_chat )
        {
            const std::optional<nlohmann::json> project = projectOf( made );
            const std::string made_name = project.has_value() ? project->value( "name", name ) : name;
            const std::size_t gathered = offer.value( "chats", nlohmann::json::array() ).size();

            for ( const nlohmann::json& chat : offer.value( "chats", nlohmann::json::array() ) )
            {
                moveOne( chat.value( "id", std::string{} ), made, { { "suggested", "project" }, { "who", "mila" } } );
            }

            offer[ "name" ] = made_name;
            offer[ "moved" ] = false;
            offer[ "state" ] = "accepted";
            offer[ "project" ] = made;
            offer[ "decided" ] = timestamp();

            if ( project.has_value() )
            {
                offer[ "root" ] = madeOrHeldFolder( *project );
            }

            keepOffer( std::move( offer ) );

            std::string result = std::format( "Made the project {}{}. This chat stays where it is.", made_name, placed );

            if ( gathered > 0 )
            {
                result += std::format( " {} chat{} moved into it.", gathered, gathered == 1 ? " was" : "s were" );
            }

            if ( const std::string left = checked[ "not_gathered" ].get<std::string>(); !left.empty() )
            {
                result += std::format( " Not gathered: {}.", left );
            }

            return result + " Go on with what the user asked in this same reply.";
        }

        // The chat it was asked in moves into the project, as its first session, and the work goes on in it (Todd,
        // 2026-12-06: "If a project is granted than the chat moves into project"); earlier chats the model named are
        // gathered into it too.
        nlohmann::json others = nlohmann::json::array();

        for ( const nlohmann::json& chat : offer.value( "chats", nlohmann::json::array() ) )
        {
            if ( chat.value( "id", std::string{} ) != conversation_id_ )
            {
                moveOne( chat.value( "id", std::string{} ), made, { { "suggested", "project" } } );
                others.push_back( chat );
            }
        }

        // What the offer's record says it gathered from earlier chats; this one is named apart.
        const std::size_t gathered = others.size();
        offer[ "chats" ] = std::move( others );
        offer[ "moved" ] = true;

        // The stored chat holds this turn's message already, so it is moved now; the rest of the turn is stored in the
        // project when it ends.
        moveOne( conversation_id_, made, { { "suggested", "project" }, { "who", "mila" } } );

        const std::optional<nlohmann::json> project = projectOf( made );
        const auto root = project.has_value() ? startingFolder( *project ) : std::nullopt;
        const std::string folder = project.has_value() ? madeOrHeldFolder( *project ) : std::string{};

        // The name it was made with: its folder's number joins it when the name was taken (projectNameFor).
        const std::string made_name = project.has_value() ? project->value( "name", name ) : name;

        if ( !folder.empty() )
        {
            offer[ "root" ] = folder;
        }

        offer[ "name" ] = made_name;
        offer[ "state" ] = "accepted";
        offer[ "project" ] = made;
        offer[ "decided" ] = timestamp();
        keepOffer( std::move( offer ) );

        std::string result = std::format( "Made the project {}{}, in the folder {}, and moved this chat into it: this "
            "conversation is now the project's first session.{}", made_name, placed, folder,
            root.has_value() ? std::string( " You can work on files in its folder and run commands there from your next call." )
                : std::string() );

        if ( gathered > 0 )
        {
            result += std::format( " {} earlier chat{} moved into it.", gathered, gathered == 1 ? " was" : "s were" );
        }

        if ( const std::string left = checked[ "not_gathered" ].get<std::string>(); !left.empty() )
        {
            result += std::format( " Not gathered: {}.", left );
        }

        return result + " Go on with what the user asked in this same reply.";
    }

    std::string SessionProcess::moveToProject( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();

        // Mila never moves a chat the person filed, nor one it filed before.
        if ( !conversation_project_.empty() )
        {
            const std::optional<nlohmann::json> held = projectOf( conversation_project_ );

            return std::format( "This chat is already in the project {}, so it stays there.",
                held.has_value() ? held->value( "name", std::string{} ) : std::string{} );
        }

        if ( conversation_id_.empty() )
        {
            return "This chat is not stored yet, so it was not moved.";
        }

        const std::vector<nlohmann::json> projects = projects_.list();
        const nlohmann::json resolved = projectForMove( arguments, projects, names_allowed );

        if ( !resolved.contains( "project" ) )
        {
            return resolved[ "result" ].get<std::string>();
        }

        const std::string id = resolved[ "project" ][ "id" ].get<std::string>();
        const std::string name = resolved[ "project" ][ "name" ].get<std::string>();

        moveOne( conversation_id_, id, { { "who", "mila" } } );
        keepOffer( { { "kind", "move" }, { "state", "accepted" }, { "project", id }, { "name", name },
            { "decided", timestamp() } } );

        return std::format( "Moved this chat into the project {}. Say so in a sentence, then go on with what the user "
            "asked for in this same reply.", name );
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

    std::string SessionProcess::moveChatByMila( const std::string& arguments )
    {
        const bool names_allowed = session().exposure().empty();
        const nlohmann::json parsed = nlohmann::json::parse( arguments, nullptr, false );
        const std::string chat_words = trimmed( argumentText( parsed, "chat" ) );
        std::string id;
        std::string title;

        if ( chat_words.empty() || namesThisChat( chat_words ) )
        {
            if ( conversation_id_.empty() )
            {
                return "This chat is not stored yet, so it was not moved.";
            }

            id = conversation_id_;
            title = conversation_title_;
        }
        else
        {
            const nlohmann::json found = chatNamedBy( chat_words, store_.list(), conversation_id_, "nothing was moved", names_allowed );

            if ( !found.contains( "chat" ) )
            {
                return found[ "result" ].get<std::string>();
            }

            id = found[ "chat" ][ "id" ].get<std::string>();
            title = found[ "chat" ][ "title" ].get<std::string>();
        }

        std::string project;
        std::string project_name;

        if ( !namesNoProject( argumentText( parsed, "project" ) ) )
        {
            const nlohmann::json found = projectNamed( argumentText( parsed, "project" ), projects_.list(), "nothing was moved", names_allowed );

            if ( !found.contains( "project" ) )
            {
                return found[ "result" ].get<std::string>();
            }

            project = found[ "project" ][ "id" ].get<std::string>();
            project_name = found[ "project" ][ "name" ].get<std::string>();
        }

        moveOne( id, project, { { "who", "mila" } } );

        const std::string where = project.empty() ? std::string( "out of every project, into the Workspace's chats" )
            : std::format( "into the project {}", project_name );

        return std::format( "Moved {} {}. Say so in a sentence, then go on.", id == conversation_id_ ? std::string( "this chat" )
            : std::format( "the chat {}", title ), where );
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

    void SessionProcess::sendModels( bool online )
    {
        if ( online )
        {
            try
            {
                // With a model resident the list is planned against the whole card, as a listing is (Deployment.md
                // 12.5), so the memory that model holds does not count against the others.
                DeploymentRequest request = requestFor( std::nullopt );

                if ( model_.resident() )
                {
                    request.withWholeDeviceMemory();
                }

                nlohmann::json listed = publishedModels( request );
                published_ = std::move( listed[ "models" ] );
                published_suggested_ = std::move( listed[ "suggested" ] );
                published_onboarding_ = std::move( listed[ "onboarding" ] );
            }
            catch ( const std::exception& failure )
            {
                published_ = nullptr;
                published_suggested_ = nullptr;
                published_onboarding_ = nullptr;
                sendError( std::format( "Could not list the models that can be installed: {}", failure.what() ), "models" );
            }
        }

        const nlohmann::json installed = installedModels();

        // The list last fetched is sent again after an install or remove, which change only what is installed: a
        // page given null there would ask the publisher again for a list it has.
        if ( published_.is_array() )
        {
            for ( auto& model : published_ )
            {
                const std::string name = model.value( "name", std::string{} );
                model[ "installed" ] = std::ranges::any_of( installed,
                    [&name]( const nlohmann::json& stored ) { return stored.value( "name", std::string{} ) == name; } );
            }
        }

        send( "models.list", { { "installed", installed }, { "published", published_ }, { "suggested", published_suggested_ },
            { "onboarding", published_onboarding_ } } );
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

        return { { "role", roleName( turn.role ) }, { "content", turn.content }, { "tool_calls", std::move( calls ) },
            { "tool_name", turn.tool_name }, { "reasoning", turn.reasoning } };
    }

    Turn SessionProcess::turnFromJson( const nlohmann::json& stored )
    {
        const std::string role = stored.value( "role", std::string{} );

        Turn turn;
        turn.role = role == "assistant" ? Role::Assistant
            : role == "tool" ? Role::Tool
            : Role::User;
        turn.content = stored.value( "content", std::string{} );
        turn.tool_name = stored.value( "tool_name", std::string{} );
        turn.reasoning = stored.value( "reasoning", std::string{} );

        for ( const nlohmann::json& call : stored.value( "tool_calls", nlohmann::json::array() ) )
        {
            turn.tool_calls.push_back( { call.value( "name", std::string{} ), call.value( "arguments", std::string{} ) } );
        }

        return turn;
    }
}
