/**
 * @file SessionProcess.Onboarding.cpp
 * @brief The setup and its interview (AssistantOnboarding.md 4.4), and what Mila keeps about the person.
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
        const Deployment::Request request = requestFor( std::nullopt );

        if ( onboarding_worker_.joinable() )
        {
            onboarding_worker_.join();
        }

        onboarding_worker_ = std::jthread( [this, request, download]() { prepareOnboarding( request, download ); } );
    }

    void SessionProcess::prepareOnboarding( Deployment::Request request, bool download )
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
        // chat (walk, 2026-12-01: started with no chat or project named, Mila opens
        // on the Workspace).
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
        conversation_title_marked_ = false;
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

        // Every later chat is told the name, so outside words may not have put it there (AssistantPersonRecord.md 3.1).
        if ( const std::vector<std::string> had_read = outsideWords(); !had_read.empty() )
        {
            const nlohmann::json from = { { "conversation", conversation_id_ }, { "title", conversation_title_ } };

            try
            {
                person_record_.add( std::format( "Wants to be called {}", name ), "said", from, settings_.model, had_read, name );
                sendState();
            }
            catch ( const std::exception& failure )
            {
                return std::format( "Nothing was saved: {}.", failure.what() );
            }

            return "The name waits for the user to keep it, in Settings under About you, because this chat has read something "
                "from outside. Say so in a sentence.";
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
            const nlohmann::json kept = person_record_.add( text, kind, from, settings_.model, outsideWords() );
            sendState();

            if ( kept.value( "state", std::string{} ) == "waiting" )
            {
                return "This waits for the user to keep it, in Settings under About you, because this chat has read something "
                    "from outside. No other chat is told it until then. Go on with what you were doing.";
            }

            // The chat's own turns hold it from here; later chats are given it with the record (AssistantPersonRecord.md 4).
            return kept.value( "kind", std::string{} ) == kind
                ? std::format( "Kept as {}; the user can see and delete it in Settings. Go on with what you were doing.",
                    kind == "said" ? "something they said" : "your conclusion" )
                : "Already kept. Go on with what you were doing.";
        }
        catch ( const std::invalid_argument& refused )
        {
            return std::format( "{}: {}. Give one short statement about the user, and kind said or inferred.",
                kNothingKept, refused.what() );
        }
        catch ( const std::exception& failure )
        {
            return std::format( "{}: {}.", kNothingKept, failure.what() );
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
            if ( !forgetRemembered( id ) )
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

    bool SessionProcess::forgetRemembered( const std::string& id )
    {
        const std::vector<nlohmann::json> entries = person_record_.entries();
        const bool milas = std::ranges::any_of( entries, [&id]( const nlohmann::json& entry )
            {
                return entry.value( "id", std::string{} ) == id && entry.value( "by", std::string{} ) != "person";
            } );

        if ( !person_record_.remove( id ) )
        {
            return false;
        }

        // Without its words: they are gone, and Mila is told only that something was removed.
        if ( milas )
        {
            recordEvent( { { "kind", "person.removed" } } );
        }

        return true;
    }

    void SessionProcess::keepAboutPerson( const nlohmann::json& request )
    {
        try
        {
            const std::optional<nlohmann::json> kept = person_record_.keep( request.value( "id", std::string{} ) );

            if ( !kept )
            {
                sendError( "That entry is no longer waiting.", "settings" );

                return;
            }

            if ( kept->contains( "name" ) )
            {
                settings_.person_name = kept->value( "name", settings_.person_name );
                saveSettings();
                tools_changed_for_next_turn_ = true;
            }

            recordEvent( { { "kind", "person.kept" } } );
            sendState();
            sendActivity( {} );
        }
        catch ( const std::exception& failure )
        {
            sendError( std::format( "That could not be kept: {}", failure.what() ), "settings" );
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
        // chat that takes no more messages (walk, 2026-12-06).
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
        // Kept as the record of the setup, under its own name (2026-11-29: the setup hands off to a new
        // chat, or a chat in a project).
        conversation_ended_ = timestamp();
        saveConversation();
        sendConversations();
    }
}
