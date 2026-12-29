/**
 * @file SessionProcess.Settings.cpp
 * @brief Settings, the licence, the template's variables and attachments.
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
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;
    using Mila::Dnn::Conversation::Role;
    using Mila::Dnn::Conversation::ToolCall;
    using Mila::Dnn::Conversation::Turn;
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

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
            const std::optional<dim_t> previous = settings_.context_length;
            settings_.context_length.reset();

            if ( !model_.resident() )
            {
                saveSettings();
                send( "info", { { "text", "Context set to auto; it is measured when a model loads." } } );

                return;
            }

            // Measured again: the card's free memory may have changed since the model loaded.
            // The cache it was loaded with stays: a context changes, the harness's choice for the model does not.
            Deployment::Request automatic = requestFor( loaded_quantization_ );
            automatic.withKvCacheCompression( model_.request().getKvCacheCompression() );
            reopen( automatic, " (auto)" );

            // Refused, the model is back at the length the person had set, and so is the setting: left automatic, the
            // next start would refuse the model.
            if ( !model_.resident() || !model_.request().isContextLengthAutomatic() )
            {
                settings_.context_length = previous;
            }

            saveSettings();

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
        const dim_t held = agent.promptTokens();

        if ( length <= held )
        {
            sendError( std::format( "This conversation is already {} tokens, so a context of {} has no room to "
                "answer. Start a new conversation, or choose a longer context.", held, length ), "settings" );

            return;
        }

        const std::optional<dim_t> previous = settings_.context_length;
        settings_.context_length = length;

        Deployment::Request request = requestFor( loaded_quantization_ );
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
            handlers_.erase( std::string( ProgramTool::kName ) );
            handlers_.erase( std::string( ProgramTool::kResultName ) );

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

        // Offered only where the container runs a program with a window beside Mila: Windows, for now
        // (AssistantWindowPrograms.md 8).
        if ( container_->runsWindowPrograms() )
        {
            // Called on the reply's thread, which is the only one that changes the chat in use.
            registerTool( std::string( ProgramTool::kName ), ProgramTool::needs(),
                [this]( const std::string& arguments, const Mila::Agents::ToolGrant& grant, std::stop_token )
                {
                    const std::string chat = conversation_id_;

                    return ProgramTool::run( arguments, grant, window_runs_, chat,
                        [this, chat]( const WindowRuns::Named& named, const Mila::Agents::ProgramResult* result, std::string_view problem )
                        {
                            program_results_.closed( chat, named.path, ProgramTool::ending( result, problem, named.name ) );
                            queue_.push( { { "type", kProgramClosed }, { "chat", chat }, { "name", named.name } } );
                        },
                        [this]( const std::filesystem::path& script )
                        {
                            return ProgramSetup::windowInterpreter( script, programs_.folders );
                        } );
                } );

            // Reads only what run_program's own call already brought in, whose result exposed the chat.
            registerTool( std::string( ProgramTool::kResultName ), Mila::Agents::ToolNeeds{},
                [this]( const std::string& arguments, const Mila::Agents::ToolGrant&, std::stop_token )
                {
                    return ProgramTool::result( arguments, program_results_, window_runs_, conversation_id_ );
                } );
        } else {
            handlers_.erase( std::string( ProgramTool::kName ) );
            handlers_.erase( std::string( ProgramTool::kResultName ) );
        }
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

    void SessionProcess::addAttachment( const nlohmann::json& request )
    {
        const std::string id = request.value( "attachment_id", std::string{} );
        const std::string name = request.value( "name", std::string{} );

        const auto refuse = [&]( std::string reason )
            {
                send( "attachment.refused", { { "attachment_id", id }, { "reason", std::move( reason ) } } );
            };

        std::string model;
        bool reads_pictures = false;

        {
            const std::lock_guard<std::mutex> lock( picture_model_mutex_ );
            model = picture_model_;
            reads_pictures = picture_model_reads_;
        }

        if ( model.empty() )
        {
            refuse( "No model is loaded to read it." );

            return;
        }

        if ( request.value( "kind", std::string{} ) != "image" )
        {
            refuse( "Only pictures can be attached: PNG, JPEG, WebP and HEIC." );

            return;
        }

        if ( !reads_pictures )
        {
            refuse( std::format( "{} cannot take pictures.", model ) );

            return;
        }

        const auto opened = attached_pictures_.attach( id, Mila::Core::pathFromUtf8( request.value( "path", std::string{} ) ), name,
            sourceNamed( request.value( "source", std::string( "attached" ) ) ) );

        if ( !opened.has_value() )
        {
            refuse( opened.error() );

            return;
        }

        send( "attachment.accepted", { { "attachment_id", id }, { "kind", "image" }, { "name", name },
            { "size_bytes", opened->bytes().size() }, { "width", opened->width }, { "height", opened->height } } );
    }

    std::expected<Content, std::string> SessionProcess::messageContent( const nlohmann::json& request )
    {
        if ( !request.contains( "parts" ) || !request[ "parts" ].is_array() )
        {
            return Content( request.value( "text", std::string{} ),
                request.value( "app", false ) ? ContentSource::Program : ContentSource::Typed );
        }

        Content content;

        for ( const nlohmann::json& part : request[ "parts" ] )
        {
            const std::string type = part.is_object() ? part.value( "type", std::string{} ) : std::string{};

            if ( type == "text" )
            {
                content.add( Content::Text( part.value( "text", std::string{} ), sourceNamed( part.value( "source", std::string{} ) ) ) );
            }
            else if ( type == "image" )
            {
                std::optional<Content::Image> picture = attached_pictures_.find( part.value( "attachment_id", std::string{} ) );

                if ( !picture.has_value() )
                {
                    return std::unexpected( std::string( "A picture in your message is no longer attached. Attach it again, then send it." ) );
                }

                content.add( std::move( *picture ) );
            }
        }

        if ( content.empty() )
        {
            return std::unexpected( std::string( "Your message is empty." ) );
        }

        if ( !content.images().empty() && !model_.agent().model().model().readsImages() )
        {
            return std::unexpected( std::format( "{} cannot take pictures. Take the picture out, or choose another model.", model_.name() ) );
        }

        return content;
    }
}
