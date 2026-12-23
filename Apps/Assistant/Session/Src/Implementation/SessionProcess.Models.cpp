/**
 * @file SessionProcess.Models.cpp
 * @brief Models: opened, switched, installed and removed.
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
import Assistant.KvCachePrice;
import Assistant.ChosenDeployment;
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
    using Mila::Deployment::DeploymentPlan;
    using Mila::Deployment::DeploymentRequest;
    using Mila::Deployment::DeploymentRefusedError;
    using Mila::Deployment::InstalledModel;
    using Mila::Agents::AgentEvent;
    using Mila::Agents::ToolAnswer;
    using namespace SessionProcessDetail;

    DeploymentRequest SessionProcess::requestFor( std::optional<WeightQuantization> quantization ) const
    {
        DeploymentRequest request;
        request.withAllowedDevices( devices_ )
            .withKvCacheCompression( Mila::Dnn::KvCacheCompression::None );

        if ( settings_.pinnable_host_version == Mila::getAPIVersion().toString() )
        {
            request.withPinnableHostMemory( settings_.pinnable_host );
        }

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

    ChosenDeployment SessionProcess::requestForModel( const std::string& name, std::optional<WeightQuantization> quantization )
    {
        const DeploymentRequest uncompressed = requestFor( quantization );
        DeploymentRequest compressed = uncompressed;
        compressed.withKvCacheCompression( Mila::Dnn::KvCacheCompression::FP8 );

        // What each format's best plan gives on the card as it is free now, which is what the load gets, so the caller
        // releases a resident model first; nothing when it fits nowhere, or the model cannot be priced, which its load
        // says. Planning on the whole card is no guide: it priced the 26B-A4B uncompressed at 95,232 where its load got
        // 37,888 (round 12's run).
        const auto best = [this, &name]( const DeploymentRequest& request, std::string_view format ) -> std::optional<DeploymentPlan>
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

                    return planned->best();
                }
                catch ( const std::exception& error )
                {
                    send( "log", { { "level", "info" }, { "text", std::format( "{} with the {} cache could not be priced: {}", name, format,
                        error.what() ) } } );

                    return std::nullopt;
                }
            };

        const auto described = []( const std::optional<DeploymentPlan>& plan ) -> std::string
            {
                if ( !plan )
                    return "none";

                return plan->expertsOnDevice()
                    ? std::format( "{} with {} experts a layer on the device", plan->contextLength(), *plan->expertsOnDevice() )
                    : std::to_string( plan->contextLength() );
            };

        const auto fp8Chosen = []( const std::optional<DeploymentPlan>& uncompressed_plan, const std::optional<DeploymentPlan>& fp8_plan )
            {
                const auto price = []( const std::optional<DeploymentPlan>& plan )
                    { return plan ? std::optional<KvCachePrice>( KvCachePrice::of( *plan ) ) : std::nullopt; };

                return chooseKvCache( price( uncompressed_plan ), price( fp8_plan ) ) == Mila::Dnn::KvCacheCompression::FP8;
            };

        // Host memory the first plan found the system to pin: the second, made at once, does not read it again.
        const auto readBy = [&uncompressed]( const std::optional<DeploymentPlan>& plan )
            {
                return plan && plan->reading().pinnable_host.bytes != 0
                    ? plan->reading().pinnable_host : uncompressed.getPinnableHostMemory();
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

            const std::optional<DeploymentPlan> plain = best( deep, "uncompressed" );

            // Only a model whose experts are split gains by a smaller cache here, so no other is priced twice.
            if ( plain && !plain->expertsOnDevice() )
            {
                send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}; runs with it", name,
                    described( plain ) ) } } );

                return { deep, plain };
            }

            const std::optional<DeploymentPlan> fp8 = best(
                DeploymentRequest( deep_fp8 ).withPinnableHostMemory( readBy( plain ) ), "FP8" );
            const bool chosen = fp8Chosen( plain, fp8 );

            send( "log", { { "level", "info" }, { "text", std::format( "{}: at {} or more, uncompressed cache {}, FP8 cache {}; runs "
                "with the {} cache", name, Mila::Deployment::kAgenticContextLength, described( plain ), described( fp8 ),
                chosen ? "FP8" : "uncompressed" ) } } );

            if ( chosen )
                return { deep_fp8, fp8 };

            // Neither reaches the depth: the load plans the most that fits.
            return plain ? ChosenDeployment{ deep, plain } : ChosenDeployment{ uncompressed, std::nullopt };
        }

        const std::optional<DeploymentPlan> plain = best( uncompressed, "uncompressed" );

        // A model the uncompressed cache already takes to the agentic depth, no expert left off the device, is not priced
        // twice.
        if ( plain && plain->contextLength() >= Mila::Deployment::kAgenticContextLength && !plain->expertsOnDevice() )
        {
            send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}; runs with it", name,
                described( plain ) ) } } );

            return { uncompressed, plain };
        }

        const std::optional<DeploymentPlan> fp8 = best(
            DeploymentRequest( compressed ).withPinnableHostMemory( readBy( plain ) ), "FP8" );
        const bool chosen = fp8Chosen( plain, fp8 );

        send( "log", { { "level", "info" }, { "text", std::format( "{}: uncompressed cache {}, FP8 cache {}; runs with the {} cache",
            name, described( plain ), described( fp8 ),
            chosen ? "FP8" : "uncompressed" ) } } );

        return chosen ? ChosenDeployment{ compressed, fp8 } : ChosenDeployment{ uncompressed, plain };
    }

    void SessionProcess::openRemembered()
    {
        const ChosenDeployment chosen = requestForModel( settings_.model, std::nullopt );

        if ( auto refusal = Mila::Agents::Agent::check( settings_.model, chosen.request ) )
        {
            no_model_reason_ = refusalText( *refusal );

            return;
        }

        work_ = Work::Load;
        open( settings_.model, std::nullopt, chosen.request, chosen.plan );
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

        const ChosenDeployment chosen = requestForModel( name, quantization );

        if ( !open( name, quantization, chosen.request, chosen.plan ) )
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

    bool SessionProcess::open( const std::string& name, std::optional<WeightQuantization> quantization, const DeploymentRequest& request,
        const std::optional<DeploymentPlan>& plan )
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
            try
            {
                model_.open( name, request, plan );
            }
            catch ( const std::bad_alloc& )
            {
                // The host memory it was planned on was read by an earlier load, and this computer may have less to pin
                // now: read again, once, and planned on that.
                if ( request.getPinnableHostMemory().bytes == 0 )
                    throw;

                settings_.pinnable_host = {};
                send( "log", { { "level", "info" }, { "text", std::format( "{} ran out of memory on a plan from an earlier "
                    "reading of host memory; planned again", name ) } } );
                model_.open( name, DeploymentRequest( request ).withPinnableHostMemory( {} ) );
            }

            if ( const auto& found = model_.agent().plan().reading().pinnable_host; found.bytes != 0 )
            {
                settings_.pinnable_host = found;
                settings_.pinnable_host_version = Mila::getAPIVersion().toString();
            }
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
}
