/**
 * @file Assistant.Models.ixx
 * @brief The work of Settings' Models in the store and at the publisher, the planner's suggestion among the published
 *        models, and the sentences said when a model will not open.
 */

export module Assistant.Models;

import std;
import nlohmann.json;
import Mila;

namespace Mila::Assistant
{
    using Mila::Dnn::WeightQuantization;
    using Mila::Deployment::DeploymentRefusal;
    using Mila::Deployment::DeviceShortfall;
    using Mila::Deployment::InstalledModel;

    /// A size as the models view shows it.
    export inline std::string formatBytes( std::uint64_t bytes )
    {
        constexpr double kGigabyte = 1024.0 * 1024.0 * 1024.0;
        constexpr double kMegabyte = 1024.0 * 1024.0;

        if ( bytes >= static_cast<std::uint64_t>( kGigabyte ) )
        {
            return std::format( "{:.2f} GB", static_cast<double>( bytes ) / kGigabyte );
        }

        return std::format( "{:.1f} MB", static_cast<double>( bytes ) / kMegabyte );
    }

    /// A weight format by the word the models view uses for it.
    export constexpr std::string_view quantizationWord( WeightQuantization quantization ) noexcept
    {
        switch ( quantization )
        {
            case WeightQuantization::FP8: return "fp8";
            case WeightQuantization::FP4: return "fp4";
            case WeightQuantization::Q4_0: return "q4_0";
            case WeightQuantization::Q4_0Q8_0: return "q4_0-q8_0";
            case WeightQuantization::Plan: return "cb2-3";
            case WeightQuantization::Fp4Codebook3: return "fp4-cb3";
            case WeightQuantization::None: return "none";
        }

        return "none";
    }

    /// A quantization a load may ask for (MilaAssistant.md 4.2), or nothing for any other word.
    export constexpr std::optional<WeightQuantization> parseLoadQuantization( std::string_view word ) noexcept
    {
        if ( word == "none" ) return WeightQuantization::None;
        if ( word == "fp8" ) return WeightQuantization::FP8;
        if ( word == "fp4" ) return WeightQuantization::FP4;
        if ( word == "q4_0" ) return WeightQuantization::Q4_0;
        if ( word == "q4_0-q8_0" ) return WeightQuantization::Q4_0Q8_0;

        return std::nullopt;
    }

    /// Every installed model, as `models.list` carries it.
    export inline nlohmann::json installedModels()
    {
        nlohmann::json installed = nlohmann::json::array();

        for ( const InstalledModel& model : InstalledModel::list() )
        {
            const std::optional<WeightQuantization> stored = model.storedWeightQuantization();

            std::string family = Mila::Dnn::toString( model.family() );
            std::ranges::transform( family, family.begin(), []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );

            installed.push_back( {
                { "name", model.name() },
                { "display_name", model.stored().record.display_name },
                { "size_bytes", model.stored().bytes_on_disk },
                { "quantization", stored ? std::string( quantizationWord( *stored ) ) : model.stored().record.weight_quantization },
                { "family", family } } );
        }

        return installed;
    }

    /// An installed model's name for a person to read: its display name, or its name when its manifest declared none.
    export inline std::string displayName( const std::string& name )
    {
        const std::optional<InstalledModel> installed = InstalledModel::find( name );

        if ( !installed || installed->stored().record.display_name.empty() )
        {
            return name;
        }

        return installed->stored().record.display_name;
    }

    export inline std::string refusalText( const Mila::Deployment::OpenRefusal& refusal );
    export inline std::string refusalText( const DeploymentRefusal& refusal, bool quantizable );

    /// Why a published model is not suggested for this computer, said to the person; empty when it is suggestable.
    std::string whyNotSuggested( const Mila::Deployment::PublishedModelFit& fit )
    {
        using Reason = Mila::Deployment::OpenRefusal::Reason;

        // Not installed, so the installed model's repair -- remove it, install it again -- is not what to say.
        if ( fit.refusal && fit.refusal->reason == Reason::ChatTemplateNotRecorded )
            return "As published, it does not say which version of its model it is, so this version of Mila cannot run it.";

        if ( fit.refusal )
            return refusalText( *fit.refusal );

        if ( fit.shortfall )
            return refusalText( *fit.shortfall, false );

        if ( !fit.unplanned.empty() )
        {
            // The library's reason is a developer's sentence; it goes to the window's log, not the screen.
            std::cerr << std::format( "Could not plan {}: {}\n", fit.model.name(), fit.unplanned );

            return "This version of Mila cannot run it as published.";
        }

        if ( !fit.suggestable() )
            return "It is a base model, which does not take turns in a conversation.";

        return {};
    }

    /**
     * @brief Every model the publisher offers, as `models.list` carries it, and the one suggested for this computer,
     *        which is also the one the setup installs (`onboarding`).
     *
     * Each is planned on this computer for the request given (Specifications/Apps/AssistantOnboarding.md), ranked by
     * the library, and the first it can suggest is named; each costs two small reads of its weights the first time.
     * Asked with no account, so a token found on this computer does not tie the request to the person (4.2).
     *
     * @throws std::exception when the publisher cannot be listed at all.
     */
    export inline nlohmann::json publishedModels( const Mila::Deployment::DeploymentRequest& request )
    {
        nlohmann::json listed = { { "models", nlohmann::json::array() }, { "suggested", nullptr }, { "onboarding", nullptr } };

        if constexpr ( !Mila::Networking::kHttpTransportAvailable )
        {
            return listed;
        }

        const std::string owner( Mila::Distribution::kDefaultHubOwner );
        const auto hub = Mila::Distribution::makeAnonymousModelHub();
        const auto installed = Mila::Distribution::ModelStore{}.list();
        // Each priced with both caches, and planned with the one the harness chooses for it (chooseKvCache),
        // then ranked as the library ranks, so a model measured agentic with the FP8 cache is suggested as it runs. An
        // automatic context is asked for at the agentic depth first, as the session's load asks (chooseDeployment), and a
        // model neither cache takes there is listed at the most that fits.
        const bool automatic = request.isContextLengthAutomatic();
        Mila::Deployment::DeploymentRequest deep = request;

        if ( automatic )
        {
            deep.withAutomaticContextLength( Mila::Deployment::kAgenticContextLength );
        }

        Mila::Deployment::DeploymentRequest compressed = deep;
        compressed.withKvCacheCompression( Mila::Dnn::KvCacheCompression::FP8 );

        std::vector<Mila::Deployment::PublishedModelFit> plain = Mila::Deployment::planPublishedModels( *hub, owner, request );

        // Host memory the system was found to pin for these, which the next plans, made at once, do not read again.
        Mila::Deployment::PinnableHostMemory pinnable = request.getPinnableHostMemory();

        for ( const Mila::Deployment::PublishedModelFit& fit : plain )
        {
            if ( fit.plans && fit.plans->best().reading().pinnable_host.bytes > pinnable.bytes )
                pinnable = fit.plans->best().reading().pinnable_host;
        }

        deep.withPinnableHostMemory( pinnable );
        compressed.withPinnableHostMemory( pinnable );

        std::vector<Mila::Deployment::PublishedModelFit> deep_plain = automatic
            ? Mila::Deployment::planPublishedModels( *hub, owner, deep )
            : std::vector<Mila::Deployment::PublishedModelFit>{};
        std::vector<Mila::Deployment::PublishedModelFit> with_fp8 = Mila::Deployment::planPublishedModels( *hub, owner, compressed );
        std::vector<Mila::Deployment::PublishedModelFit> fits;
        std::set<std::string> fp8_chosen;

        const auto bestOf = []( const Mila::Deployment::PublishedModelFit& fit ) -> std::optional<Mila::Deployment::KvCachePrice>
            {
                return fit.plans ? std::optional( Mila::Deployment::KvCachePrice::of( fit.plans->best() ) ) : std::nullopt;
            };

        const auto named = []( std::vector<Mila::Deployment::PublishedModelFit>& among, const std::string& name )
            {
                return std::ranges::find_if( among,
                    [&name]( const Mila::Deployment::PublishedModelFit& candidate ) { return candidate.model.name() == name; } );
            };

        for ( Mila::Deployment::PublishedModelFit& fit : plain )
        {
            const auto at_depth = named( deep_plain, fit.model.name() );
            const bool reaches_depth = at_depth != deep_plain.end() && at_depth->plans;
            const std::optional<Mila::Deployment::KvCachePrice> uncompressed = !automatic ? bestOf( fit )
                : reaches_depth ? bestOf( *at_depth ) : std::nullopt;
            const auto other = named( with_fp8, fit.model.name() );

            if ( other != with_fp8.end()
                && Mila::Deployment::chooseKvCache( uncompressed, bestOf( *other ) ) == Mila::Dnn::KvCacheCompression::FP8 )
            {
                fp8_chosen.insert( other->model.name() );
                fits.push_back( std::move( *other ) );

                continue;
            }

            fits.push_back( std::move( reaches_depth ? *at_depth : fit ) );
        }

        Mila::Deployment::rankPublishedModels( fits );

        for ( const auto& fit : fits )
        {
            const auto& manifest = fit.model.manifest();
            std::string quantization;

            if ( manifest )
            {
                const auto parsed = Mila::Dnn::parseWeightQuantization( manifest->weight_quantization );
                quantization = parsed ? std::string( quantizationWord( *parsed ) ) : manifest->weight_quantization;
            }

            const bool is_installed = std::ranges::any_of( installed,
                [&fit]( const auto& stored ) { return stored.record.name == fit.model.name(); } );

            nlohmann::json modalities = nlohmann::json::array();

            if ( manifest )
            {
                for ( const std::string& modality : manifest->capabilities.modalities )
                {
                    modalities.push_back( modality );
                }
            }

            nlohmann::json entry = {
                { "name", fit.model.name() },
                { "display_name", manifest ? manifest->display_name : std::string{} },
                { "size_bytes", fit.model.downloadBytes() },
                { "quantization", quantization },
                { "installed", is_installed },
                { "license", manifest ? manifest->license : std::string{} },
                { "agentic", manifest && manifest->capabilities.agentic },
                { "onboarding", manifest && manifest->capabilities.onboarding },
                { "thinking", manifest && manifest->capabilities.thinking },
                { "tools", manifest && manifest->capabilities.tools },
                { "modalities", std::move( modalities ) },
                { "fits", fit.suggestable() },
                { "agentic_here", fit.agenticHere() },
                { "context_length", fit.plans ? nlohmann::json( fit.plans->best().contextLength() ) : nlohmann::json( nullptr ) },
                { "kv_cache", fp8_chosen.contains( fit.model.name() ) ? "fp8" : "none" },
                { "why_not", nullptr } };

            const std::string why_not = whyNotSuggested( fit );

            if ( !why_not.empty() )
            {
                entry[ "why_not" ] = why_not;
            }

            if ( listed[ "suggested" ].is_null() && fit.suggestable() )
            {
                listed[ "suggested" ] = fit.model.name();
            }

            listed[ "models" ].push_back( std::move( entry ) );
        }

        // The setup downloads the suggestion itself, and the interview runs on it (AssistantOnboarding.md 4.4, round 13).
        listed[ "onboarding" ] = listed[ "suggested" ];

        return listed;
    }

    /**
     * @brief Install a published model by name, reporting each file's bytes as they arrive.
     *
     * @param progress Called with a file's bytes so far and its size, zero when the hub does not say, the bytes an
     *        earlier install kept counted as they are checked; returning false stops the install.
     * @param discard Asked once an install has stopped or failed: true deletes what it downloaded, as for a Cancel,
     *        and false keeps it for the next install of the model to continue from.
     * @return What to tell the person: what was installed, and its licence when it has one.
     * @throws std::exception when the install fails or is stopped; no record is written, so nothing looks installed.
     */
    export inline std::vector<std::string> installModel( const std::string& name,
        const std::function<bool( std::uint64_t received, std::uint64_t total )>& progress,
        const std::function<bool()>& discard )
    {
        if constexpr ( !Mila::Networking::kHttpTransportAvailable )
        {
            throw std::runtime_error( "this build of Mila cannot download" );
        }

        Mila::Distribution::ModelStore store;

        const auto hub = Mila::Distribution::makeAnonymousModelHub( [&progress]( std::uint64_t received, std::uint64_t total )
            {
                return progress( received, total );
            } );

        Mila::Distribution::ModelResolver resolver( store, *hub, progress );
        std::optional<Mila::Distribution::StoredModel> installed;

        try
        {
            installed = resolver.pull( name, std::string( Mila::Distribution::kDefaultHubOwner ) );
        }
        catch ( ... )
        {
            if ( discard() )
            {
                resolver.discardUnfinished();
            }

            throw;
        }

        const auto& pulled = *installed;

        std::vector<std::string> lines;
        const std::string& shown = pulled.record.display_name.empty() ? pulled.record.name : pulled.record.display_name;
        lines.push_back( std::format( "Installed {} ({}).", shown, formatBytes( pulled.bytes_on_disk ) ) );

        if ( !pulled.record.license.empty() )
        {
            lines.push_back( std::format( "License: {}. The terms are published with the model.", pulled.record.license ) );
        }

        return lines;
    }

    /**
     * @brief Remove an installed model, deleting only the files no other installed model shares.
     *
     * @return What to tell the person, the first line saying whether it was removed.
     */
    export inline std::vector<std::string> removeModel( const std::string& requested_name )
    {
        Mila::Distribution::ModelStore store;

        const std::optional<InstalledModel> installed = InstalledModel::find( requested_name, store );
        const std::string name = installed ? installed->name() : requested_name;
        const auto report = store.remove( name );

        std::vector<std::string> lines;

        if ( report.records_removed == 0 && report.retained.empty() )
        {
            lines.push_back( std::format( "{} is not installed.", name ) );

            return lines;
        }

        if ( report.records_removed == 0 )
        {
            lines.push_back( std::format( "{} was not removed: some of its files are in use. Close whatever has it loaded, "
                "then remove it again.", name ) );
        } else {
            lines.push_back( std::format( "Removed {}, {} freed.", name, formatBytes( report.bytes_reclaimed ) ) );
        }

        if ( report.records_removed == 1 && report.blobs_removed == 0 && report.unreadable_records.empty() )
        {
            lines.push_back( "Its files are shared with another installed model, so none were deleted." );
        }

        for ( const auto& retained : report.retained )
        {
            lines.push_back( std::format( "Could not delete {}, which may be in use.", retained ) );
        }

        return lines;
    }

    /// Why a model will not open, said to the person: the library's reason, and what to do where there is something.
    export inline std::string refusalText( const Mila::Deployment::OpenRefusal& refusal )
    {
        std::string text = refusal.detail;

        if ( !text.empty() )
        {
            text.front() = static_cast<char>( std::toupper( static_cast<unsigned char>( text.front() ) ) );
        }

        if ( !text.ends_with( '.' ) )
        {
            text += '.';
        }

        if ( refusal.reason == Mila::Deployment::OpenRefusal::Reason::FilesMissing
            || refusal.reason == Mila::Deployment::OpenRefusal::Reason::ChatTemplateNotRecorded )
        {
            text += " Remove it and install it again.";
        }

        return text;
    }

    /**
     * @brief Why a model does not fit the card, said to the person.
     *
     * @param quantizable Whether its weights are full precision, so quantized as they load they would need less.
     */
    export inline std::string refusalText( const DeploymentRefusal& refusal, bool quantizable )
    {
        if ( refusal.reason() == DeploymentRefusal::Reason::AllowedDeviceAbsent && !refusal.absent().empty() )
            return std::format( "This computer has no GPU {}.", refusal.absent().front() );

        // The session allows one GPU, so a refusal that planned anything planned exactly that one.
        if ( refusal.shortfalls().empty() )
            return "This computer has no GPU Mila can use.";

        const DeviceShortfall& shortfall = refusal.shortfalls().front();
        const std::string free = formatBytes( shortfall.reading().free_bytes );

        switch ( shortfall.reason() )
        {
            case DeviceShortfall::Reason::WeightsExceedDevice:
                return std::format( "Its weights need {} and this GPU has {} free.{}",
                    formatBytes( shortfall.footprint().device_parameter_bytes ), free,
                    quantizable ? std::string( " Quantized to fp4 as it loads, it needs less." ) : std::string{} );

            case DeviceShortfall::Reason::FixedContextDoesNotFit:
                return std::format( "A context of {} needs {} and this GPU has {} free. An automatic context picks the "
                    "longest that fits.", shortfall.contextLength(), formatBytes( shortfall.footprint().totalDeviceBytes() ), free );

            case DeviceShortfall::Reason::NothingAboveTheFloorFits:
                return std::format( "Even a context of {} needs {} and this GPU has {} free.",
                    shortfall.contextLength(), formatBytes( shortfall.footprint().totalDeviceBytes() ), free );

            case DeviceShortfall::Reason::DeviceDoesNotReportMemory:
                return "This GPU does not report its memory, so no context can be measured for it. Choose one yourself.";

            case DeviceShortfall::Reason::HostMemoryDoesNotFit:
                return std::format( "A context of {} needs {} of this computer's memory set aside for the GPU, and it can "
                    "set aside {}.", shortfall.contextLength(), formatBytes( shortfall.pinnedBytes() ),
                    formatBytes( shortfall.reading().pinnable_host.bytes ) );
        }

        return refusal.toString();
    }
}
