/**
 * @file DeploymentChoice.cpp
 * @brief The bodies of chooseDeployment: a model planned with each KV cache, with its draft model and without, and the
 *        plans compared. The interface is DeploymentChoice.ixx.
 */

module Deployment.DeploymentChoice;

import std;
import Dnn.ImageWeightsPlacement;
import Dnn.KvCacheCompression;
import Deployment.ChosenDeployment;
import Deployment.DeviceReadings;
import Deployment.InstalledModel;
import Deployment.ModelHandle;
import Deployment.Plan;
import Deployment.PlanMerit;
import Deployment.Plans;
import Deployment.Preferences;
import Deployment.Refusal;
import Deployment.Request;
import Deployment.SpeculativeDecode;
import Distribution.ModelStore;

namespace Mila::Deployment
{
    using Mila::Dnn::ImageWeightsPlacement;
    using Mila::Dnn::KvCacheCompression;

    namespace
    {
        /// The best plan for one request, and the words for it.
        struct Priced
        {
            std::optional<Plan> plan;
            std::string account;

            /// Whether the request could be planned and did not fit, where it otherwise could not be planned at all.
            bool refused{ false };
        };

        std::string describe( const Plan& plan )
        {
            std::string words = std::format( "{} at a chunk of {}", plan.contextLength(), plan.prefillChunkRows() );

            if ( plan.expertsOnDevice() )
                words += std::format( " with {} experts a layer on the device", *plan.expertsOnDevice() );

            if ( plan.imageWeights() )
                words += std::format( ", its image weights in {}", imageWeightsPlacementName( plan.imageWeightsPlacement() ) );

            return words;
        }

        std::string nameOf( const Request& request )
        {
            std::string name = request.getKvCacheCompression() == KvCacheCompression::FP8 ? "FP8 cache" : "uncompressed cache";

            if ( const auto& draft = request.getSpeculativeDecode() )
                name += std::format( " and its draft model, {} tokens a round", draft->draft_tokens );

            return name;
        }

        Priced priceWith( const PlanModel& plan, const Request& request )
        {
            try
            {
                const auto planned = plan( request );

                if ( !planned )
                    return { std::nullopt, std::format( "none ({})", planned.error().toString() ), true };

                return { planned->best(), describe( planned->best() ) };
            }
            catch ( const std::exception& error )
            {
                return { std::nullopt, std::format( "none ({})", error.what() ) };
            }
        }

        /// Whether a plan has all the context and chunk there is, and no experts or image weights that another choice could bring to the device.
        bool hasEverything( const Plan& plan ) noexcept
        {
            const bool longest = plan.contextLimitedBy() == Plan::ContextLimit::FixedByCaller
                || plan.contextLimitedBy() == Plan::ContextLimit::TrainedMaximum;

            const bool images_wait_in_host = plan.imageWeights() && plan.imageWeightsPlacement() == ImageWeightsPlacement::Host;

            return longest && !plan.prefillChunking().isMemoryConstrained() && !plan.expertsOnDevice() && !images_wait_in_host;
        }

        /// Every deployment left open, the one of most merit first where all of them fit alike.
        std::vector<Request> candidatesFor( const Request& request, const Preferences& preferences,
            const std::optional<SpeculativeDecode>& draft )
        {
            std::vector<KvCacheCompression> caches{ KvCacheCompression::None, KvCacheCompression::FP8 };

            if ( preferences.kv_cache )
                caches = { *preferences.kv_cache };

            std::vector<Request> candidates;

            for ( const KvCacheCompression cache : caches )
            {
                Request with_cache = request;
                with_cache.withKvCacheCompression( cache );

                if ( draft && preferences.draft_model && !request.getSpeculativeDecode() )
                    candidates.push_back( Request( with_cache ).withSpeculativeDecode( draft->draft_model, draft->draft_tokens ) );

                candidates.push_back( std::move( with_cache ) );
            }

            return candidates;
        }
    }

    ChosenDeployment chooseDeployment( const Request& request, const PlanModel& plan,
        const Preferences& preferences, const std::optional<SpeculativeDecode>& draft )
    {
        ChosenDeployment chosen{ request, std::nullopt, {} };
        chosen.request.withKvCacheCompression( preferences.kv_cache.value_or( KvCacheCompression::None ) );
        std::string account;

        const std::vector<Request> candidates = candidatesFor( request, preferences, draft );

        for ( const Request& candidate : candidates )
        {
            Priced priced = priceWith( plan, candidate );
            account += std::format( "{}: {}; ", nameOf( candidate ), priced.account );

            // Where nothing fits, the load is left the last of them, which needs the least, so its refusal says how much.
            if ( priced.refused && !chosen.plan )
                chosen.request = candidate;

            if ( !priced.plan || ( chosen.plan && PlanMerit::of( *priced.plan ) <= PlanMerit::of( *chosen.plan ) ) )
                continue;

            chosen.request = candidate;
            chosen.plan = std::move( priced.plan );

            if ( &candidate == &candidates.front() && hasEverything( *chosen.plan ) )
                break;
        }

        chosen.account = account + ( chosen.plan ? "runs with the " + nameOf( chosen.request ) : "fits with neither" );

        return chosen;
    }

    ChosenDeployment chooseDeployment( std::string_view name, const Request& request,
        const Preferences& preferences, const Mila::Distribution::ModelStore& store )
    {
        const std::optional<InstalledModel> installed = InstalledModel::find( name, store );
        DeviceReadings readings;

        return chooseDeployment( request,
            [&]( const Request& asked ) { return ModelHandle::planFor( name, asked, readings, store ); }, preferences,
            installed && preferences.draft_model ? installed->speculativeDecode() : std::nullopt );
    }
}
