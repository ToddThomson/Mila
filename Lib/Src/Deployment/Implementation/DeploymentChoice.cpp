/**
 * @file DeploymentChoice.cpp
 * @brief The bodies of chooseDeployment: a model priced with each KV cache it could run with, then with its draft model.
 *        The interface is DeploymentChoice.ixx.
 */

module Deployment.DeploymentChoice;

import std;
import Dnn.KvCacheCompression;
import Dnn.TensorTypes;
import Deployment.AllowedDevices;
import Deployment.ChosenDeployment;
import Deployment.DeploymentPlan;
import Deployment.DeploymentPlans;
import Deployment.DeploymentPreferences;
import Deployment.DeploymentRefusal;
import Deployment.DeploymentRequest;
import Deployment.InstalledModel;
import Deployment.KvCacheChoice;
import Deployment.KvCachePrice;
import Deployment.ModelHandle;
import Deployment.PublishedModelFit;
import Deployment.SpeculativeDecode;
import Distribution.ModelStore;

namespace Mila::Deployment
{
    using Mila::Dnn::KvCacheCompression;
    using Mila::Dnn::dim_t;

    namespace
    {
        /// The best plan for one cache, and the words for it.
        struct Priced
        {
            std::optional<DeploymentPlan> plan;
            std::string account;
        };

        std::string describe( const DeploymentPlan& plan )
        {
            return plan.expertsOnDevice()
                ? std::format( "{} with {} experts a layer on the device", plan.contextLength(), *plan.expertsOnDevice() )
                : std::to_string( plan.contextLength() );
        }

        Priced priceWith( const PlanModel& plan, const DeploymentRequest& request )
        {
            try
            {
                const auto planned = plan( request );

                if ( !planned )
                    return { std::nullopt, std::format( "none ({})", planned.error().toString() ) };

                return { planned->best(), describe( planned->best() ) };
            }
            catch ( const std::exception& error )
            {
                return { std::nullopt, std::format( "none ({})", error.what() ) };
            }
        }

        std::optional<KvCachePrice> priceOf( const Priced& priced )
        {
            return priced.plan ? std::optional<KvCachePrice>( KvCachePrice::of( *priced.plan ) ) : std::nullopt;
        }

        /// The uncompressed cache or the FP8 one, from the planner's price of each.
        ChosenDeployment chooseCache( const DeploymentRequest& request, const PlanModel& plan )
        {
            DeploymentRequest uncompressed = request;
            uncompressed.withKvCacheCompression( KvCacheCompression::None );

            // Unasked, the planner gives up context for a full prefill chunk, which planned Qwen 3.8 fp4-cb3's FP8 cache below
            // the agentic depth, so it ran uncompressed at 32,768; asked for that floor it loads at 79,872 (2026-11-30).
            DeploymentRequest asked = uncompressed;
            const dim_t ceiling = request.getContextCeiling();
            const bool deep = request.isContextLengthAutomatic() && ( ceiling == 0 || ceiling >= kAgenticContextLength );

            if ( deep )
                asked.withAutomaticContextLength( std::max( request.getContextFloor(), kAgenticContextLength ), ceiling );

            const std::string at = deep ? std::format( "at {} or more, ", asked.getContextFloor() ) : std::string{};
            Priced plain = priceWith( plan, asked );

            if ( plain.plan && plain.plan->contextLength() >= kAgenticContextLength && !plain.plan->expertsOnDevice() )
            {
                return { asked, std::move( plain.plan ),
                    std::format( "{}uncompressed cache {}; runs with it", at, plain.account ) };
            }

            DeploymentRequest fp8_request = asked;
            fp8_request.withKvCacheCompression( KvCacheCompression::FP8 );
            DeploymentRequest fp8_priced = fp8_request;

            if ( plain.plan && plain.plan->reading().pinnable_host.bytes != 0 )
                fp8_priced.withPinnableHostMemory( plain.plan->reading().pinnable_host );

            Priced fp8 = priceWith( plan, fp8_priced );
            const bool chosen = chooseKvCache( priceOf( plain ), priceOf( fp8 ) ) == KvCacheCompression::FP8;
            std::string account = std::format( "{}uncompressed cache {}, FP8 cache {}; runs with the {} cache", at, plain.account,
                fp8.account, chosen ? "FP8" : "uncompressed" );

            if ( chosen )
                return { fp8_request, std::move( fp8.plan ), std::move( account ) };

            if ( plain.plan )
                return { asked, std::move( plain.plan ), std::move( account ) };

            // Neither reaches the depth, so the load plans the most that fits.
            return { uncompressed, std::nullopt, std::move( account ) };
        }

        /// The cache the person named, planned as asked.
        ChosenDeployment planWithCache( DeploymentRequest request, KvCacheCompression kv_cache, const PlanModel& plan )
        {
            request.withKvCacheCompression( kv_cache );
            Priced priced = priceWith( plan, request );
            const std::string_view cache = kv_cache == KvCacheCompression::FP8 ? "FP8" : "uncompressed";

            return { request, std::move( priced.plan ), std::format( "{} cache, as set, {}", cache, priced.account ) };
        }

        /// The chosen deployment with the draft model beside the model, where that takes nothing from it.
        ChosenDeployment withDraftModel( ChosenDeployment chosen, const SpeculativeDecode& draft, const PlanModel& plan )
        {
            DeploymentRequest drafted = chosen.request;
            drafted.withSpeculativeDecode( draft.draft_model, draft.draft_tokens );

            // Left to itself the planner would give up context for the draft model, so the context it has is the floor.
            if ( drafted.isContextLengthAutomatic() )
                drafted.withAutomaticContextLength( chosen.plan->contextLength(), drafted.getContextCeiling() );

            DeploymentRequest asked = drafted;
            asked.withAllowedDevices( chosen.plan->device() );

            if ( chosen.plan->reading().pinnable_host.bytes != 0 )
                asked.withPinnableHostMemory( chosen.plan->reading().pinnable_host );

            Priced priced = priceWith( plan, asked );

            if ( !priced.plan || !draftModelFits( *chosen.plan, *priced.plan ) )
            {
                chosen.account += std::format( "; without its draft model, which plans {}", priced.account );

                return chosen;
            }

            return { std::move( drafted ), std::move( priced.plan ),
                std::format( "{}; with its draft model, {}, {} tokens a round", chosen.account, priced.account, draft.draft_tokens ) };
        }
    }

    ChosenDeployment chooseDeployment( const DeploymentRequest& request, const PlanModel& plan,
        const DeploymentPreferences& preferences, const std::optional<SpeculativeDecode>& draft )
    {
        ChosenDeployment chosen = preferences.kv_cache
            ? planWithCache( request, *preferences.kv_cache, plan )
            : chooseCache( request, plan );

        if ( !draft || !preferences.draft_model || request.getSpeculativeDecode() || !chosen.plan )
            return chosen;

        return withDraftModel( std::move( chosen ), *draft, plan );
    }

    ChosenDeployment chooseDeployment( std::string_view name, const DeploymentRequest& request,
        const DeploymentPreferences& preferences, const Mila::Distribution::ModelStore& store )
    {
        const std::optional<InstalledModel> installed = InstalledModel::find( name, store );

        return chooseDeployment( request,
            [&]( const DeploymentRequest& asked ) { return ModelHandle::planFor( name, asked, store ); }, preferences,
            installed && preferences.draft_model ? installed->speculativeDecode() : std::nullopt );
    }
}
