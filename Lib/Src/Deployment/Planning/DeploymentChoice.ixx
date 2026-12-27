/**
 * @file DeploymentChoice.ixx
 * @brief How a model runs when the person leaves it open: its KV cache, and whether it decodes with the draft model its
 *        package carries. See Specifications/Deployment/Deployment.md 2.1 and 12.11.
 */

export module Deployment.DeploymentChoice;

import std;
import Deployment.DeploymentPlan;
import Deployment.DeploymentPlans;
import Deployment.DeploymentRefusal;
import Deployment.DeploymentRequest;
import Deployment.SpeculativeDecode;
import Distribution.ModelStore;
export import Deployment.ChosenDeployment;
export import Deployment.DeploymentPreferences;
export import Deployment.KvCacheChoice;

namespace Mila::Deployment
{
    /**
     * @brief Whether a model keeps what it had once its draft model is beside it: no less context, and a prompt read in
     *        chunks as long.
     *
     * Both are worth more than a faster reply. Experts the draft model moves to host memory are not counted: the speedup
     * was measured with them there (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 7).
     */
    export inline bool draftModelFits( const DeploymentPlan& without, const DeploymentPlan& with ) noexcept
    {
        return with.contextLength() >= without.contextLength() && with.prefillChunkRows() >= without.prefillChunkRows();
    }

    /// Plans one model for a request, as ModelHandle::planFor does.
    export using PlanModel = std::function<std::expected<DeploymentPlans, DeploymentRefusal>( const DeploymentRequest& )>;

    /**
     * @brief The request and plan a model should run with: its KV cache the one preferred or chooseKvCache's, then its draft
     *        model where draftModelFits.
     *
     * Choosing the cache, an automatic context is asked for at the agentic depth first, with each cache, and a model neither
     * takes there is left to the request as it came, uncompressed. FP8 is priced only for a model it could gain anything:
     * one short of that depth, or whose experts are split. Host memory the first plan found the system to pin is not read
     * again.
     *
     * Priced on the device as it is free now, which is what the load gets, so a resident model is released first.
     *
     * @param request     What the person asked for; the KV cache it names is not read, and a draft model it names is kept.
     * @param plan        Plans the model. One it throws for has no plan here, and its load says why.
     * @param preferences What the person settled.
     * @param draft       The draft model the package carries, with the tokens it proposes a round; empty for none.
     */
    export ChosenDeployment chooseDeployment( const DeploymentRequest& request, const PlanModel& plan,
        const DeploymentPreferences& preferences = {}, const std::optional<SpeculativeDecode>& draft = std::nullopt );

    /// chooseDeployment for an installed model and the draft model its package carries.
    export ChosenDeployment chooseDeployment( std::string_view name, const DeploymentRequest& request,
        const DeploymentPreferences& preferences = {},
        const Mila::Distribution::ModelStore& store = Mila::Distribution::ModelStore{} );
}
