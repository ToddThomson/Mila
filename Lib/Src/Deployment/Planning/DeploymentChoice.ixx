/**
 * @file DeploymentChoice.ixx
 * @brief How a model runs when the person leaves it open: its KV cache, and whether it decodes with the draft model its
 *        package carries. See Specifications/Deployment/Deployment.md 5 and 12.11.
 */

export module Deployment.DeploymentChoice;

import std;
import Deployment.Plan;
import Deployment.Plans;
import Deployment.Refusal;
import Deployment.Request;
import Deployment.SpeculativeDecode;
import Distribution.ModelStore;
export import Deployment.ChosenDeployment;
export import Deployment.PlanMerit;
export import Deployment.Preferences;

namespace Mila::Deployment
{
    /// Plans one model for a request, as ModelHandle::planFor does.
    export using PlanModel = std::function<std::expected<Plans, Refusal>( const Request& )>;

    /**
     * @brief The request and plan a model should run with: of the plans with each KV cache, with its draft model and
     *        without, the one of most merit (PlanMerit).
     *
     * A model that fits with neither cache has no plan here, and its request is left uncompressed for the load to refuse.
     * Priced on the device as it is free now, which is what the load gets, so a resident model is released first.
     *
     * @param request     What the person asked for; the KV cache it names is not read, and a draft model it names is kept.
     * @param plan        Plans the model, every time against the same device readings. One it throws for has no plan here,
     *                    and its load says why.
     * @param preferences What the person settled.
     * @param draft       The draft model the package carries, with the tokens it proposes a round; empty for none.
     */
    export ChosenDeployment chooseDeployment( const Request& request, const PlanModel& plan,
        const Preferences& preferences = {}, const std::optional<SpeculativeDecode>& draft = std::nullopt );

    /// chooseDeployment for an installed model and the draft model its package carries, from one reading of each device.
    export ChosenDeployment chooseDeployment( std::string_view name, const Request& request,
        const Preferences& preferences = {},
        const Mila::Distribution::ModelStore& store = Mila::Distribution::ModelStore{} );
}
