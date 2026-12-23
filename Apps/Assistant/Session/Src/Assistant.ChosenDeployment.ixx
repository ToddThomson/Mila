/**
 * @file Assistant.ChosenDeployment.ixx
 * @brief How the harness decided to run a model: the request, and the plan it was decided on.
 */

export module Assistant.ChosenDeployment;

import std;
import Mila;

namespace Mila::Assistant
{
    /**
     * @brief The request to load a model with, and the plan already made for it, which the load then runs as it is.
     */
    export struct ChosenDeployment
    {
        Mila::Deployment::DeploymentRequest request;

        /// Empty when nothing was planned for this request: the load plans it, or refuses it.
        std::optional<Mila::Deployment::DeploymentPlan> plan;
    };
}
