/**
 * @file ChosenDeployment.ixx
 * @brief How a model was chosen to run: the request, and the plan it was chosen on.
 */

export module Deployment.ChosenDeployment;

import std;
import Deployment.Plan;
import Deployment.Request;

namespace Mila::Deployment
{
    /**
     * @brief The request to load a model with, and the plan already made for it, which the load then runs as it is.
     */
    export struct ChosenDeployment
    {
        Request request;

        /// Empty when nothing was planned for this request: the load plans it, or refuses it.
        std::optional<Plan> plan;

        /// What each cache planned and which was chosen, for a log.
        std::string account;
    };
}
