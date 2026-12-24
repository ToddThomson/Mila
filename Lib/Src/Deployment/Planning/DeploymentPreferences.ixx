/**
 * @file DeploymentPreferences.ixx
 * @brief What the person settled of the values chooseDeployment otherwise chooses for a model.
 */

export module Deployment.DeploymentPreferences;

import std;
import Dnn.KvCacheCompression;

namespace Mila::Deployment
{
    /**
     * @brief The choices the person made; what is left at its default is chosen for the model.
     */
    export struct DeploymentPreferences
    {
        /// How the context is held; empty has it chosen.
        std::optional<Mila::Dnn::KvCacheCompression> kv_cache;

        /// False when a draft model the package carries is not to be used.
        bool draft_model{ true };
    };
}
