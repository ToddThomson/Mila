/**
 * @file KvCachePrice.ixx
 * @brief What a model's best plan gives it with one KV cache format, as the formats are compared.
 */

export module Deployment.KvCachePrice;

import std;
import Dnn.TensorTypes;
import Deployment.DeploymentPlan;

namespace Mila::Deployment
{
    /**
     * @brief The context a cache format plans, and the experts it leaves room for on the device.
     */
    export struct KvCachePrice
    {
        Mila::Dnn::dim_t context_length{ 0 };

        /// Empty for a model that holds every expert on the device, or has none.
        std::optional<Mila::Dnn::dim_t> experts_on_device;

        static KvCachePrice of( const DeploymentPlan& plan ) noexcept
        {
            return KvCachePrice{ plan.contextLength(), plan.expertsOnDevice() };
        }
    };
}
