/**
 * @file DeviceRegistry.ConstructionKey.ixx
 * @brief The token a device's constructor takes, which only the DeviceRegistry can make.
 */

export module Compute.DeviceRegistry:ConstructionKey;

namespace Mila::Dnn::Compute
{
    export class DeviceRegistry;

    /**
     * @brief Construction key for device factories.
     *
     * Passkey pattern token that restricts Device subclass construction to
     * authorized factory contexts. Only DeviceRegistry can create instances
     * of this key, ensuring devices are only constructed through the registry.
     */
    export class DeviceConstructionKey
    {
    private:
        friend class DeviceRegistry;

        DeviceConstructionKey() = default;
    };
}
