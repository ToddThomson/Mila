/**
 * @file DeviceRegistry.ixx
 * @brief The compute devices of this computer, found when they are first asked for.
 *
 * The bodies are in Implementation/DeviceRegistry.cpp.
 */

export module Compute.DeviceRegistry;

import std;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.Device;

export import :ConstructionKey;

namespace Mila::Dnn::Compute
{
    /**
     * @brief Registry of discovered compute devices with lazy instantiation.
     *
     * Thread-safe singleton. The first question asked of it finds the computer's devices, through the
     * registrars of the backends in the build, so a program has nothing to call before it. A registrar gives
     * a DeviceId and a factory; the Device itself is created when it is first requested, and then kept.
     */
    export class DeviceRegistry
    {
    public:

        using DeviceFactory = std::function<std::shared_ptr<Device>( DeviceConstructionKey )>;

        static DeviceRegistry& instance();

        /**
         * @brief Register a discovered DeviceId with factory callback.
         *
         * Called by the registrars while the devices are being found, so it asks the registry nothing.
         *
         * @param id Device identifier to register
         * @param factory Factory function to create the device instance
         * @throws std::runtime_error If DeviceId is already registered
         */
        void registerDevice( DeviceId id, DeviceFactory factory );

        /**
         * @brief Retrieve or create a device by ID.
         *
         * @param id Device identifier (e.g., Device::Cuda(0), Device::Cpu())
         * @return std::shared_ptr<Device> Cached device instance with properties
         * @throws std::runtime_error If this computer has no such device, naming the ones it has, or creation fails
         */
        std::shared_ptr<Device> getDevice( DeviceId id ) const;

        /**
         * @brief Check whether a specific DeviceType has been registered.
         *
         * @param type Device type to check (Cpu, Cuda, Metal, Rocm)
         * @return bool True if at least one device of this type is registered
         */
        bool hasDeviceType( DeviceType type ) const;

        /**
         * @brief Non-throwing check whether a specific DeviceId has been registered.
         *
         * @param id Device identifier to check
         * @return bool True if device is registered, false otherwise (or on error)
         */
        bool hasDevice( DeviceId id ) const noexcept;

        /**
         * @brief List registered device types (unique).
         *
         * @return std::vector<DeviceType> Vector of unique device types
         */
        std::vector<DeviceType> listDeviceTypes() const;

        /**
         * @brief List registered DeviceId values.
         *
         * @return std::vector<DeviceId> Vector of registered device identifiers
         */
        std::vector<DeviceId> listDeviceIds() const;

        /**
         * @brief Return number of registered devices for the given DeviceType.
         *
         * @param device_type Device type to count
         * @return std::size_t Number of registered devices of this type (0 on error)
         */
        std::size_t getDeviceCount( DeviceType device_type ) const noexcept;

        DeviceRegistry( const DeviceRegistry& ) = delete;
        DeviceRegistry& operator=( const DeviceRegistry& ) = delete;

    private:
        DeviceRegistry() = default;

        /// Finds the computer's devices once. Every question calls it, before taking the lock registerDevice takes.
        static void discover();

        // Use a simple vector to avoid hash-based template instantiation that
        // can trigger compiler internal errors on some toolchains.
        std::vector<DeviceId> registered_ids_;
        std::unordered_map<DeviceId, DeviceFactory> factories_;
        mutable std::unordered_map<DeviceId, std::shared_ptr<Device>> device_cache_;

        mutable std::mutex mutex_;
    };
}
