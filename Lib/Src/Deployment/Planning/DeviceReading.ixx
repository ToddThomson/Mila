/**
 * @file DeviceReading.ixx
 * @brief One reading of a device, taken once by the deployment planner.
 *
 * Every decision a plan makes about a device is made against its reading, and nothing below the
 * planner reads the device again. See Specifications/Deployment.md sections 3.3 and 9.
 */

export module Deployment.DeviceReading;

import std;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceRegistry;
import Deployment.PinnableHostMemory;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    /**
     * @brief A device, its free and total memory, its allocation granularity and its speed facts, at one moment.
     *
     * A free reading of zero means the device could not say (the CPU, or a failed query) and is not a full
     * device.
     */
    export struct DeviceReading
    {
        DeviceId device;

        std::size_t free_bytes{ 0 };

        std::size_t total_bytes{ 0 };

        /// What a prediction rounds each allocation over 1 MiB up to (MemoryFootprint.md 11.8).
        std::size_t allocation_granularity{ 0 };

        /// The hardware's own name; empty when the device could not be read.
        std::string hardware_name{};

        /// The name a stored setting gives the device (Deployment.md 12.8); empty when it could not be read.
        std::string stable_identity{};

        /// Recorded with each plan and ranked by nothing yet (Deployment.md 12.9).
        DevicePerformance performance{};

        /// Host memory the device could map, read only for a plan that keeps weights there, and only up to what that
        /// plan pins (withPinnableHostMemory).
        PinnableHostMemory pinnable_host{};

        /// True when the device reported its memory, so a plan can be priced against it.
        [[nodiscard]] bool reportsMemory() const noexcept
        {
            return total_bytes != 0;
        }

        /**
         * @brief Read the device now.
         *
         * Take it after the graph is constructed: construction creates the execution context, which holds
         * device memory the build will not find free (Deployment.md section 9).
         */
        static DeviceReading take( DeviceId device ) noexcept
        {
            DeviceReading reading{ .device = device };

            try
            {
                const std::shared_ptr<Device> instance = DeviceRegistry::instance().getDevice( device );

                if ( instance )
                {
                    const DeviceMemoryInfo memory = instance->getMemoryInfo();

                    reading.total_bytes = memory.total_bytes;
                    reading.free_bytes = memory.total_bytes == 0 ? 0 : memory.free_bytes;
                    reading.allocation_granularity = instance->getAllocationGranularity();
                    reading.hardware_name = instance->getHardwareName();
                    reading.stable_identity = instance->getStableIdentity();
                    reading.performance = instance->getPerformance();
                }
            } catch ( const std::exception& )
            {
                reading.free_bytes = 0;
                reading.total_bytes = 0;
            }

            return reading;
        }

        /**
         * @brief This reading with the host memory its device could map, read now by pinning @p blocks.
         *
         * A trial: the blocks are pinned and let go, about 2.5 s for 14 GB, so it is read only for a plan that keeps
         * weights in host memory.
         *
         * @param blocks The allocations the plan's load would make (DeploymentPlan::pinnedHostBlocks).
         */
        [[nodiscard]] DeviceReading withPinnableHostMemory( std::span<const std::size_t> blocks ) const noexcept
        {
            DeviceReading reading = *this;
            reading.pinnable_host = {};

            try
            {
                const std::shared_ptr<Device> instance = DeviceRegistry::instance().getDevice( device );

                if ( instance )
                {
                    const std::size_t pinned = instance->readPinnableHostBytes( blocks );
                    reading.pinnable_host = { .bytes = pinned,
                        .is_limit = pinned < std::reduce( blocks.begin(), blocks.end(), std::size_t{ 0 } ) };
                }
            } catch ( const std::exception& )
            {
            }

            return reading;
        }

        /**
         * @brief Name the device without reading its memory: its id, hardware name, stable identity and speed facts.
         *
         * Reading free memory claims the device -- on CUDA it creates a context there, which holds memory for the
         * rest of the process -- so a device the request does not allow is described, never read. The description
         * reports no memory.
         */
        static DeviceReading describe( DeviceId device ) noexcept
        {
            DeviceReading description{ .device = device };

            try
            {
                const std::shared_ptr<Device> instance = DeviceRegistry::instance().getDevice( device );

                if ( instance )
                {
                    description.hardware_name = instance->getHardwareName();
                    description.stable_identity = instance->getStableIdentity();
                    description.performance = instance->getPerformance();
                }
            } catch ( const std::exception& )
            {
            }

            return description;
        }

        /// Every device the build sees, described in id order and none of them read (describe).
        static std::vector<DeviceReading> describePresent()
        {
            std::vector<DeviceId> ids = DeviceRegistry::instance().listDeviceIds();
            std::ranges::sort( ids );

            std::vector<DeviceReading> present;
            present.reserve( ids.size() );

            for ( const DeviceId id : ids )
            {
                present.push_back( describe( id ) );
            }

            return present;
        }
    };
}
