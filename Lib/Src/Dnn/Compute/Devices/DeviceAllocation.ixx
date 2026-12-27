/**
 * @file DeviceAllocation.ixx
 * @brief What one device allocation occupies once the driver has rounded it, and the device's free memory.
 *
 * The two readings a footprint prediction takes from the device. See Specifications/Dnn/Core/Components/MemoryFootprint.md 11.3 and 11.8.
 */

export module Compute.DeviceAllocation;

import std;
import Compute.Device;
import Compute.DeviceArena;
import Compute.DeviceId;
import Compute.DeviceRegistry;

namespace Mila::Dnn::Compute
{
    /**
     * @brief Requests up to this size share blocks the driver packs; larger ones are rounded to the granularity.
     */
    export inline constexpr std::size_t kPackedAllocationLimitBytes = std::size_t{ 1024 } * 1024;

    /**
     * @brief The allocation granularity assumed for a CUDA device, the other half of the rule above.
     *
     * Measured 2026-09-15 on an RTX 4070 (Ada, SM 89) and an RTX 5060 Ti (Blackwell, SM 120), both reporting
     * 2 MiB: rounding 876 Qwen allocations predicted 765.6 MiB against 765.6 MiB consumed, and 414 Gemma
     * allocations 284.4 against 284.4 (MemoryFootprint.md 11.8).
     *
     * It is a constant rather than a reading because the only way to ask is cuMemGetAllocationGranularity,
     * a Driver API call that puts libcuda on the link line -- and libcuda ships with the driver, not in the
     * nvidia-* wheels, so the published Linux wheel could not be imported on a machine without a driver
     * (found by the clean room at 0.20.0-rc.1+30, introduced at +12). That call also describes the virtual
     * memory allocator, which Mila does not use; every allocation here is cudaMalloc, so the agreement at
     * 2 MiB was measured rather than guaranteed.
     *
     * The deployment planner takes it once per device, in the DeviceReading every plan is decided against
     * (Deployment.md 3.3). Under-prediction is the direction that spills, so a device whose granularity exceeds
     * 2 MiB is the case to measure first; SM 90 is in the supported set and untested.
     */
    export inline constexpr std::size_t kCudaAllocationGranularityBytes = std::size_t{ 2 } * 1024 * 1024;

    /**
     * @brief Bytes one allocation of `bytes` occupies on a device with the given granularity.
     *
     * An allocation of at most kPackedAllocationLimitBytes counts as its size: its share of a packed block is not
     * predicted. A granularity of zero rounds nothing. Rounding the sum of two allocations is wrong; every
     * prediction and every report of a device allocation goes through this one allocation at a time, so the two
     * round identically.
     */
    export constexpr std::size_t occupiedDeviceBytes( std::size_t bytes, std::size_t granularity ) noexcept
    {
        if ( granularity == 0 || bytes <= kPackedAllocationLimitBytes )
        {
            return bytes;
        }

        return ( bytes + granularity - 1 ) / granularity * granularity;
    }

    /**
     * @brief The allocation granularity of `device`, or zero when it has none or cannot be asked.
     */
    export std::size_t allocationGranularity( DeviceId device ) noexcept
    {
        try
        {
            const std::shared_ptr<Device> instance = DeviceRegistry::instance().getDevice( device );

            return instance ? instance->getAllocationGranularity() : 0;
        } catch ( const std::exception& )
        {
            return 0;
        }
    }

    /**
     * @brief Bytes one tensor occupies on its own device: rounded alone, or its placed size in an arena.
     *
     * A placed tensor is not an allocation of its own; its arena's owner reports the arena's rounding once
     * (MemoryFootprint.md 11.8.1).
     */
    export std::size_t occupiedTensorBytes( const auto& tensor )
    {
        if constexpr ( requires { tensor.isPlacedInArena(); } )
        {
            if ( tensor.isPlacedInArena() )
            {
                return arenaPlacedBytes( tensor.getStorageSize() );
            }
        }

        return occupiedDeviceBytes( tensor.getStorageSize(), allocationGranularity( tensor.getDeviceId() ) );
    }

    /**
     * @brief The device's free memory, or zero when the device cannot say.
     *
     * Zero is the answer for a device with no distinct memory pool (the CPU) and for a failed query; a caller
     * treats it as unknown rather than as a full device.
     */
    export std::size_t readFreeDeviceBytes( DeviceId device ) noexcept
    {
        try
        {
            const std::shared_ptr<Device> instance = DeviceRegistry::instance().getDevice( device );

            if ( !instance )
            {
                return 0;
            }

            const DeviceMemoryInfo memory = instance->getMemoryInfo();

            return memory.total_bytes == 0 ? 0 : memory.free_bytes;
        } catch ( const std::exception& )
        {
            return 0;
        }
    }
}
