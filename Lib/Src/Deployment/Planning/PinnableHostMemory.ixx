/**
 * @file PinnableHostMemory.ixx
 * @brief Host memory the system was found to pin for a device.
 */

export module Deployment.PinnableHostMemory;

import std;

namespace Mila::Deployment
{
    /**
     * @brief What one trial found: the bytes it pinned, and whether the system stopped it there.
     *
     * The trial takes seconds (DeviceReading::withPinnableHostMemory), so what it found is kept and given to the plans
     * after it (DeploymentRequest::withPinnableHostMemory).
     */
    export struct PinnableHostMemory
    {
        /// Zero when not read.
        std::size_t bytes{ 0 };

        /// True when the system refused more; otherwise the trial pinned all it was asked for and more may be possible.
        bool is_limit{ false };

        /// Whether this says if @p wanted bytes can be pinned, so that no trial is needed to know.
        [[nodiscard]] bool settles( std::size_t wanted ) const noexcept
        {
            return is_limit || bytes >= wanted;
        }

        bool operator==( const PinnableHostMemory& ) const = default;
    };
}
