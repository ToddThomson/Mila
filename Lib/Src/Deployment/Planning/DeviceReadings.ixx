/**
 * @file DeviceReadings.ixx
 * @brief The readings of the devices that plans are made against: each device's the same for every plan given them.
 */

export module Deployment.DeviceReadings;

import std;
import Compute.DeviceId;
import Deployment.DeviceReading;

namespace Mila::Deployment
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief One reading for each device, read the first time a plan asks for it, or given.
     *
     * Plans that are compared are priced against the same memory only when they share one of these: free memory moves
     * between two readings. A caller gives readings to plan for memory other than what is free now.
     */
    export class DeviceReadings
    {
    public:

        DeviceReadings() = default;

        /// @param readings The devices whose readings are settled; any other is read when it is asked for.
        explicit DeviceReadings( std::vector<DeviceReading> readings ) : readings_( std::move( readings ) )
        {
        }

        /**
         * @brief The device's reading, taken now when it has none.
         *
         * Asked for after a graph is constructed on the device: construction holds device memory the build will not find
         * free (Specifications/Deployment/Deployment.md section 9).
         */
        [[nodiscard]] DeviceReading of( DeviceId device )
        {
            const auto held = std::ranges::find( readings_, device, &DeviceReading::device );

            if ( held != readings_.end() )
                return *held;

            readings_.push_back( DeviceReading::take( device ) );

            return readings_.back();
        }

    private:

        std::vector<DeviceReading> readings_;
    };
}
