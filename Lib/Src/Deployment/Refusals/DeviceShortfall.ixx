/**
 * @file DeviceShortfall.ixx
 * @brief Why one allowed device holds no plan, the reading it was decided against, and the numbers that say so.
 *
 * See Specifications/Deployment/Deployment.md sections 3.3 and 6.
 */

export module Deployment.DeviceShortfall;

import std;
import Dnn.Component;
import Dnn.TensorTypes;
import Deployment.DeviceReading;
import Compute.DeviceId;

namespace Mila::Deployment
{
    using namespace Mila::Dnn;

    /**
     * @brief One device's answer when the request does not fit it: the reason, its reading, and the priced
     *        footprint that did not fit.
     *
     * The library never phrases a reason for a user; each adaptor explains it in its own voice. toString() is for
     * a developer reading a log or an exception.
     */
    export class DeviceShortfall
    {
    public:

        enum class Reason
        {
            /// The weights alone exceed the device. No context length helps.
            WeightsExceedDevice,

            /// The context length the request fixed fits at no prefill chunk.
            FixedContextDoesNotFit,

            /// No automatic context length at or above the request's floor fits.
            NothingAboveTheFloorFits,

            /// The device reported no memory, so an automatic context length has nothing to be chosen against.
            DeviceDoesNotReportMemory,

            /// What the deployment keeps in host memory, with what its load pins beside it, is more than can be pinned,
            /// at the fixed context or the floor: hostBytesNeeded() against hostBytesAvailable().
            HostMemoryDoesNotFit
        };

        DeviceShortfall(
            Reason reason, const DeviceReading& reading, std::size_t headroom_bytes,
            dim_t context_length, const MemoryStats& footprint )
            : reason_( reason ), reading_( reading ), headroom_bytes_( headroom_bytes ),
              context_length_( context_length ), footprint_( footprint )
        {
        }

        /**
         * @brief A shortfall of host memory.
         *
         * @param reading        What was read of the device.
         * @param headroom_bytes The request's device headroom.
         * @param context_length The context priced: the fixed one, or the floor.
         * @param footprint      What that context would allocate.
         * @param needed         What must be left for the load to pin all it does (PinnableHostMemoryInfo::required).
         * @param available      What there was for it (hostBudget).
         */
        static DeviceShortfall hostMemoryDoesNotFit( const DeviceReading& reading, std::size_t headroom_bytes,
            dim_t context_length, const MemoryStats& footprint, std::size_t needed, std::size_t available )
        {
            DeviceShortfall shortfall( Reason::HostMemoryDoesNotFit, reading, headroom_bytes, context_length, footprint );
            shortfall.host_bytes_needed_ = needed;
            shortfall.host_bytes_available_ = available;

            return shortfall;
        }

        /// Host memory that must be left to pin for the load; zero unless HostMemoryDoesNotFit.
        [[nodiscard]] std::size_t hostBytesNeeded() const noexcept
        {
            return host_bytes_needed_;
        }

        /// Host memory there was to pin; zero unless HostMemoryDoesNotFit.
        [[nodiscard]] std::size_t hostBytesAvailable() const noexcept
        {
            return host_bytes_available_;
        }

        [[nodiscard]] Reason reason() const noexcept
        {
            return reason_;
        }

        [[nodiscard]] const DeviceReading& reading() const noexcept
        {
            return reading_;
        }

        [[nodiscard]] std::size_t headroom() const noexcept
        {
            return headroom_bytes_;
        }

        /// The context length the refused footprint was priced at: the fixed one, or the floor.
        [[nodiscard]] dim_t contextLength() const noexcept
        {
            return context_length_;
        }

        /// What that context would allocate at its smallest prefill chunk. Empty when the device reported no
        /// memory and nothing was priced.
        [[nodiscard]] const MemoryStats& footprint() const noexcept
        {
            return footprint_;
        }

        static std::string_view nameOf( Reason reason ) noexcept
        {
            switch ( reason )
            {
                case Reason::WeightsExceedDevice: return "WeightsExceedDevice";
                case Reason::FixedContextDoesNotFit: return "FixedContextDoesNotFit";
                case Reason::NothingAboveTheFloorFits: return "NothingAboveTheFloorFits";
                case Reason::DeviceDoesNotReportMemory: return "DeviceDoesNotReportMemory";
                case Reason::HostMemoryDoesNotFit: return "HostMemoryDoesNotFit";
            }

            return "Unknown";
        }

        std::string toString() const
        {
            if ( reason_ == Reason::DeviceDoesNotReportMemory )
            {
                if ( !reading_.unreadable_reason.empty() )
                {
                    return std::format( "{}: {} could not be read: {}",
                        nameOf( reason_ ), reading_.device.toString(), reading_.unreadable_reason );
                }

                return std::format( "{}: {} reports no memory to plan an automatic context length against",
                    nameOf( reason_ ), reading_.device.toString() );
            }

            if ( reason_ == Reason::HostMemoryDoesNotFit )
            {
                return std::format( "{}: at context {} the load needs {} bytes of host memory left to pin, against {} for {}",
                    nameOf( reason_ ), context_length_, host_bytes_needed_, host_bytes_available_, reading_.device.toString() );
            }

            return std::format(
                "{}: at context {} the weights need {} bytes and the whole deployment {}, against {} free on {}{}",
                nameOf( reason_ ), context_length_, footprint_.device_parameter_bytes,
                footprint_.totalDeviceBytes(), reading_.free_bytes, reading_.device.toString(),
                headroom_bytes_ == 0 ? std::string{} : std::format( " less {} of headroom", headroom_bytes_ ) );
        }

    private:

        Reason reason_;
        DeviceReading reading_;
        std::size_t headroom_bytes_;
        dim_t context_length_;
        MemoryStats footprint_;
        std::size_t host_bytes_needed_{ 0 };
        std::size_t host_bytes_available_{ 0 };
    };
}
