/**
 * @file DeviceShortfall.ixx
 * @brief Why one allowed device holds no plan, the reading it was decided against, and the numbers that say so.
 *
 * See Specifications/Deployment.md sections 3.3 and 6.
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

            /// What the deployment keeps in host memory, with what its load pins beside it, is more than the system
            /// would pin, at the fixed context or the floor: pinnedBytes() against the reading's pinnable_host_bytes.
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
         * @brief A shortfall of host memory: the deployment would pin @p pinned_bytes at its peak.
         *
         * @param reading        Its pinnable_host_bytes is what the system would pin.
         * @param headroom_bytes The request's device headroom.
         * @param context_length The context priced: the fixed one, or the floor.
         * @param footprint      What that context would allocate.
         * @param pinned_bytes   The footprint's host memory and what the load pins beside it.
         */
        static DeviceShortfall hostMemoryDoesNotFit( const DeviceReading& reading, std::size_t headroom_bytes,
            dim_t context_length, const MemoryStats& footprint, std::size_t pinned_bytes )
        {
            DeviceShortfall shortfall( Reason::HostMemoryDoesNotFit, reading, headroom_bytes, context_length, footprint );
            shortfall.pinned_bytes_ = pinned_bytes;

            return shortfall;
        }

        /// Host memory the deployment would pin at its peak, the load included; zero unless HostMemoryDoesNotFit.
        [[nodiscard]] std::size_t pinnedBytes() const noexcept
        {
            return pinned_bytes_;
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
                return std::format( "{}: {} reports no memory to plan an automatic context length against",
                    nameOf( reason_ ), reading_.device.toString() );
            }

            if ( reason_ == Reason::HostMemoryDoesNotFit )
            {
                return std::format( "{}: at context {} the deployment would pin {} bytes of host memory, and the system "
                    "would pin {} for {}", nameOf( reason_ ), context_length_, pinned_bytes_,
                    reading_.pinnable_host_bytes, reading_.device.toString() );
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
        std::size_t pinned_bytes_{ 0 };
    };
}
