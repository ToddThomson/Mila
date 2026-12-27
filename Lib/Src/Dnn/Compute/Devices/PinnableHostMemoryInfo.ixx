/**
 * @file PinnableHostMemoryInfo.ixx
 * @brief What the system says can still be pinned of the computer's memory, and whether some blocks fit in it.
 */

export module Compute.PinnableHostMemoryInfo;

import std;

namespace Mila::Dnn::Compute
{
    /**
     * @brief How much host memory a device could still map, and how much the system lets it map in all.
     *
     * One amount for the computer, however many devices it has. Read from the system, which is asked and gives up
     * nothing. A total of zero means the system could not say. See Specifications/Deployment/Deployment.md section 3.7.
     */
    export struct PinnableHostMemoryInfo
    {
        /// The system's own rounding of a pinned allocation.
        static constexpr std::size_t kGranularityBytes = std::size_t{ 2 } << 20;

        std::size_t available_bytes{ 0 };
        std::size_t total_bytes{ 0 };

        /**
         * @brief What must be available for allocations of @p blocks bytes, made in this order, all to be pinned.
         *
         * More than their sum: the system pins a block only while twice its size is left, so a large block at the end
         * needs as much again (measured, Deployment.md 3.7).
         */
        [[nodiscard]] static constexpr std::size_t required( std::span<const std::size_t> blocks ) noexcept
        {
            constexpr std::size_t kMost = std::numeric_limits<std::size_t>::max();
            std::size_t taken = 0;
            std::size_t most = 0;

            for ( const std::size_t bytes : blocks )
            {
                // More than can be counted, so more than any computer has.
                if ( bytes > ( kMost - taken ) / 2 - kGranularityBytes )
                {
                    return kMost;
                }

                const std::size_t block = ( bytes + kGranularityBytes - 1 ) / kGranularityBytes * kGranularityBytes;

                most = std::max( most, taken + 2 * block );
                taken += block;
            }

            return most;
        }

        /// Whether @p blocks, made in this order, can all be pinned now.
        [[nodiscard]] constexpr bool fits( std::span<const std::size_t> blocks ) const noexcept
        {
            return required( blocks ) <= available_bytes;
        }
    };
}
