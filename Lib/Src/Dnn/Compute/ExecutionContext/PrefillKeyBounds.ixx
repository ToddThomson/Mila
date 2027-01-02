/**
 * @file PrefillKeyBounds.ixx
 * @brief How far each row of one prefill chunk attends, checked once for every device.
 */

export module Compute.PrefillKeyBounds;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief The last key position each row of a prefill chunk attends (Gemma4Modality.md 5.4).
     *
     * Row i of the chunk is position `position_offset + i`. Its bound lies between that position and the chunk's last, and no
     * bound falls below the one before it, which is what lets a kernel take a block of rows' key range from its last row.
     */
    export class PrefillKeyBounds
    {
    public:

        /// The longest chunk whose bounds a context holds memory for.
        static constexpr dim_t kMostRows = 8192;

        /// @throws std::invalid_argument For no bounds, more than kMostRows, or a bound outside the range above.
        PrefillKeyBounds( dim_t position_offset, std::span<const dim_t> bounds );

        /// Each row's last key position, as the kernels index it.
        [[nodiscard]] std::span<const int> lastKeys() const noexcept
        {
            return last_keys_;
        }

        /// @throws std::logic_error When these are another chunk's bounds: an op would limit its rows by them.
        void requireChunk( dim_t position_offset, dim_t rows ) const;

    private:

        dim_t position_offset_;
        std::vector<int> last_keys_;
    };
}
