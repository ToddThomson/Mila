// RotaryPositions.cuh
//
// Where a row of the KV cache stands for a rotary embedding, in a prompt that holds images. An execution context keeps the
// table on the device (IExecutionContext::setRotaryPositions) and every kernel that rotates reads it.

#pragma once

#include <cuda_runtime.h>

namespace Mila::Dnn::Compute::Cuda
{
    /// The ints before the table's rows: the first row past it, what is added to that row and every later one, and how many
    /// pairs of channels turn by an image's row and by its column.
    constexpr int kRotaryPositionHeader = 4;

    /// The ints of one row: its time, row and column.
    constexpr int kRotaryPositionAxes = 3;

#ifdef __CUDACC__
    /**
     * @brief The position that turns channel pair `pair` of cache row `row`.
     *
     * Without a table a row's position is the row. The axes are interleaved, as Qwen's `mrope_interleaved` lays them out:
     * of each three pairs the first turns by time, the second by the row and the third by the column, until an axis has its
     * pairs; time takes the rest.
     */
    __device__ __forceinline__ int rotary_position( int row, int pair, const int* __restrict__ positions )
    {
        if ( positions == nullptr )
            return row;

        if ( row >= positions[ 0 ] )
            return row + positions[ 1 ];

        const int axis = pair % 3;
        const bool has_pair = axis > 0 && pair < 3 * positions[ 1 + axis ];

        return positions[ kRotaryPositionHeader + kRotaryPositionAxes * row + ( has_pair ? axis : 0 ) ];
    }
#endif
}
