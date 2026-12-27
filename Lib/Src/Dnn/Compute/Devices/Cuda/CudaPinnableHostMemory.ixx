/**
 * @file CudaPinnableHostMemory.ixx
 * @brief Asks the system how much host memory CUDA can still pin.
 */

export module Compute.CudaPinnableHostMemory;

import std;
import Compute.PinnableHostMemoryInfo;

namespace Mila::Dnn::Compute
{
    /**
     * @brief How much host memory can still be pinned for a card, read from the system; it pins nothing.
     *
     * Windows says it (DXCore), counting what every program holds. Linux has no such figure: its available memory stands
     * in for it, less a margin.
     *
     * @param luid The card's locally unique identifier, by which Windows knows it.
     * @return Zeros when the system does not say.
     */
    export [[nodiscard]] PinnableHostMemoryInfo readPinnableHostMemory( std::uint64_t luid );
}
