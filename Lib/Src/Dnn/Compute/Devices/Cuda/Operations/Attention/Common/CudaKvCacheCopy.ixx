/**
 * @file CudaKvCacheCopy.ixx
 * @brief Copy an attention cache's saved state to host memory and back, ordered on a CUDA stream.
 */

module;
#include <cuda_runtime.h>

export module Compute.CudaKvCacheCopy;

import std;
import Compute.KvCachePlanes;
import Cuda.Error;

namespace Mila::Dnn::Compute::Cuda
{
    /**
     * @brief Copy the first `rows` rows of every plane of `tensors` into `destination`, packed, after the work on
     * `stream`: one strided copy a tensor. Complete when the stream synchronizes; asynchronous only into pinned memory.
     */
    export void enqueueKvCacheRowsToHost( std::span<const KvCachePlanes> tensors, std::size_t rows, std::span<std::byte> destination,
        cudaStream_t stream )
    {
        requireKvCacheStateBytes( destination.size(), kvCacheStateBytes( tensors, rows ) );

        if ( rows == 0 )
            return;

        std::byte* out = destination.data();

        for ( const KvCachePlanes& tensor : tensors )
        {
            const std::size_t saved_bytes = rows * tensor.row_bytes;

            cudaCheckStatus( cudaMemcpy2DAsync( out, saved_bytes, tensor.data, tensor.capacity * tensor.row_bytes,
                saved_bytes, tensor.planes, cudaMemcpyDeviceToHost, stream ) );

            out += tensor.planes * saved_bytes;
        }
    }

    /**
     * @brief Put back what enqueueKvCacheRowsToHost took, before the work that follows on `stream`. `source` must stay
     * alive and unchanged until the stream synchronizes.
     */
    export void enqueueKvCacheRowsFromHost( std::span<const KvCachePlanes> tensors, std::size_t rows,
        std::span<const std::byte> source, cudaStream_t stream )
    {
        requireKvCacheStateBytes( source.size(), kvCacheStateBytes( tensors, rows ) );

        if ( rows == 0 )
            return;

        const std::byte* in = source.data();

        for ( const KvCachePlanes& tensor : tensors )
        {
            const std::size_t saved_bytes = rows * tensor.row_bytes;

            cudaCheckStatus( cudaMemcpy2DAsync( tensor.data, tensor.capacity * tensor.row_bytes, in, saved_bytes,
                saved_bytes, tensor.planes, cudaMemcpyHostToDevice, stream ) );

            in += tensor.planes * saved_bytes;
        }
    }
}
