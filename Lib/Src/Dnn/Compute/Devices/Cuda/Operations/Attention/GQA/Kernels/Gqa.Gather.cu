/**
 * @file Gqa.Gather.cu
 * @brief Copies the KV cache rows a selection names into the compact buffer a selected decode attends.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdint>
#include "CudaUtils.h"
#include "CudaGqa.cuh"

namespace Mila::Dnn::Compute::Cuda::Gqa
{
    namespace
    {
        constexpr int kGatherThreads = 128;

        // Grid (width, B * NKV): one block per destination row of one plane. Block (0, 0) also counts the
        // selection, which is ascending and -1 padded, so the count is the number of non-negative entries.
        __global__ void gather_selected_kv_kernel(
            std::uint32_t* k_selected, std::uint32_t* v_selected, int* key_end,
            const std::uint32_t* k_cache, const std::uint32_t* v_cache, const int* selected,
            int NKV, int row_words, int cache_capacity, int width )
        {
            const int row = blockIdx.x;
            const int plane = blockIdx.y;
            const int b = plane / NKV;

            if ( row == 0 && plane == 0 )
            {
                int count = 0;

                for ( int j = 0; j < width; j += blockDim.x )
                {
                    const int index = j + threadIdx.x;
                    const bool valid = index < width && selected[ index ] >= 0;
                    count += __syncthreads_count( valid );
                }

                if ( threadIdx.x == 0 )
                {
                    *key_end = count - 1;
                }
            }

            const int position = selected[ static_cast<std::int64_t>( b ) * width + row ];
            std::uint32_t* k_out = k_selected + ( static_cast<std::int64_t>( plane ) * width + row ) * row_words;
            std::uint32_t* v_out = v_selected + ( static_cast<std::int64_t>( plane ) * width + row ) * row_words;

            if ( position < 0 || position >= cache_capacity )
            {
                for ( int w = threadIdx.x; w < row_words; w += blockDim.x )
                {
                    k_out[ w ] = 0u;
                    v_out[ w ] = 0u;
                }

                return;
            }

            const std::int64_t source = ( static_cast<std::int64_t>( plane ) * cache_capacity + position ) * row_words;

            for ( int w = threadIdx.x; w < row_words; w += blockDim.x )
            {
                k_out[ w ] = k_cache[ source + w ];
                v_out[ w ] = v_cache[ source + w ];
            }
        }
    }

    void cuda_gqa_gather_selected_kv(
        void* k_selected, void* v_selected, int* key_end,
        const void* k_cache, const void* v_cache, const int* selected,
        int B, int NKV, int row_bytes, int cache_capacity, int width,
        cudaStream_t stream )
    {
        const dim3 grid( static_cast<unsigned>( width ), static_cast<unsigned>( B * NKV ) );

        gather_selected_kv_kernel<<<grid, kGatherThreads, 0, stream>>>(
            static_cast<std::uint32_t*>( k_selected ), static_cast<std::uint32_t*>( v_selected ), key_end,
            static_cast<const std::uint32_t*>( k_cache ), static_cast<const std::uint32_t*>( v_cache ), selected,
            NKV, row_bytes / 4, cache_capacity, width );

        cudaCheck( cudaGetLastError() );
    }
}
