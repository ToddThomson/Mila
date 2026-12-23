/**
 * @file Gqa.Gather.cu
 * @brief Copies the KV cache rows a selection names, with an FP8 cache's row scales, into the compact buffer a selected
 *        decode attends.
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
        // selection, which is ascending and -1 padded, so the count is the number of non-negative entries. kScaled: each
        // row carries one scale of K and one of V (PerTokenKvFp8), copied beside it.
        template<bool kScaled>
        __global__ void gather_selected_kv_kernel(
            std::uint32_t* k_selected, std::uint32_t* v_selected, float* k_scales_selected, float* v_scales_selected,
            int* key_end,
            const std::uint32_t* k_cache, const std::uint32_t* v_cache, const float* k_scales, const float* v_scales,
            const int* selected,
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
            const bool named = position >= 0 && position < cache_capacity;

            if constexpr ( kScaled )
            {
                if ( threadIdx.x == 0 )
                {
                    const std::int64_t to = static_cast<std::int64_t>( plane ) * width + row;
                    const std::int64_t from = static_cast<std::int64_t>( plane ) * cache_capacity + position;

                    k_scales_selected[ to ] = named ? k_scales[ from ] : 0.0f;
                    v_scales_selected[ to ] = named ? v_scales[ from ] : 0.0f;
                }
            }

            std::uint32_t* k_out = k_selected + ( static_cast<std::int64_t>( plane ) * width + row ) * row_words;
            std::uint32_t* v_out = v_selected + ( static_cast<std::int64_t>( plane ) * width + row ) * row_words;

            if ( !named )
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

        template<bool kScaled>
        void launchGather(
            void* k_selected, void* v_selected, float* k_scales_selected, float* v_scales_selected, int* key_end,
            const void* k_cache, const void* v_cache, const float* k_scales, const float* v_scales, const int* selected,
            int B, int NKV, int row_bytes, int cache_capacity, int width, cudaStream_t stream )
        {
            const dim3 grid( static_cast<unsigned>( width ), static_cast<unsigned>( B * NKV ) );

            gather_selected_kv_kernel<kScaled><<<grid, kGatherThreads, 0, stream>>>(
                static_cast<std::uint32_t*>( k_selected ), static_cast<std::uint32_t*>( v_selected ),
                k_scales_selected, v_scales_selected, key_end,
                static_cast<const std::uint32_t*>( k_cache ), static_cast<const std::uint32_t*>( v_cache ),
                k_scales, v_scales, selected,
                NKV, row_bytes / 4, cache_capacity, width );

            cudaCheck( cudaGetLastError() );
        }
    }

    void cuda_gqa_gather_selected_kv(
        void* k_selected, void* v_selected, int* key_end,
        const void* k_cache, const void* v_cache, const int* selected,
        int B, int NKV, int row_bytes, int cache_capacity, int width,
        cudaStream_t stream )
    {
        launchGather<false>( k_selected, v_selected, nullptr, nullptr, key_end, k_cache, v_cache, nullptr, nullptr, selected,
            B, NKV, row_bytes, cache_capacity, width, stream );
    }

    void cuda_gqa_gather_selected_kv_fp8(
        __nv_fp8_e4m3* k_selected, __nv_fp8_e4m3* v_selected, float* k_scales_selected, float* v_scales_selected, int* key_end,
        const __nv_fp8_e4m3* k_cache, const __nv_fp8_e4m3* v_cache, const float* k_scales, const float* v_scales,
        const int* selected,
        int B, int NKV, int HS, int cache_capacity, int width,
        cudaStream_t stream )
    {
        launchGather<true>( k_selected, v_selected, k_scales_selected, v_scales_selected, key_end,
            k_cache, v_cache, k_scales, v_scales, selected, B, NKV, HS, cache_capacity, width, stream );
    }
}
