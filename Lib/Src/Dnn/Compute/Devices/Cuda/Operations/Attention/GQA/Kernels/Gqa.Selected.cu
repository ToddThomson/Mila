/**
 * @file Gqa.Selected.cu
 * @brief Prefill attention in which each query attends only the cache positions its own selection names.
 *
 * Neighbouring queries choose much the same keys: on Qwen 4 35B-A3B two need 1.35 times the keys of one, and eight
 * about 2.5 times, at 32K tokens. So BF16 merges the selections of each block of queries into one list, and the packed
 * flash kernel attends it (Gqa.Flash.Packed.cu), over a BF16 or an FP8 cache; the other shapes walk each selection on
 * its own.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "CudaUtils.h"
#include "CudaGqa.cuh"

namespace Mila::Dnn::Compute::Cuda::Gqa
{
    namespace
    {
        // A warp per query head spreads a head's channels over its lanes, at most this many each (head size 512).
        constexpr int kMaxChannelsPerLane = 16;

        __device__ __forceinline__ float widen( float value )
        {
            return value;
        }

        __device__ __forceinline__ float widen( __nv_bfloat16 value )
        {
            return __bfloat162float( value );
        }

        template<typename T>
        __device__ __forceinline__ T narrow( float value );

        template<>
        __device__ __forceinline__ float narrow<float>( float value )
        {
            return value;
        }

        template<>
        __device__ __forceinline__ __nv_bfloat16 narrow<__nv_bfloat16>( float value )
        {
            return __float2bfloat16( value );
        }

        // Grid (B * chunk, NKV), a warp per query head of one KV group. Each warp walks its query's selection in order,
        // an online softmax in FP32 over the rows it names, and stops at the first -1.
        template<typename T>
        __global__ void selected_prefill_kernel(
            const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ Y,
            const int* __restrict__ selected,
            int chunk, int NH, int NKV, int HS, int capacity, int width, float scale )
        {
            const int row = blockIdx.x;
            const int b = row / chunk;
            const int group = blockIdx.y;
            const int lane = threadIdx.x & 31;
            const int head = group * ( NH / NKV ) + ( threadIdx.x >> 5 );
            const int channels = HS / 32;

            const T* query = Q + ( static_cast<std::int64_t>( row ) * NH + head ) * HS;
            const T* keys = K + static_cast<std::int64_t>( b * NKV + group ) * capacity * HS;
            const T* values = V + static_cast<std::int64_t>( b * NKV + group ) * capacity * HS;
            const int* rows = selected + static_cast<std::int64_t>( row ) * width;

            float q[ kMaxChannelsPerLane ];
            float acc[ kMaxChannelsPerLane ];

            for ( int i = 0; i < channels; ++i )
            {
                q[ i ] = widen( query[ lane + 32 * i ] );
                acc[ i ] = 0.0f;
            }

            float running_max = -INFINITY;
            float running_sum = 0.0f;

            for ( int j = 0; j < width; ++j )
            {
                const int position = rows[ j ];

                if ( position < 0 )
                    break;

                const T* key = keys + static_cast<std::int64_t>( position ) * HS;
                float dot = 0.0f;

                for ( int i = 0; i < channels; ++i )
                    dot += q[ i ] * widen( key[ lane + 32 * i ] );

                for ( int offset = 16; offset > 0; offset >>= 1 )
                    dot += __shfl_xor_sync( 0xffffffffu, dot, offset );

                const float score = dot * scale;
                const float next_max = fmaxf( running_max, score );
                const float correction = expf( running_max - next_max );
                const float weight = expf( score - next_max );
                const T* value = values + static_cast<std::int64_t>( position ) * HS;

                running_sum = running_sum * correction + weight;

                for ( int i = 0; i < channels; ++i )
                    acc[ i ] = acc[ i ] * correction + weight * widen( value[ lane + 32 * i ] );

                running_max = next_max;
            }

            T* out = Y + ( static_cast<std::int64_t>( row ) * NH + head ) * HS;
            const float inverse = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;

            for ( int i = 0; i < channels; ++i )
                out[ lane + 32 * i ] = narrow<T>( acc[ i ] * inverse );
        }

        constexpr int kMergeThreads = 256;

        // Positions one pass of the merge covers, a byte each in shared memory; a longer cache takes more passes.
        constexpr int kMergePositions = 32768;
        constexpr int kMergeWords = kMergePositions / 4;
        constexpr int kMergeWordsPerThread = kMergeWords / kMergeThreads;

        // One CTA per (sequence, block of queries). Each selected position sets its query's bit in that position's byte;
        // the bytes that hold any bit, in position order, are the block's merged list.
        __global__ void merge_selections_kernel(
            std::uint32_t* __restrict__ entries, int* __restrict__ counts, const int* __restrict__ selected,
            int chunk, int width, int queries_per_block, int blocks_per_batch, int stride )
        {
            extern __shared__ std::uint32_t s_chosen[];
            int* s_offsets = reinterpret_cast<int*>( s_chosen + kMergeWords );

            const int tid = threadIdx.x;
            const int first_query = blockIdx.x * queries_per_block;
            const int queries = min( queries_per_block, chunk - first_query );
            const int listed = queries * width;
            const int* rows = selected + ( static_cast<std::int64_t>( blockIdx.y ) * chunk + first_query ) * width;
            const int block = blockIdx.y * blocks_per_batch + blockIdx.x;
            std::uint32_t* out = entries + static_cast<std::int64_t>( block ) * stride;

            int written = 0;
            int first_position = 0;

            while ( true )
            {
                for ( int word = tid; word < kMergeWords; word += kMergeThreads )
                    s_chosen[ word ] = 0u;

                __syncthreads();

                bool beyond = false;

                for ( int i = tid; i < listed; i += kMergeThreads )
                {
                    const int position = rows[ i ];
                    const int local = position - first_position;

                    if ( position >= 0 && local >= 0 && local < kMergePositions )
                        atomicOr( &s_chosen[ local >> 2 ], 1u << ( i / width + 8 * ( local & 3 ) ) );

                    beyond = beyond || local >= kMergePositions;
                }

                const bool more = __syncthreads_or( beyond );
                const int first_word = tid * kMergeWordsPerThread;
                int found = 0;

                for ( int word = first_word; word < first_word + kMergeWordsPerThread; ++word )
                {
                    const std::uint32_t chosen = s_chosen[ word ];

                    for ( int byte = 0; byte < 4; ++byte )
                        found += ( ( chosen >> ( 8 * byte ) ) & 0xffu ) != 0u;
                }

                s_offsets[ tid ] = found;
                __syncthreads();

                int offset = written;
                int total = 0;

                for ( int thread = 0; thread < kMergeThreads; ++thread )
                {
                    offset += thread < tid ? s_offsets[ thread ] : 0;
                    total += s_offsets[ thread ];
                }

                for ( int word = first_word; word < first_word + kMergeWordsPerThread; ++word )
                {
                    const std::uint32_t chosen = s_chosen[ word ];

                    for ( int byte = 0; byte < 4; ++byte )
                    {
                        const std::uint32_t mask = ( chosen >> ( 8 * byte ) ) & 0xffu;

                        if ( mask != 0u )
                        {
                            const std::uint32_t position = static_cast<std::uint32_t>( first_position + 4 * word + byte );
                            out[ offset++ ] = ( position << kSelectedQueryBits ) | mask;
                        }
                    }
                }

                written += total;

                if ( !more )
                    break;

                first_position += kMergePositions;
                __syncthreads();
            }

            if ( tid == 0 )
                counts[ block ] = written;
        }

        static_assert( kSelectedQueryBits == 8, "the merge keeps one byte a position" );

        // Entries hold a position in the bits above the query mask.
        constexpr int kMergeCapacityLimit = 1 << ( 32 - kSelectedQueryBits );

        /// How a chunk's selections merge; queries_per_block is 0 where the packed kernel does not serve the shape.
        MergedSelection mergedShape( int chunk, int group_size, int head_size, int cache_capacity, int width )
        {
            MergedSelection merged{};

            if ( cache_capacity > kMergeCapacityLimit )
                return merged;

            merged.queries_per_block = cuda_gqa_flash_selected_queries_per_block( head_size, group_size );

            if ( merged.queries_per_block > 0 )
            {
                merged.blocks_per_batch = ceil_div( chunk, merged.queries_per_block );
                merged.stride = std::min( cache_capacity, merged.queries_per_block * width );
            }

            return merged;
        }

        template<typename T>
        void launchSelectedPrefill(
            const T* Q, const T* K, const T* V, T* Y, const int* selected,
            int B, int chunk, int NH, int NKV, int HS, int capacity, int width, float scale, cudaStream_t stream )
        {
            const dim3 grid( static_cast<unsigned>( B * chunk ), static_cast<unsigned>( NKV ) );
            const int threads = 32 * ( NH / NKV );

            selected_prefill_kernel<T><<<grid, threads, 0, stream>>>(
                Q, K, V, Y, selected, chunk, NH, NKV, HS, capacity, width, scale );

            cudaCheck( cudaGetLastError() );
        }

        /// Merges the chunk's selections into scratch and returns the lists, for a shape the packed kernel serves.
        MergedSelection launchMerge( const char* caller, const int* selected, void* scratch, MergedSelection merged,
            int B, int chunk, int width, cudaStream_t stream )
        {
            if ( scratch == nullptr )
                throw std::invalid_argument( std::string( caller ) + ": the merged selections need scratch" );

            std::uint32_t* entries = static_cast<std::uint32_t*>( scratch );
            int* counts = reinterpret_cast<int*>( entries
                + static_cast<std::size_t>( B ) * merged.blocks_per_batch * merged.stride );

            const dim3 grid( merged.blocks_per_batch, B );
            const std::size_t shared_bytes = kMergeWords * sizeof( std::uint32_t ) + kMergeThreads * sizeof( int );

            merge_selections_kernel<<<grid, kMergeThreads, shared_bytes, stream>>>(
                entries, counts, selected, chunk, width, merged.queries_per_block, merged.blocks_per_batch, merged.stride );

            cudaCheck( cudaGetLastError() );

            merged.entries = entries;
            merged.counts = counts;

            return merged;
        }
    }

    bool cuda_gqa_selected_prefill_supported( int head_size, int group_size )
    {
        return head_size % 32 == 0 && head_size / 32 <= kMaxChannelsPerLane && group_size >= 1 && group_size <= 32;
    }

    std::size_t cuda_gqa_selected_prefill_scratch_bytes(
        int B, int chunk, int group_size, int head_size, int cache_capacity, int width )
    {
        const MergedSelection merged = mergedShape( chunk, group_size, head_size, cache_capacity, width );
        const std::size_t blocks = static_cast<std::size_t>( B ) * merged.blocks_per_batch;

        return blocks * ( static_cast<std::size_t>( merged.stride ) * sizeof( std::uint32_t ) + sizeof( int ) );
    }

    void cuda_gqa_selected_prefill(
        const float* Q, const float* K, const float* V, float* Y, const int* selected,
        int B, int chunk, int NH, int NKV, int HS, int cache_capacity, int width, float scale, cudaStream_t stream )
    {
        launchSelectedPrefill( Q, K, V, Y, selected, B, chunk, NH, NKV, HS, cache_capacity, width, scale, stream );
    }

    void cuda_gqa_selected_prefill(
        const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* Y, const int* selected,
        void* scratch,
        int B, int chunk, int NH, int NKV, int HS, int cache_capacity, int width, float scale, cudaStream_t stream )
    {
        const MergedSelection shape = mergedShape( chunk, NH / NKV, HS, cache_capacity, width );

        if ( shape.queries_per_block == 0 )
        {
            launchSelectedPrefill( Q, K, V, Y, selected, B, chunk, NH, NKV, HS, cache_capacity, width, scale, stream );

            return;
        }

        const MergedSelection merged =
            launchMerge( "cuda_gqa_selected_prefill", selected, scratch, shape, B, chunk, width, stream );

        cuda_gqa_flash_selected_prefill_bf16( Q, K, V, Y, merged, B, chunk, NH, NKV, HS, cache_capacity, scale, stream );
    }

    bool cuda_gqa_selected_prefill_fp8_supported( int head_size, int group_size, int cache_capacity )
    {
        return mergedShape( 1, group_size, head_size, cache_capacity, 1 ).queries_per_block > 0;
    }

    void cuda_gqa_selected_prefill_fp8(
        const __nv_bfloat16* Q, const __nv_fp8_e4m3* K, const __nv_fp8_e4m3* V,
        const float* k_scales, const float* v_scales, __nv_bfloat16* Y, const int* selected, void* scratch,
        int B, int chunk, int NH, int NKV, int HS, int cache_capacity, int width, float scale, cudaStream_t stream )
    {
        const MergedSelection shape = mergedShape( chunk, NH / NKV, HS, cache_capacity, width );

        if ( shape.queries_per_block == 0 )
            throw std::invalid_argument( "cuda_gqa_selected_prefill_fp8: only the packed kernel reads an FP8 cache by a "
                "selection, and it does not serve this shape" );

        const MergedSelection merged =
            launchMerge( "cuda_gqa_selected_prefill_fp8", selected, scratch, shape, B, chunk, width, stream );

        cuda_gqa_flash_selected_prefill_fp8( Q, K, V, k_scales, v_scales, Y, merged, B, chunk, NH, NKV, HS, cache_capacity,
            scale, stream );
    }
}
