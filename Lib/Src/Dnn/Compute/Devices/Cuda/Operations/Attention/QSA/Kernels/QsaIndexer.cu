/**
 * @file QsaIndexer.cu
 * @brief Kernels and host launchers for Qwen sparse attention's indexer: the query rotation, the compressed keys, the
 * block scores and the selection, FP32 and BF16.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "QsaIndexer.cuh"
#include "../../../Encodings/Rope/Kernels/Rope.Angle.cuh"

namespace Mila::Dnn::Compute::Cuda::Qsa
{
    namespace
    {
        constexpr int kRopeBlockSize = 64;
        constexpr int kCompressBlockSize = 128;
        constexpr int kScoreWarps = 8;
        constexpr int kScoreBlocksPerWarp = 8;
        constexpr int kScoreBlocksPerCta = kScoreWarps * kScoreBlocksPerWarp;
        constexpr int kSelectBlockSize = 256;
        constexpr int kRadixBins = 256;

        __device__ __forceinline__ float load( float value ) { return value; }
        __device__ __forceinline__ float load( __nv_bfloat16 value ) { return __bfloat162float( value ); }

        template<typename T>
        __device__ __forceinline__ T store( float value );

        template<>
        __device__ __forceinline__ float store<float>( float value ) { return value; }

        template<>
        __device__ __forceinline__ __nv_bfloat16 store<__nv_bfloat16>( float value ) { return __float2bfloat16( value ); }

        /// The value as the precision holds it: a BF16 intermediate is rounded where the reference rounds it.
        template<typename T>
        __device__ __forceinline__ float rounded( float value ) { return load( store<T>( value ) ); }

        __device__ __forceinline__ int firstPosition( QsaPosition position )
        {
            return position.device ? *position.device : position.host;
        }

        __device__ __forceinline__ float warpSum( float value )
        {
            for ( int offset = 16; offset > 0; offset /= 2 )
            {
                value += __shfl_xor_sync( 0xffffffffu, value, offset );
            }

            return value;
        }

        // Pairs (i, i + rotary_dim / 2) inside the leading rotary_dim channels, as Qwen's rotate_half does on the
        // partial slice; the channels past rotary_dim are left as they are.
        template<typename T>
        __global__ void rope_queries_kernel( T* __restrict__ query, Rope::RopeAngleParameters angles, QsaIndexerShape shape,
            QsaPosition position )
        {
            const int row = blockIdx.x;
            const int token = ( row / shape.heads ) % shape.tokens;
            const int at = firstPosition( position ) + token;
            const int half = shape.rotary_dim / 2;
            T* head = query + static_cast<long long>( row ) * shape.head_dim;

            for ( int pair = threadIdx.x; pair < half; pair += blockDim.x )
            {
                float cos_value;
                float sin_value;
                Rope::rope_cos_sin( at, pair, angles, cos_value, sin_value );

                const float x = load( head[ pair ] );
                const float y = load( head[ pair + half ] );

                head[ pair ] = store<T>( x * cos_value - y * sin_value );
                head[ pair + half ] = store<T>( y * cos_value + x * sin_value );
            }
        }

        // One CTA per (sequence, candidate block); a candidate that does not complete inside the call returns.
        template<typename T>
        __global__ void compress_kernel( T* __restrict__ cache, const T* __restrict__ open_block, const T* __restrict__ keys,
            const T* __restrict__ norm_weight, Rope::RopeAngleParameters angles, QsaIndexerShape shape, QsaPosition position )
        {
            extern __shared__ float pooled[];
            __shared__ float partial[ kCompressBlockSize / 32 ];
            __shared__ float inverse_rms;

            const int sequence = blockIdx.x;
            const int first = firstPosition( position );
            const int ratio = shape.compress_ratio;
            const int block = first / ratio + blockIdx.y;
            const int last = block * ratio + ratio - 1;

            if ( last < first || last >= first + shape.tokens || block >= shape.max_blocks )
            {
                return;
            }

            const int d = shape.head_dim;
            float squares = 0.0f;

            for ( int i = threadIdx.x; i < d; i += blockDim.x )
            {
                float sum = 0.0f;

                for ( int r = 0; r < ratio; ++r )
                {
                    const int at = block * ratio + r;
                    const T value = at < first
                        ? open_block[ ( static_cast<long long>( sequence ) * ratio + at % ratio ) * d + i ]
                        : keys[ ( static_cast<long long>( sequence ) * shape.tokens + ( at - first ) ) * d + i ];

                    sum += load( value );
                }

                // The reference means in float and casts back to the keys' precision before the norm.
                const float mean = rounded<T>( sum / static_cast<float>( ratio ) );

                pooled[ i ] = mean;
                squares += mean * mean;
            }

            squares = warpSum( squares );

            if ( ( threadIdx.x & 31 ) == 0 )
            {
                partial[ threadIdx.x / 32 ] = squares;
            }

            __syncthreads();

            if ( threadIdx.x == 0 )
            {
                float total = 0.0f;

                for ( int w = 0; w < static_cast<int>( blockDim.x / 32 ); ++w )
                {
                    total += partial[ w ];
                }

                inverse_rms = rsqrtf( total / static_cast<float>( d ) + shape.epsilon );
            }

            __syncthreads();

            for ( int i = threadIdx.x; i < d; i += blockDim.x )
            {
                pooled[ i ] = rounded<T>( pooled[ i ] * inverse_rms * ( 1.0f + load( norm_weight[ i ] ) ) );
            }

            __syncthreads();

            const int half = shape.rotary_dim / 2;
            T* row = cache + ( static_cast<long long>( sequence ) * shape.max_blocks + block ) * d;

            for ( int i = threadIdx.x; i < d; i += blockDim.x )
            {
                float value = pooled[ i ];

                if ( i < shape.rotary_dim )
                {
                    const int pair = i < half ? i : i - half;
                    float cos_value;
                    float sin_value;
                    Rope::rope_cos_sin( block * ratio, pair, angles, cos_value, sin_value );

                    value = i < half
                        ? pooled[ i ] * cos_value - pooled[ i + half ] * sin_value
                        : pooled[ i ] * cos_value + pooled[ i - half ] * sin_value;
                }

                row[ i ] = store<T>( value );
            }
        }

        // One CTA per (sequence, slot): the slot's token, if it is in the block left open and inside the call.
        template<typename T>
        __global__ void store_open_block_kernel( T* __restrict__ open_block, const T* __restrict__ keys,
            QsaIndexerShape shape, QsaPosition position )
        {
            const int sequence = blockIdx.x;
            const int first = firstPosition( position );
            const int end = first + shape.tokens;
            const int ratio = shape.compress_ratio;
            const int at = ( end / ratio ) * ratio + static_cast<int>( blockIdx.y );

            if ( at < first || at >= end )
            {
                return;
            }

            const int d = shape.head_dim;
            const T* source = keys + ( static_cast<long long>( sequence ) * shape.tokens + ( at - first ) ) * d;
            T* target = open_block + ( static_cast<long long>( sequence ) * ratio + at % ratio ) * d;

            for ( int i = threadIdx.x; i < d; i += blockDim.x )
            {
                target[ i ] = source[ i ];
            }
        }

        // One CTA per (query row, run of kScoreBlocksPerCta blocks); a warp scores one block at a time, its lanes
        // across head_dim, so a block's key is read once and in order.
        template<typename T>
        __global__ void score_kernel( float* __restrict__ scores, const T* __restrict__ query, const T* __restrict__ cache,
            QsaIndexerShape shape, QsaPosition position, int row_begin, int rows, int score_stride )
        {
            extern __shared__ float query_heads[];

            const int sequence = blockIdx.x / rows;
            const int token = row_begin + static_cast<int>( blockIdx.x ) % rows;
            const int at = firstPosition( position ) + token;
            const int visible = ( at + 1 ) / shape.compress_ratio;
            const int block_begin = static_cast<int>( blockIdx.y ) * kScoreBlocksPerCta;

            if ( block_begin >= visible )
            {
                return;
            }

            const int d = shape.head_dim;
            const int width = shape.heads * d;
            const T* source = query + ( static_cast<long long>( sequence ) * shape.tokens + token ) * width;

            for ( int i = threadIdx.x; i < width; i += blockDim.x )
            {
                query_heads[ i ] = load( source[ i ] );
            }

            __syncthreads();

            const int warp = threadIdx.x / 32;
            const int lane = threadIdx.x & 31;
            const float scale = rsqrtf( static_cast<float>( d ) );
            float* row_scores = scores + static_cast<long long>( blockIdx.x ) * score_stride;

            for ( int b = block_begin + warp; b < min( visible, block_begin + kScoreBlocksPerCta ); b += kScoreWarps )
            {
                const T* key = cache + ( static_cast<long long>( sequence ) * shape.max_blocks + b ) * d;
                float total = 0.0f;

                for ( int h = 0; h < shape.heads; ++h )
                {
                    float dot = 0.0f;

                    for ( int i = lane; i < d; i += 32 )
                    {
                        dot += query_heads[ h * d + i ] * load( key[ i ] );
                    }

                    total += fmaxf( warpSum( dot ), 0.0f );
                }

                if ( lane == 0 )
                {
                    row_scores[ b ] = total * scale;
                }
            }
        }

        /// An unsigned key in the order of the floats: larger float, larger key.
        __device__ __forceinline__ unsigned int orderedKey( float value )
        {
            const unsigned int bits = __float_as_uint( value );

            return ( bits & 0x80000000u ) ? ~bits : ( bits | 0x80000000u );
        }

        /// Exclusive prefix sum of one flag per thread across the CTA; @p total receives the CTA's sum.
        __device__ int blockExclusiveScan( int flag, int* warp_sums, int& total )
        {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x / 32;
            const int warps = blockDim.x / 32;

            int inclusive = flag;

            for ( int offset = 1; offset < 32; offset *= 2 )
            {
                const int neighbour = __shfl_up_sync( 0xffffffffu, inclusive, offset );

                if ( lane >= offset )
                {
                    inclusive += neighbour;
                }
            }

            if ( lane == 31 )
            {
                warp_sums[ warp ] = inclusive;
            }

            __syncthreads();

            int before = 0;
            total = 0;

            for ( int w = 0; w < warps; ++w )
            {
                if ( w < warp )
                {
                    before += warp_sums[ w ];
                }

                total += warp_sums[ w ];
            }

            __syncthreads();

            return before + inclusive - flag;
        }

        // One CTA per query row. Past the budget, a radix select over the scores' ordered keys finds the cut, then
        // the kept blocks are written in block order: every block above the cut, and the lowest of those at it.
        __global__ void select_kernel( int* __restrict__ selected, const float* __restrict__ scores, QsaIndexerShape shape,
            QsaPosition position, int row_begin, int rows, int score_stride )
        {
            __shared__ unsigned int histogram[ kRadixBins ];
            __shared__ unsigned int cut_prefix;
            __shared__ unsigned int cut_mask;
            __shared__ int still_needed;
            __shared__ int warp_sums[ kSelectBlockSize / 32 ];

            const int sequence = blockIdx.x / rows;
            const int token = row_begin + static_cast<int>( blockIdx.x ) % rows;
            const int at = firstPosition( position ) + token;
            const int ratio = shape.compress_ratio;
            const int visible = ( at + 1 ) / ratio;
            const int width = shape.selection_width;
            int* out = selected + ( static_cast<long long>( sequence ) * shape.tokens + token ) * width;

            if ( visible <= shape.block_budget )
            {
                for ( int i = threadIdx.x; i < width; i += blockDim.x )
                {
                    out[ i ] = i <= at ? i : -1;
                }

                return;
            }

            const float* row_scores = scores + static_cast<long long>( blockIdx.x ) * score_stride;
            const int keep = shape.block_budget;

            if ( threadIdx.x == 0 )
            {
                cut_prefix = 0u;
                cut_mask = 0u;
                still_needed = keep;
            }

            for ( int shift = 24; shift >= 0; shift -= 8 )
            {
                for ( int i = threadIdx.x; i < kRadixBins; i += blockDim.x )
                {
                    histogram[ i ] = 0u;
                }

                __syncthreads();

                const unsigned int prefix = cut_prefix;
                const unsigned int mask = cut_mask;

                for ( int b = threadIdx.x; b < visible; b += blockDim.x )
                {
                    const unsigned int key = orderedKey( row_scores[ b ] );

                    if ( ( key & mask ) == prefix )
                    {
                        atomicAdd( &histogram[ ( key >> shift ) & 0xFFu ], 1u );
                    }
                }

                __syncthreads();

                if ( threadIdx.x == 0 )
                {
                    int above = 0;

                    for ( int digit = kRadixBins - 1; digit >= 0; --digit )
                    {
                        const int count = static_cast<int>( histogram[ digit ] );

                        if ( above + count >= still_needed )
                        {
                            cut_prefix = prefix | ( static_cast<unsigned int>( digit ) << shift );
                            cut_mask = mask | ( 0xFFu << shift );
                            still_needed -= above;
                            break;
                        }

                        above += count;
                    }
                }

                __syncthreads();
            }

            // cut_prefix is the key of the last block kept; still_needed of the blocks equal to it are kept.
            const unsigned int cut = cut_prefix;
            const int equal_kept = still_needed;
            int slot_base = 0;
            int equal_base = 0;

            for ( int tile = 0; tile < visible; tile += blockDim.x )
            {
                const int b = tile + static_cast<int>( threadIdx.x );
                const unsigned int key = b < visible ? orderedKey( row_scores[ b ] ) : 0u;
                const int is_equal = ( b < visible && key == cut ) ? 1 : 0;

                int equal_total = 0;
                const int equal_rank = equal_base + blockExclusiveScan( is_equal, warp_sums, equal_total );
                const int kept = ( b < visible && ( key > cut || ( is_equal && equal_rank < equal_kept ) ) ) ? 1 : 0;

                int kept_total = 0;
                const int slot = slot_base + blockExclusiveScan( kept, warp_sums, kept_total );

                if ( kept )
                {
                    for ( int r = 0; r < ratio; ++r )
                    {
                        out[ slot * ratio + r ] = b * ratio + r;
                    }
                }

                slot_base += kept_total;
                equal_base += equal_total;
            }

            const int tail_begin = visible * ratio;
            const int tail = at + 1 - tail_begin;

            for ( int i = threadIdx.x; i < width - keep * ratio; i += blockDim.x )
            {
                out[ keep * ratio + i ] = i < tail ? tail_begin + i : -1;
            }
        }

        template<typename T>
        void ropeQueries( T* query, const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape,
            QsaPosition position, cudaStream_t stream )
        {
            const int rows = shape.batch * shape.tokens * shape.heads;

            rope_queries_kernel<T><<<rows, kRopeBlockSize, 0, stream>>>( query, angles, shape, position );
            cudaCheck( cudaGetLastError() );
        }

        template<typename T>
        void compress( T* cache, const T* open_block, const T* keys, const T* norm_weight,
            const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape, QsaPosition position, cudaStream_t stream )
        {
            // Blocks that can complete in a call of T tokens, wherever it starts.
            const dim3 grid( shape.batch, shape.tokens / shape.compress_ratio + 1 );
            const size_t shared = static_cast<size_t>( shape.head_dim ) * sizeof( float );

            compress_kernel<T><<<grid, kCompressBlockSize, shared, stream>>>(
                cache, open_block, keys, norm_weight, angles, shape, position );
            cudaCheck( cudaGetLastError() );
        }

        template<typename T>
        void storeOpenBlock( T* open_block, const T* keys, const QsaIndexerShape& shape, QsaPosition position,
            cudaStream_t stream )
        {
            const dim3 grid( shape.batch, shape.compress_ratio );

            store_open_block_kernel<T><<<grid, kCompressBlockSize, 0, stream>>>( open_block, keys, shape, position );
            cudaCheck( cudaGetLastError() );
        }

        template<typename T>
        void score( float* scores, const T* query, const T* cache, const QsaIndexerShape& shape, QsaPosition position,
            int row_begin, int rows, int score_stride, int grid_blocks, cudaStream_t stream )
        {
            if ( grid_blocks <= 0 )
            {
                return;
            }

            const dim3 grid( shape.batch * rows, ( grid_blocks + kScoreBlocksPerCta - 1 ) / kScoreBlocksPerCta );
            const size_t shared = static_cast<size_t>( shape.heads ) * shape.head_dim * sizeof( float );

            score_kernel<T><<<grid, kScoreWarps * 32, shared, stream>>>(
                scores, query, cache, shape, position, row_begin, rows, score_stride );
            cudaCheck( cudaGetLastError() );
        }
    }

    void cuda_qsa_rope_queries_fp32( float* query, const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream )
    {
        ropeQueries( query, angles, shape, position, stream );
    }

    void cuda_qsa_rope_queries_bf16( __nv_bfloat16* query, const Rope::RopeAngleParameters& angles,
        const QsaIndexerShape& shape, QsaPosition position, cudaStream_t stream )
    {
        ropeQueries( query, angles, shape, position, stream );
    }

    void cuda_qsa_compress_fp32( float* cache, const float* open_block, const float* keys, const float* norm_weight,
        const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape, QsaPosition position, cudaStream_t stream )
    {
        compress( cache, open_block, keys, norm_weight, angles, shape, position, stream );
    }

    void cuda_qsa_compress_bf16( __nv_bfloat16* cache, const __nv_bfloat16* open_block, const __nv_bfloat16* keys,
        const __nv_bfloat16* norm_weight, const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream )
    {
        compress( cache, open_block, keys, norm_weight, angles, shape, position, stream );
    }

    void cuda_qsa_store_open_block_fp32( float* open_block, const float* keys, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream )
    {
        storeOpenBlock( open_block, keys, shape, position, stream );
    }

    void cuda_qsa_store_open_block_bf16( __nv_bfloat16* open_block, const __nv_bfloat16* keys, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream )
    {
        storeOpenBlock( open_block, keys, shape, position, stream );
    }

    void cuda_qsa_score_fp32( float* scores, const float* query, const float* cache, const QsaIndexerShape& shape,
        QsaPosition position, int row_begin, int rows, int score_stride, int grid_blocks, cudaStream_t stream )
    {
        score( scores, query, cache, shape, position, row_begin, rows, score_stride, grid_blocks, stream );
    }

    void cuda_qsa_score_bf16( float* scores, const __nv_bfloat16* query, const __nv_bfloat16* cache,
        const QsaIndexerShape& shape, QsaPosition position, int row_begin, int rows, int score_stride, int grid_blocks,
        cudaStream_t stream )
    {
        score( scores, query, cache, shape, position, row_begin, rows, score_stride, grid_blocks, stream );
    }

    void cuda_qsa_select( int* selected, const float* scores, const QsaIndexerShape& shape, QsaPosition position,
        int row_begin, int rows, int score_stride, cudaStream_t stream )
    {
        select_kernel<<<shape.batch * rows, kSelectBlockSize, 0, stream>>>(
            selected, scores, shape, position, row_begin, rows, score_stride );
        cudaCheck( cudaGetLastError() );
    }
}
