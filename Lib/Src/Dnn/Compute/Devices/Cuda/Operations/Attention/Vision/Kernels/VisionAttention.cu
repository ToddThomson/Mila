// VisionAttention.cu
//
// Attention for a vision tower: every patch attends every patch, no cache and no mask. FlashAttention's loop, a block of
// query rows against the keys tile by tile with the softmax kept running (Dao et al., "FlashAttention", arXiv 2205.14135).
//
// A block is 64 query rows of one head, 16 a warp; a tile is 64 keys. A head is 72 wide and the QK contraction runs over
// 16 at a time, so Q and K take 8 zero channels to 80. V needs none: its channels are the MMA's N, 9 groups of 8.
//
// m16n8k16 .f32.bf16.bf16.f32 fragments, g = lane / 4, t = lane % 4 (as Gqa.Flash.WideHead.cu states them):
//   A[16x16] a0={A[g][2t],A[g][2t+1]} a1={A[g+8][2t],..} a2={A[g][2t+8],..} a3={A[g+8][2t+8],..}
//   B[16x8]  b0={B[2t][g],B[2t+1][g]} b1={B[2t+8][g],B[2t+9][g]}
//   C[16x8]  c0=C[g][2t] c1=C[g][2t+1] c2=C[g+8][2t] c3=C[g+8][2t+1]
// Two neighbouring C tiles of scores hold exactly one A tile of probabilities, lane for lane.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>
#include "CudaUtils.h"
#include "VisionAttention.cuh"

namespace Mila::Dnn::Compute::Cuda::Vision
{
    namespace
    {
        constexpr int kHeadSize = kVisionHeadSize;
        constexpr int kPaddedSize = 80;
        constexpr int kWarps = 4;
        constexpr int kThreads = kWarps * 32;
        constexpr int kWarpRows = 16;
        constexpr int kRows = kWarps * kWarpRows;
        constexpr int kKeys = 64;
        constexpr int kKeyGroups = kKeys / 8;
        constexpr int kKeySteps = kKeys / 16;
        constexpr int kChannelSteps = kPaddedSize / 16;
        constexpr int kValueGroups = kHeadSize / 8;
        constexpr int kStages = 2;
        constexpr int kChunksPerRow = kHeadSize / 8;          // 16-byte pieces of a row
        constexpr int kTileChunks = kKeys * kChunksPerRow;

        constexpr std::size_t kKeyStageElements = static_cast<std::size_t>( kKeys ) * kPaddedSize;
        constexpr std::size_t kValueStageElements = static_cast<std::size_t>( kKeys ) * kHeadSize;
        constexpr std::size_t kSharedBytes = kStages * ( kKeyStageElements + kValueStageElements ) * sizeof( __nv_bfloat16 );

        static_assert( kSharedBytes <= 48 * 1024, "within what every device gives a block" );

        constexpr int kPairs = kHeadSize / 2;
        constexpr int kAxisPairs = kPairs / 2;

        struct AxisFrequencies
        {
            float value[ kAxisPairs ];
        };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __device__ __forceinline__ void mma_m16n8k16_bf16( float* c, const uint32_t* a, uint32_t b0, uint32_t b1 )
        {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"( c[ 0 ] ), "+f"( c[ 1 ] ), "+f"( c[ 2 ] ), "+f"( c[ 3 ] )
                : "r"( a[ 0 ] ), "r"( a[ 1 ] ), "r"( a[ 2 ] ), "r"( a[ 3 ] ), "r"( b0 ), "r"( b1 ) );
        }

        __device__ __forceinline__ uint32_t shared_address( const void* pointer )
        {
            return static_cast<uint32_t>( __cvta_generic_to_shared( pointer ) );
        }

        __device__ __forceinline__ void ldmatrix_x4( uint32_t* r, uint32_t address )
        {
            asm volatile( "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"( r[ 0 ] ), "=r"( r[ 1 ] ), "=r"( r[ 2 ] ), "=r"( r[ 3 ] ) : "r"( address ) );
        }

        __device__ __forceinline__ void ldmatrix_x2_trans( uint32_t* r, uint32_t address )
        {
            asm volatile( "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                : "=r"( r[ 0 ] ), "=r"( r[ 1 ] ) : "r"( address ) );
        }

        __device__ __forceinline__ uint32_t pack_bf16( float low, float high )
        {
            const __nv_bfloat162 packed = __floats2bfloat162_rn( low, high );

            return *reinterpret_cast<const uint32_t*>( &packed );
        }

        // The largest, or the sum, of a value over the four lanes that share a query row.
        __device__ __forceinline__ float row_max( float value )
        {
            const int lane = threadIdx.x & 31;
            value = fmaxf( value, __shfl_sync( 0xffffffffu, value, lane ^ 1 ) );

            return fmaxf( value, __shfl_sync( 0xffffffffu, value, lane ^ 2 ) );
        }

        __device__ __forceinline__ float row_sum( float value )
        {
            const int lane = threadIdx.x & 31;
            value += __shfl_sync( 0xffffffffu, value, lane ^ 1 );

            return value + __shfl_sync( 0xffffffffu, value, lane ^ 2 );
        }
#endif

        __global__ void __launch_bounds__( 256 )
        vision_rope_kernel( __nv_bfloat16* __restrict__ values, const int* __restrict__ positions,
            AxisFrequencies frequencies, int patches, int heads, bool whole_head )
        {
            const std::size_t index = static_cast<std::size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
            const std::size_t row = index / kPairs;
            const int pair = static_cast<int>( index % kPairs );

            if ( row >= static_cast<std::size_t>( patches ) * heads )
                return;

            const int axis = pair / kAxisPairs;
            const int frequency = pair % kAxisPairs;
            const int low = whole_head ? pair : axis * kPairs + frequency;
            const int high = low + ( whole_head ? kPairs : kAxisPairs );

            float sine;
            float cosine;
            sincosf( static_cast<float>( positions[ row / heads * 2 + axis ] ) * frequencies.value[ frequency ], &sine, &cosine );

            __nv_bfloat16* head = values + row * kHeadSize;
            const float a = __bfloat162float( head[ low ] );
            const float b = __bfloat162float( head[ high ] );
            head[ low ] = __float2bfloat16_rn( a * cosine - b * sine );
            head[ high ] = __float2bfloat16_rn( b * cosine + a * sine );
        }

        __global__ void __launch_bounds__( kThreads )
        vision_attention_kernel( const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
            const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ Y, int patches, int heads, float scale )
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int tid = threadIdx.x;
            const int lane = tid & 31;
            const int g = lane >> 2;
            const int t = lane & 3;
            const int head = blockIdx.y;
            const int first_row = blockIdx.x * kRows + ( tid >> 5 ) * kWarpRows + g;
            const int rows[ 2 ] = { first_row, first_row + 8 };
            const bool active[ 2 ] = { rows[ 0 ] < patches, rows[ 1 ] < patches };
            const int tiles = ( patches + kKeys - 1 ) / kKeys;

            const auto rowOffset = [&]( int patch ) -> std::size_t
            {
                return ( static_cast<std::size_t>( patch ) * heads + head ) * kHeadSize;
            };

            extern __shared__ __align__( 16 ) char shared[];
            __nv_bfloat16* s_k = reinterpret_cast<__nv_bfloat16*>( shared );
            __nv_bfloat16* s_v = s_k + kStages * kKeyStageElements;

            // The padding channels stay zero for the block's life, and a short last tile leaves rows whose zero probability
            // still multiplies them, so no row may start as whatever was there.
            for ( std::size_t i = tid; i < kSharedBytes / sizeof( uint4 ); i += kThreads )
                reinterpret_cast<uint4*>( shared )[ i ] = make_uint4( 0u, 0u, 0u, 0u );

            __syncthreads();

            // Q's rows in registers, as the MMA's A.
            uint32_t q[ kChannelSteps ][ 4 ];

#pragma unroll
            for ( int step = 0; step < kChannelSteps; ++step )
            {
#pragma unroll
                for ( int part = 0; part < 4; ++part )
                {
                    const int channel = step * 16 + ( part >> 1 ) * 8 + 2 * t;
                    const int r = part & 1;

                    q[ step ][ part ] = ( channel < kHeadSize && active[ r ] )
                        ? *reinterpret_cast<const uint32_t*>( Q + rowOffset( rows[ r ] ) + channel )
                        : 0u;
                }
            }

            // One tile of keys and values into its stage. A tile that does not exist loads nothing and still commits, so
            // the pipeline's count holds.
            const auto load = [&]( int tile )
            {
                const int stage = tile % kStages;

#pragma unroll
                for ( int i = 0; i < ( kTileChunks + kThreads - 1 ) / kThreads; ++i )
                {
                    const int chunk = tid + i * kThreads;
                    const int key = chunk / kChunksPerRow;
                    const int column = chunk % kChunksPerRow * 8;
                    const int patch = tile * kKeys + key;

                    if ( chunk < kTileChunks && patch < patches )
                    {
                        const std::size_t source = rowOffset( patch ) + column;
                        __pipeline_memcpy_async( s_k + stage * kKeyStageElements + key * kPaddedSize + column, K + source, 16 );
                        __pipeline_memcpy_async( s_v + stage * kValueStageElements + key * kHeadSize + column, V + source, 16 );
                    }
                }

                __pipeline_commit();
            };

            float o[ kValueGroups ][ 4 ] = {};
            float peak[ 2 ] = { -CUDART_INF_F, -CUDART_INF_F };
            float total[ 2 ] = { 0.0f, 0.0f };

            load( 0 );

            for ( int tile = 0; tile < tiles; ++tile )
            {
                load( tile + 1 );
                __pipeline_wait_prior( 1 );
                __syncthreads();

                const __nv_bfloat16* keys = s_k + tile % kStages * kKeyStageElements;
                const __nv_bfloat16* values = s_v + tile % kStages * kValueStageElements;

                float s[ kKeyGroups ][ 4 ] = {};

#pragma unroll
                for ( int step = 0; step < kChannelSteps; ++step )
                {
#pragma unroll
                    for ( int pair = 0; pair < kKeyGroups / 2; ++pair )
                    {
                        const int key = pair * 16 + ( lane >> 4 ) * 8 + ( lane & 7 );
                        const int channel = step * 16 + ( ( lane >> 3 ) & 1 ) * 8;
                        uint32_t b[ 4 ];
                        ldmatrix_x4( b, shared_address( keys + key * kPaddedSize + channel ) );
                        mma_m16n8k16_bf16( s[ 2 * pair ], q[ step ], b[ 0 ], b[ 1 ] );
                        mma_m16n8k16_bf16( s[ 2 * pair + 1 ], q[ step ], b[ 2 ], b[ 3 ] );
                    }
                }

                // The softmax so far, rescaled to the new largest score.
                float tile_peak[ 2 ] = { -CUDART_INF_F, -CUDART_INF_F };

#pragma unroll
                for ( int group = 0; group < kKeyGroups; ++group )
                {
#pragma unroll
                    for ( int e = 0; e < 4; ++e )
                    {
                        const int key = tile * kKeys + group * 8 + 2 * t + ( e & 1 );
                        s[ group ][ e ] = key < patches ? s[ group ][ e ] * scale : -CUDART_INF_F;
                        tile_peak[ e >> 1 ] = fmaxf( tile_peak[ e >> 1 ], s[ group ][ e ] );
                    }
                }

                float carried[ 2 ];
                float tile_total[ 2 ] = { 0.0f, 0.0f };

#pragma unroll
                for ( int r = 0; r < 2; ++r )
                {
                    const float next = fmaxf( peak[ r ], row_max( tile_peak[ r ] ) );
                    carried[ r ] = __expf( peak[ r ] - next );
                    peak[ r ] = next;
                }

#pragma unroll
                for ( int group = 0; group < kKeyGroups; ++group )
                {
#pragma unroll
                    for ( int e = 0; e < 4; ++e )
                    {
                        s[ group ][ e ] = __expf( s[ group ][ e ] - peak[ e >> 1 ] );
                        tile_total[ e >> 1 ] += s[ group ][ e ];
                    }
                }

#pragma unroll
                for ( int r = 0; r < 2; ++r )
                    total[ r ] = total[ r ] * carried[ r ] + row_sum( tile_total[ r ] );

                uint32_t p[ kKeySteps ][ 4 ];

#pragma unroll
                for ( int step = 0; step < kKeySteps; ++step )
                {
                    p[ step ][ 0 ] = pack_bf16( s[ 2 * step ][ 0 ], s[ 2 * step ][ 1 ] );
                    p[ step ][ 1 ] = pack_bf16( s[ 2 * step ][ 2 ], s[ 2 * step ][ 3 ] );
                    p[ step ][ 2 ] = pack_bf16( s[ 2 * step + 1 ][ 0 ], s[ 2 * step + 1 ][ 1 ] );
                    p[ step ][ 3 ] = pack_bf16( s[ 2 * step + 1 ][ 2 ], s[ 2 * step + 1 ][ 3 ] );
                }

#pragma unroll
                for ( int group = 0; group < kValueGroups; ++group )
                {
#pragma unroll
                    for ( int e = 0; e < 4; ++e )
                        o[ group ][ e ] *= carried[ e >> 1 ];

#pragma unroll
                    for ( int step = 0; step < kKeySteps; ++step )
                    {
                        const int key = step * 16 + ( lane & 15 );
                        uint32_t b[ 2 ];
                        ldmatrix_x2_trans( b, shared_address( values + key * kHeadSize + group * 8 ) );
                        mma_m16n8k16_bf16( o[ group ], p[ step ], b[ 0 ], b[ 1 ] );
                    }
                }

                // The next load writes this stage: every warp must be done with it.
                __syncthreads();
            }

            const float inverse[ 2 ] = { 1.0f / total[ 0 ], 1.0f / total[ 1 ] };

#pragma unroll
            for ( int r = 0; r < 2; ++r )
            {
                if ( !active[ r ] )
                    continue;

                uint32_t* out = reinterpret_cast<uint32_t*>( Y + rowOffset( rows[ r ] ) );

#pragma unroll
                for ( int group = 0; group < kValueGroups; ++group )
                    out[ group * 4 + t ] = pack_bf16( o[ group ][ 2 * r ] * inverse[ r ], o[ group ][ 2 * r + 1 ] * inverse[ r ] );
            }
#endif // __CUDA_ARCH__ >= 800
        }
    }

    void cuda_vision_rope_bf16( __nv_bfloat16* values, const int* positions, int patches, int heads,
        bool whole_head, float theta, cudaStream_t stream )
    {
        AxisFrequencies frequencies;

        for ( int i = 0; i < kAxisPairs; ++i )
            frequencies.value[ i ] = powf( theta, -static_cast<float>( i ) / kAxisPairs );

        constexpr int kRopeThreads = 256;
        const std::size_t pairs = static_cast<std::size_t>( patches ) * heads * kPairs;
        const unsigned blocks = static_cast<unsigned>( ( pairs + kRopeThreads - 1 ) / kRopeThreads );

        vision_rope_kernel <<< blocks, kRopeThreads, 0, stream >>> ( values, positions, frequencies, patches, heads, whole_head );
        cudaCheck( cudaGetLastError() );
    }

    void cuda_vision_attention_bf16( const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
        __nv_bfloat16* Y, int patches, int heads, float scale, cudaStream_t stream )
    {
        const dim3 grid( ( patches + kRows - 1 ) / kRows, heads );

        vision_attention_kernel <<< grid, kThreads, kSharedBytes, stream >>> ( Q, K, V, Y, patches, heads, scale );
        cudaCheck( cudaGetLastError() );
    }
}
