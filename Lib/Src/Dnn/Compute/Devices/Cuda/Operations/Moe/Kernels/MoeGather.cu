// Q4_0 expert bank decode kernels: the gated and combine passes as gather-matvecs. See Moe.cuh.

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "Moe.cuh"
// Shared activation math source, at the depth-relative path the elementwise kernel uses.
#include "../../../../../../Components/Activations/Activation/Kernels/ElementwiseActivation.h"

namespace Mila::Dnn::Compute::Cuda::Moe
{
    namespace
    {
        // A Q4_0 group: 32 codes, 16 bytes, one lane's unit of work.
        constexpr int kGroup = 32;
        constexpr int kWarpsPerBlock = 8;

        // Outputs per warp. Register-limited to two blocks a multiprocessor, a warp with one row had one load in flight
        // per lane per step; these put two and four there, and the combine's staged values serve four columns.
        constexpr int kUnitsPerWarp = 2;
        constexpr int kColumnsPerWarp = 2;

        // A group's 32 FP32 gated values stride 36 floats in shared memory: the eight lanes of a quarter-warp read
        // float4 k of eight consecutive groups, and without the pad all eight land in one bank.
        constexpr int kPaddedGroup = 36;

        // ( code - 8 ) exactly: the code in the low mantissa bits of 2^23, minus 2^23 + 8.
        __device__ __forceinline__ float centered_code( uint32_t word, int index )
        {
            return __uint_as_float( 0x4B000000u | ( ( word >> ( 4 * index ) ) & 0xFu ) ) - 8388616.0f;
        }

        __device__ __forceinline__ float warp_sum( float value )
        {
#pragma unroll
            for ( int offset = 16; offset > 0; offset >>= 1 )
            {
                value += __shfl_xor_sync( 0xffffffff, value, offset );
            }

            return value;
        }

        // Both rows' group sums of x * ( code - 8 ) over the same 32 activations, low nibble the even column.
        __device__ __forceinline__ void group_dot_pair_bf16(
            const int4 gate_codes, const int4 up_codes, const __nv_bfloat16* x, float& gate_sum, float& up_sum )
        {
            const uint32_t gate_words[ 4 ] = {
                static_cast<uint32_t>( gate_codes.x ), static_cast<uint32_t>( gate_codes.y ),
                static_cast<uint32_t>( gate_codes.z ), static_cast<uint32_t>( gate_codes.w ) };
            const uint32_t up_words[ 4 ] = {
                static_cast<uint32_t>( up_codes.x ), static_cast<uint32_t>( up_codes.y ),
                static_cast<uint32_t>( up_codes.z ), static_cast<uint32_t>( up_codes.w ) };

            gate_sum = 0.0f;
            up_sum = 0.0f;

#pragma unroll
            for ( int word = 0; word < 4; ++word )
            {
                const int4 raw = *reinterpret_cast<const int4*>( x + word * 8 );
                const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>( &raw );

#pragma unroll
                for ( int pair = 0; pair < 4; ++pair )
                {
                    const float2 value = __bfloat1622float2( pairs[ pair ] );

                    gate_sum += value.x * centered_code( gate_words[ word ], 2 * pair )
                              + value.y * centered_code( gate_words[ word ], 2 * pair + 1 );
                    up_sum += value.x * centered_code( up_words[ word ], 2 * pair )
                            + value.y * centered_code( up_words[ word ], 2 * pair + 1 );
                }
            }
        }

        // A group's sum of g * ( code - 8 ), g 16-byte aligned in shared memory.
        __device__ __forceinline__ float group_dot_fp32( const int4 codes, const float* g )
        {
            const uint32_t words[ 4 ] = {
                static_cast<uint32_t>( codes.x ), static_cast<uint32_t>( codes.y ),
                static_cast<uint32_t>( codes.z ), static_cast<uint32_t>( codes.w ) };

            float even = 0.0f;
            float odd = 0.0f;

#pragma unroll
            for ( int word = 0; word < 4; ++word )
            {
                const float4 low = *reinterpret_cast<const float4*>( g + word * 8 );
                const float4 high = *reinterpret_cast<const float4*>( g + word * 8 + 4 );
                float& sum = ( word % 2 == 0 ) ? even : odd;

                sum += low.x * centered_code( words[ word ], 0 ) + low.y * centered_code( words[ word ], 1 )
                     + low.z * centered_code( words[ word ], 2 ) + low.w * centered_code( words[ word ], 3 )
                     + high.x * centered_code( words[ word ], 4 ) + high.y * centered_code( words[ word ], 5 )
                     + high.z * centered_code( words[ word ], 6 ) + high.w * centered_code( words[ word ], 7 );
            }

            return even + odd;
        }

        // Several tokens' blocks for the same rows run together under kTokenFirst, so an expert two tokens chose is read
        // from memory once and from L2 for the other (Gemma4Mtp.md 4.7). Only which block is which changes.
        template<typename TFunctor, bool kTokenFirst>
        __global__ void __launch_bounds__( 32 * kWarpsPerBlock, 2 ) moe_gated_gather_int4_kernel(
            const __nv_bfloat16* __restrict__ input, const Int4ExpertRows* __restrict__ gate_up,
            const int32_t* __restrict__ indices, float* __restrict__ gated,
            int tokens, int hidden, int intermediate, int experts, int top_k, TFunctor functor, int32_t* uses )
        {
            // One block counts every choice of the call.
            if ( uses != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.y == 0 )
            {
                for ( int choice = threadIdx.x; choice < tokens * top_k; choice += 32 )
                {
                    const int32_t chosen = indices[ choice ];

                    if ( chosen >= 0 && chosen < experts )
                    {
                        atomicAdd( uses + chosen, 1 );
                    }
                }
            }

            int chunk;
            int slot;
            int64_t token;

            if constexpr ( kTokenFirst )
            {
                token = blockIdx.x % tokens;
                slot = ( blockIdx.x / tokens ) % top_k;
                chunk = blockIdx.x / ( tokens * top_k );
            }
            else
            {
                chunk = blockIdx.x;
                slot = blockIdx.y;
                token = blockIdx.z;
            }

            const int first_unit = ( chunk * kWarpsPerBlock + threadIdx.y ) * kUnitsPerWarp;

            if ( first_unit >= intermediate )
            {
                return;
            }

            const int64_t first_cell = ( token * top_k + slot ) * intermediate + first_unit;
            const int32_t expert = indices[ token * top_k + slot ];

            if ( expert < 0 || expert >= experts )
            {
                if ( threadIdx.x == 0 )
                {
                    for ( int u = 0; u < kUnitsPerWarp && first_unit + u < intermediate; ++u )
                    {
                        gated[ first_cell + u ] = NAN;
                    }
                }

                return;
            }

            const int groups = hidden / kGroup;
            const __nv_bfloat16* x = input + token * hidden;
            const Int4ExpertRows rows = gate_up[ expert ];

            // A unit past the end reads the last one's rows and is not written.
            const int4* gate_codes[ kUnitsPerWarp ];
            const int4* up_codes[ kUnitsPerWarp ];
            const __half* gate_scales[ kUnitsPerWarp ];
            const __half* up_scales[ kUnitsPerWarp ];

#pragma unroll
            for ( int u = 0; u < kUnitsPerWarp; ++u )
            {
                const int64_t gate_row = min( first_unit + u, intermediate - 1 );
                const int64_t up_row = gate_row + intermediate;

                gate_codes[ u ] = reinterpret_cast<const int4*>( rows.codes + gate_row * ( hidden / 2 ) );
                up_codes[ u ] = reinterpret_cast<const int4*>( rows.codes + up_row * ( hidden / 2 ) );
                gate_scales[ u ] = rows.scales + gate_row * groups;
                up_scales[ u ] = rows.scales + up_row * groups;
            }

            float gate[ kUnitsPerWarp ] = {};
            float up[ kUnitsPerWarp ] = {};

            for ( int group = threadIdx.x; group < groups; group += 32 )
            {
                int4 gate_group[ kUnitsPerWarp ];
                int4 up_group[ kUnitsPerWarp ];

#pragma unroll
                for ( int u = 0; u < kUnitsPerWarp; ++u )
                {
                    gate_group[ u ] = gate_codes[ u ][ group ];
                    up_group[ u ] = up_codes[ u ][ group ];
                }

#pragma unroll
                for ( int u = 0; u < kUnitsPerWarp; ++u )
                {
                    float gate_sum;
                    float up_sum;

                    group_dot_pair_bf16( gate_group[ u ], up_group[ u ], x + group * kGroup, gate_sum, up_sum );

                    gate[ u ] = fmaf( __half2float( gate_scales[ u ][ group ] ), gate_sum, gate[ u ] );
                    up[ u ] = fmaf( __half2float( up_scales[ u ][ group ] ), up_sum, up[ u ] );
                }
            }

#pragma unroll
            for ( int u = 0; u < kUnitsPerWarp; ++u )
            {
                const float gate_total = warp_sum( gate[ u ] );
                const float up_total = warp_sum( up[ u ] );

                if ( threadIdx.x == 0 && first_unit + u < intermediate )
                {
                    gated[ first_cell + u ] = functor.fwd( gate_total ) * up_total;
                }
            }
        }

        template<bool kTokenFirst>
        __global__ void __launch_bounds__( 32 * kWarpsPerBlock, 2 ) moe_combine_gather_int4_kernel(
            const float* __restrict__ gated, const Int4ExpertRows* __restrict__ down,
            const __nv_bfloat16* __restrict__ weights, const int32_t* __restrict__ indices,
            __nv_bfloat16* __restrict__ output, int tokens, int hidden, int intermediate, int experts, int top_k )
        {
            extern __shared__ float4 shared_groups[];
            float* staged = reinterpret_cast<float*>( shared_groups );

            const int chunk = kTokenFirst ? static_cast<int>( blockIdx.x ) / tokens : static_cast<int>( blockIdx.x );
            const int64_t token = kTokenFirst ? blockIdx.x % tokens : blockIdx.y;
            const int groups_per_row = intermediate / kGroup;
            const int token_groups = top_k * groups_per_row;

            // The token's gated values, slot-major as the gated pass wrote them, one padded group at a time.
            const float4* source = reinterpret_cast<const float4*>( gated + token * top_k * intermediate );
            const int thread = threadIdx.y * 32 + threadIdx.x;

            for ( int quad = thread; quad < token_groups * ( kGroup / 4 ); quad += 32 * kWarpsPerBlock )
            {
                const int group = quad / ( kGroup / 4 );

                reinterpret_cast<float4*>( staged + group * kPaddedGroup )[ quad % ( kGroup / 4 ) ] = source[ quad ];
            }

            __syncthreads();

            const int first_column = ( chunk * kWarpsPerBlock + threadIdx.y ) * kColumnsPerWarp;

            if ( first_column >= hidden )
            {
                return;
            }

            float sum[ kColumnsPerWarp ] = {};

            for ( int group = threadIdx.x; group < token_groups; group += 32 )
            {
                const int slot = group / groups_per_row;
                const int within = group - slot * groups_per_row;
                const int32_t expert = indices[ token * top_k + slot ];

                if ( expert < 0 || expert >= experts )
                {
#pragma unroll
                    for ( int c = 0; c < kColumnsPerWarp; ++c )
                    {
                        sum[ c ] += NAN;
                    }

                    continue;
                }

                // A column past the end reads the last one's row and is not written.
                const Int4ExpertRows rows = down[ expert ];
                int4 codes[ kColumnsPerWarp ];
                float scale[ kColumnsPerWarp ];

#pragma unroll
                for ( int c = 0; c < kColumnsPerWarp; ++c )
                {
                    const int64_t row = min( first_column + c, hidden - 1 );

                    codes[ c ] = reinterpret_cast<const int4*>( rows.codes + row * ( intermediate / 2 ) )[ within ];
                    scale[ c ] = __half2float( rows.scales[ row * groups_per_row + within ] );
                }

                const float combine = __bfloat162float( weights[ token * top_k + slot ] );

#pragma unroll
                for ( int c = 0; c < kColumnsPerWarp; ++c )
                {
                    sum[ c ] = fmaf( combine * scale[ c ], group_dot_fp32( codes[ c ], staged + group * kPaddedGroup ), sum[ c ] );
                }
            }

#pragma unroll
            for ( int c = 0; c < kColumnsPerWarp; ++c )
            {
                const float total = warp_sum( sum[ c ] );

                if ( threadIdx.x == 0 && first_column + c < hidden )
                {
                    output[ token * hidden + first_column + c ] = __float2bfloat16( total );
                }
            }
        }
    }

    template<typename TFunctor>
    void launch_moe_gated_gather_int4(
        const __nv_bfloat16* input, const Int4ExpertRows* gate_up, const int32_t* indices,
        float* gated, int tokens, int hidden, int intermediate, int experts, int top_k,
        TFunctor functor, cudaStream_t stream, int32_t* uses )
    {
        if ( tokens == 0 )
        {
            return;
        }

        const dim3 block( 32, kWarpsPerBlock );
        const int units_per_block = kWarpsPerBlock * kUnitsPerWarp;
        const int chunks = ( intermediate + units_per_block - 1 ) / units_per_block;

        if ( tokens == 1 )
        {
            moe_gated_gather_int4_kernel<TFunctor, false><<<dim3( chunks, top_k, 1 ), block, 0, stream>>>(
                input, gate_up, indices, gated, tokens, hidden, intermediate, experts, top_k, functor, uses );
        }
        else
        {
            moe_gated_gather_int4_kernel<TFunctor, true><<<dim3( chunks * top_k * tokens ), block, 0, stream>>>(
                input, gate_up, indices, gated, tokens, hidden, intermediate, experts, top_k, functor, uses );
        }

        cudaCheck( cudaGetLastError() );
    }

    void launch_moe_combine_gather_int4(
        const float* gated, const Int4ExpertRows* down, const __nv_bfloat16* weights,
        const int32_t* indices, __nv_bfloat16* output,
        int tokens, int hidden, int intermediate, int experts, int top_k,
        cudaStream_t stream )
    {
        if ( tokens == 0 )
        {
            return;
        }

        const int shared_bytes = top_k * ( intermediate / kGroup ) * kPaddedGroup * static_cast<int>( sizeof( float ) );

        const auto kernel = tokens == 1 ? moe_combine_gather_int4_kernel<false> : moe_combine_gather_int4_kernel<true>;

        // Past the default 48 KB the kernel must ask; idempotent, as GatedDeltaRule.cu does per launch.
        if ( shared_bytes > 48 * 1024 )
        {
            cudaCheck( cudaFuncSetAttribute( kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes ) );
        }

        const dim3 block( 32, kWarpsPerBlock );
        const int columns_per_block = kWarpsPerBlock * kColumnsPerWarp;
        const int chunks = ( hidden + columns_per_block - 1 ) / columns_per_block;
        const dim3 grid = tokens == 1 ? dim3( chunks, 1 ) : dim3( chunks * tokens );

        kernel<<<grid, block, shared_bytes, stream>>>(
            gated, down, weights, indices, output, tokens, hidden, intermediate, experts, top_k );

        cudaCheck( cudaGetLastError() );
    }

    template void launch_moe_gated_gather_int4<Mila::Dnn::Activations::GeluTanh>(
        const __nv_bfloat16*, const Int4ExpertRows*, const int32_t*, float*, int, int, int, int, int,
        Mila::Dnn::Activations::GeluTanh, cudaStream_t, int32_t* );
    template void launch_moe_gated_gather_int4<Mila::Dnn::Activations::Silu>(
        const __nv_bfloat16*, const Int4ExpertRows*, const int32_t*, float*, int, int, int, int, int,
        Mila::Dnn::Activations::Silu, cudaStream_t, int32_t* );
}
