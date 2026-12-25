/**
 * @file CudaMatVecBias.Bf16.cu
 * @brief BF16 matrix-vector multiply for the M=1 decode path. Includes BF16-weight,
 *        FP8-E4M3-weight (per-channel), FP4-E2M1-weight, INT4-weight, INT6-weight and INT8-weight
 *        (per-group) variants.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <format>
#include <stdexcept>
#include "device_launch_parameters.h"
#include <cassert>
#include <cstdint>
#include "Fp4E2M1.h"
#include "../DecodeTogether/CudaDecodeTogether.cuh"

namespace Mila::Dnn::Compute::Cuda::Linear
{
    namespace
    {
        // The signed step of INT4 code `index` (0..7) of an 8-code word, exactly: 0x4B000000 | code is the
        // float 2^23 + code, so subtracting 2^23 + 8 leaves code - 8.
        __device__ __forceinline__ float int4_step( uint32_t word, int index )
        {
            return __uint_as_float( 0x4B000000u | ( ( word >> ( 4 * index ) ) & 0xFu ) ) - 8388616.0f;
        }

        // The signed step of an INT6 code, exactly, from its low nibble (code `low_index` of an 8-code word) and its
        // high two bits (code `high_index` of a 16-code word): 2^23 + code less 2^23 + 32.
        __device__ __forceinline__ float int6_step( uint32_t low_word, int low_index, uint32_t high_word, int high_index )
        {
            const uint32_t code = ( ( low_word >> ( 4 * low_index ) ) & 0xFu )
                | ( ( ( high_word >> ( 2 * high_index ) ) & 0x3u ) << 4 );

            return __uint_as_float( 0x4B000000u | code ) - 8388640.0f;
        }
    } // anonymous namespace
    // Loads 4 BF16 elements as two __nv_bfloat162 pairs via an int2 (8-byte) load.
    // Requires ptr to be 8-byte aligned, guaranteed when C % 4 == 0.
    __device__ inline void ld_bf16x4(
        __nv_bfloat162& lo,
        __nv_bfloat162& hi,
        const __nv_bfloat16* ptr )
    {
        int2 raw = *reinterpret_cast<const int2*>(ptr);
        lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    }

    // Loads 8 BF16 elements as four __nv_bfloat162 pairs via an int4 (16-byte) load.
    // Requires ptr to be 16-byte aligned, guaranteed when the element offset is a multiple of 8.
    __device__ inline void ld_bf16x8(
        __nv_bfloat162& p0,
        __nv_bfloat162& p1,
        __nv_bfloat162& p2,
        __nv_bfloat162& p3,
        const __nv_bfloat16* ptr )
    {
        int4 raw = *reinterpret_cast<const int4*>(ptr);
        p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    }

    // Loads 8 FP8-E4M3 elements via a single int2 (8-byte) load and converts to float4x2.
    // Requires ptr to be 8-byte aligned, guaranteed when C % 8 == 0.
    __device__ inline void ld_fp8x8_to_float(
        float (&out)[8],
        const __nv_fp8_e4m3* ptr )
    {
        int2 raw = *reinterpret_cast<const int2*>(ptr);
        const __nv_fp8_e4m3* elems = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);

#pragma unroll
        for ( int i = 0; i < 8; ++i )
            out[i] = (float)elems[i];
    }

    /**
     * @brief Optimized CUDA kernel for BF16 matrix-vector multiply (M=1 decode path).
     *
     * Computes y[oc] = sum(x[c] * weight[oc, c]) + bias[oc] for each oc independently.
     * Dot-product accumulation is performed in float32 to preserve precision.
     *
     * Grid:  (ceil(OC / kMatvecBlockOC), 1)
     * Block: (kMatvecThreadsPerOC, kMatvecBlockOC) — 32 threads collaborate per output element
     *
     * OC need not be a multiple of kMatvecBlockOC; threads with oc >= OC exit early.
     *
     * Requirements:
     *   - C must be divisible by 4 (int2 loads require 8-byte alignment on the weight row)
     *   - kMatvecThreadsPerOC must be a power of 2 <= 32 (warp shuffle)
     */
    static constexpr int kMatvecThreadsPerOC = 32;
    static constexpr int kMatvecBlockOC = 8;

    __device__ __forceinline__ void matvec_decode_bf16_block(
        __nv_bfloat16* __restrict__       y,
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ weight,
        const __nv_bfloat16* __restrict__ bias,
        int C,
        int OC,
        int block )
    {
        const int oc_base = block * kMatvecBlockOC;
        const int oc = oc_base + threadIdx.y;

        if ( oc >= OC )
            return;

        const __nv_bfloat16* w_row = weight + oc * C;

        float acc = 0.0f;
        const int c_start = threadIdx.x * 4;
        const int c_step = kMatvecThreadsPerOC * 4;

        // Unrolled so that a thread has several loads in flight: a matrix of few rows waits on each load in turn, not on
        // the memory's bandwidth.
#pragma unroll 8
        for ( int c = c_start; c < C; c += c_step )
        {
            __nv_bfloat162 x_lo, x_hi, w_lo, w_hi;
            ld_bf16x4( x_lo, x_hi, x + c );
            ld_bf16x4( w_lo, w_hi, w_row + c );

            float2 x_lo_f = __bfloat1622float2( x_lo );
            float2 w_lo_f = __bfloat1622float2( w_lo );
            float2 x_hi_f = __bfloat1622float2( x_hi );
            float2 w_hi_f = __bfloat1622float2( w_hi );

            acc += x_lo_f.x * w_lo_f.x + x_lo_f.y * w_lo_f.y
                + x_hi_f.x * w_hi_f.x + x_hi_f.y * w_hi_f.y;
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            float bias_val = (bias != nullptr) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const __nv_bfloat16* __restrict__ weight,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        matvec_decode_bf16_block( y, x, weight, bias, C, OC, blockIdx.x );
    }

    /**
     * @brief Decode-path matvec with BF16 activations and FP8-E4M3 weights.
     *
     * Computes y[oc] = scale[oc] * sum(x[c] * (float)weight[oc,c]) + bias[oc].
     * Weights are stored as FP8-E4M3 with one float32 scale per output channel.
     * Accumulation is performed in float32; the per-channel scale is applied after
     * the warp reduction to minimize the number of multiply instructions per thread.
     *
     * Grid:  (ceil(OC / kMatvecBlockOC), 1)
     * Block: (kMatvecThreadsPerOC, kMatvecBlockOC)
     *
     * Requirements:
     *   - C must be divisible by 8 (int2 loads pack 8 FP8 bytes)
     *   - kMatvecThreadsPerOC must be a power of 2 <= 32
     */
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qfp8_kernel(
            __nv_bfloat16* __restrict__        y,
            const __nv_bfloat16* __restrict__  x,
            const __nv_fp8_e4m3* __restrict__  weight,
            const float* __restrict__          scales,
            const __nv_bfloat16* __restrict__  bias,
            int C,
            int OC )
    {
        const int oc_base = blockIdx.x * kMatvecBlockOC;
        const int oc = oc_base + threadIdx.y;

        if ( oc >= OC )
            return;

        const __nv_fp8_e4m3* w_row = weight + oc * C;

        float acc = 0.0f;
        const int c_start = threadIdx.x * 8;
        const int c_step = kMatvecThreadsPerOC * 8;

        for ( int c = c_start; c < C; c += c_step )
        {
            __nv_bfloat162 x_lo, x_hi_0, x_hi_1, x_hi_2;
            ld_bf16x4( x_lo, x_hi_0, x + c );
            ld_bf16x4( x_hi_1, x_hi_2, x + c + 4 );

            float w_f[8];
            ld_fp8x8_to_float( w_f, w_row + c );

            float2 x0 = __bfloat1622float2( x_lo );
            float2 x1 = __bfloat1622float2( x_hi_0 );
            float2 x2 = __bfloat1622float2( x_hi_1 );
            float2 x3 = __bfloat1622float2( x_hi_2 );

            acc += x0.x * w_f[0] + x0.y * w_f[1]
                + x1.x * w_f[2] + x1.y * w_f[3]
                + x2.x * w_f[4] + x2.y * w_f[5]
                + x3.x * w_f[6] + x3.y * w_f[7];
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            float bias_val = (bias != nullptr) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( scales[ oc ] * acc + bias_val );
        }
    }

    /**
     * @brief Decode-path matvec with BF16 activations and FP4-E2M1 weights (per-group scale).
     *
     * Computes y[oc] = sum_c( x[c] * fp4_decode(W[oc,c]) * scale[oc, c/kGroupSize] ) + bias[oc].
     *
     * Weights are stored as packed FP4-E2M1 nibbles (2 per byte, low=even col, high=odd col).
     * Each thread processes 8 nibbles (4 packed bytes) per inner loop iteration.
     * Because kGroupSize ∈ {64, 128} is a multiple of 8 and c_start = tid*8, all 8 nibbles in
     * a chunk are guaranteed to belong to the same quantization group — only one scale load
     * is needed per 8-element chunk.
     *
     * Grid:  (ceil(OC / kMatvecBlockOC), 1)
     * Block: (kMatvecThreadsPerOC, kMatvecBlockOC)
     *
     * Requirements:
     *   - C must be divisible by 8 (int2/uint32 alignment and nibble packing)
     *   - kGroupSize must be a multiple of 8 (64 or 128 satisfy this)
     */
    template<int kGroupSize>
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qfp4_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const uint8_t* __restrict__       weights_packed,
            const float* __restrict__         scales,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        const int oc_base = blockIdx.x * kMatvecBlockOC;
        const int oc      = oc_base + threadIdx.y;

        if ( oc >= OC ) return;

        const uint8_t* w_row     = weights_packed + oc * ( C / 2 );
        const int      num_groups = C / kGroupSize;

        float acc = 0.0f;

        // Each thread processes 8 nibbles (4 packed bytes) per iteration.
        // c indexes the BF16 activation / FP4 nibble dimension.
        const int c_start = threadIdx.x * 8;
        const int c_step  = kMatvecThreadsPerOC * 8;  // 32 * 8 = 256

        for ( int c = c_start; c < C; c += c_step )
        {
            // Load 4 packed weight bytes (8 nibbles) — coalesced: thread k accesses byte offset k*4.
            const uint32_t w_packed = *reinterpret_cast<const uint32_t*>( w_row + c / 2 );

            // Load 8 BF16 activations via two int2 loads (same pattern as qfp8 kernel).
            __nv_bfloat162 x_lo, x_hi, x_lo2, x_hi2;
            ld_bf16x4( x_lo,  x_hi,  x + c );
            ld_bf16x4( x_lo2, x_hi2, x + c + 4 );

            // All 8 nibbles in [c, c+7] share the same group (guaranteed by kGroupSize % 8 == 0).
            const float scale = scales[ oc * num_groups + c / kGroupSize ];

            // Unpack 4 bytes into 8 decoded weight floats.
            // byte[i] layout: low nibble = W[c + 2i], high nibble = W[c + 2i + 1]
            float w_f[8];
#pragma unroll
            for ( int b = 0; b < 4; ++b )
            {
                const uint8_t byte  = ( w_packed >> ( b * 8 ) ) & 0xFFu;
                w_f[ 2 * b     ] = fp4_e2m1_decode( byte & 0xFu ) * scale;
                w_f[ 2 * b + 1 ] = fp4_e2m1_decode( byte >> 4   ) * scale;
            }

            const float2 x0 = __bfloat1622float2( x_lo  );
            const float2 x1 = __bfloat1622float2( x_hi  );
            const float2 x2 = __bfloat1622float2( x_lo2 );
            const float2 x3 = __bfloat1622float2( x_hi2 );

            acc += x0.x * w_f[0] + x0.y * w_f[1]
                 + x1.x * w_f[2] + x1.y * w_f[3]
                 + x2.x * w_f[4] + x2.y * w_f[5]
                 + x3.x * w_f[6] + x3.y * w_f[7];
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            const float bias_val = ( bias != nullptr ) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    /**
     * @brief Wide-load variant of matvec_decode_bf16_qfp4_kernel (D6 bandwidth).
     *
     * Same contract and per-group scale semantics as the 8-nibble kernel; each
     * thread loads kNibblesPerThread nibbles per iteration via a single 64-bit
     * int2 (16 nibbles) or 128-bit int4 (32 nibbles) load. The 16/32 dispatch
     * split by reduction length is documented at cuda_matvec_decode_bf16_qfp4.
     *
     * Inner-loop organization (decode-matvec diet, 2026-07-16 -- the ncu-measured
     * baseline ran SM busier than DRAM on every decode shape, i.e. the dequant
     * arithmetic co-limited a kernel that should be a pure weight stream):
     *  - Nibbles decode to raw BF16 pairs via byte-permute table selects
     *    (fp4x8_decode_bf16x2) instead of a dynamically indexed LUT with
     *    per-lane replay.
     *  - The group scale is folded out of the per-weight math: each iteration
     *    accumulates raw dot-product partials into two independent FP32
     *    sub-accumulators (halving the FMA dependency chain), then applies the
     *    scale once via a single FMA. Valid because an iteration's nibbles share
     *    one quantization group (static_assert below); reassociates the FP32
     *    sum, which the decode oracles' tolerances absorb.
     *  - Weight, activation, and scale loads are software-pipelined one
     *    iteration ahead, so the short shapes (C = 3840/4096, 7-8 iterations)
     *    overlap load latency with compute instead of stalling every iteration.
     *
     * Requirements:
     *   - C must be divisible by kNibblesPerThread (weight/activation load
     *     alignment, one scale per chunk)
     *   - kGroupSize must be a multiple of kNibblesPerThread (group sizes 64
     *     and 128 satisfy both widths), so every chunk lies entirely within
     *     one quantization group.
     */
    template<int kGroupSize, int kNibblesPerThread>
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qfp4_wide_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const uint8_t* __restrict__       weights_packed,
            const float* __restrict__         scales,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        static_assert( kNibblesPerThread == 16 || kNibblesPerThread == 32,
            "matvec_decode_bf16_qfp4_wide_kernel supports 16-nibble (int2) or 32-nibble (int4) loads" );
        static_assert( kGroupSize % kNibblesPerThread == 0,
            "a per-thread chunk must lie entirely within one quantization group" );

        constexpr int kSubWords = kNibblesPerThread / 8;

        const int oc_base = blockIdx.x * kMatvecBlockOC;
        const int oc      = oc_base + threadIdx.y;

        if ( oc >= OC ) return;

        const uint8_t* w_row      = weights_packed + oc * ( C / 2 );
        const int      num_groups = C / kGroupSize;

        const int c_start = threadIdx.x * kNibblesPerThread;
        const int c_step  = kMatvecThreadsPerOC * kNibblesPerThread;

        // One-iteration-ahead staging registers for the software pipeline. One
        // vector load covers kNibblesPerThread/2 packed weight bytes; thread k
        // reads a contiguous byte offset, so the warp covers a contiguous
        // 256-byte (int2) or 512-byte (int4) segment per iteration. All nibbles
        // of one iteration share one group (static_assert above), so one scale
        // load rides along.
        uint32_t w_stage[ kSubWords ];
        int4     x_stage[ kSubWords ];
        float    scale_stage = 0.0f;

        const auto stage = [&]( int chunk_c )
        {
            if constexpr ( kNibblesPerThread == 32 )
            {
                const int4 w_packed4 = *reinterpret_cast<const int4*>( w_row + chunk_c / 2 );
                w_stage[ 0 ] = static_cast<uint32_t>( w_packed4.x );
                w_stage[ 1 ] = static_cast<uint32_t>( w_packed4.y );
                w_stage[ 2 ] = static_cast<uint32_t>( w_packed4.z );
                w_stage[ 3 ] = static_cast<uint32_t>( w_packed4.w );
            }
            else
            {
                const int2 w_packed2 = *reinterpret_cast<const int2*>( w_row + chunk_c / 2 );
                w_stage[ 0 ] = static_cast<uint32_t>( w_packed2.x );
                w_stage[ 1 ] = static_cast<uint32_t>( w_packed2.y );
            }

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
                x_stage[ j ] = *reinterpret_cast<const int4*>( x + chunk_c + j * 8 );

            scale_stage = scales[ oc * num_groups + chunk_c / kGroupSize ];
        };

        float acc = 0.0f;

        if ( c_start < C )
            stage( c_start );

        for ( int c = c_start; c < C; c += c_step )
        {
            uint32_t w_words[ kSubWords ];
            int4     x_words[ kSubWords ];

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                w_words[ j ] = w_stage[ j ];
                x_words[ j ] = x_stage[ j ];
            }

            const float scale = scale_stage;

            if ( c + c_step < C )
                stage( c + c_step );

            // Raw (unscaled) partials in two independent FMA chains; the group
            // scale is applied once per iteration below.
            float sub_even = 0.0f;
            float sub_odd = 0.0f;

            // 8-nibble sub-words, each paired with 8 BF16 activations.
#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                __nv_bfloat162 w_pairs[ 4 ];
                fp4x8_decode_bf16x2( w_words[ j ], w_pairs );

                const __nv_bfloat162* x_pairs =
                    reinterpret_cast<const __nv_bfloat162*>( &x_words[ j ] );

                const float2 x0 = __bfloat1622float2( x_pairs[ 0 ] );
                const float2 x1 = __bfloat1622float2( x_pairs[ 1 ] );
                const float2 x2 = __bfloat1622float2( x_pairs[ 2 ] );
                const float2 x3 = __bfloat1622float2( x_pairs[ 3 ] );

                const float2 w0 = __bfloat1622float2( w_pairs[ 0 ] );
                const float2 w1 = __bfloat1622float2( w_pairs[ 1 ] );
                const float2 w2 = __bfloat1622float2( w_pairs[ 2 ] );
                const float2 w3 = __bfloat1622float2( w_pairs[ 3 ] );

                float& sub = ( j % 2 == 0 ) ? sub_even : sub_odd;

                sub += x0.x * w0.x + x0.y * w0.y
                     + x1.x * w1.x + x1.y * w1.y
                     + x2.x * w2.x + x2.y * w2.y
                     + x3.x * w3.x + x3.y * w3.y;
            }

            acc = fmaf( scale, sub_even + sub_odd, acc );
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            const float bias_val = ( bias != nullptr ) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    /**
     * @brief Decode-path matvec with BF16 activations and INT4 weights (per-group IEEE half scale).
     *
     * y[oc] = sum over groups g of scale[oc, g] * sum_{c in g}( x[c] * ( code[oc, c] - 8 ) ) + bias[oc].
     * Each product x * ( code - 8 ) is exact in FP32, so only the sums round. Geometry and software
     * pipeline are those of matvec_decode_bf16_qfp4_wide_kernel.
     */
    template<int kGroupSize, int kNibblesPerThread>
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qint4_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const uint8_t* __restrict__       weights_packed,
            const __half* __restrict__        scales,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        static_assert( kNibblesPerThread == 16 || kNibblesPerThread == 32,
            "matvec_decode_bf16_qint4_kernel supports 16-code (int2) or 32-code (int4) loads" );
        static_assert( kGroupSize % kNibblesPerThread == 0,
            "a per-thread chunk must lie entirely within one quantization group" );

        constexpr int kSubWords = kNibblesPerThread / 8;

        const int oc = blockIdx.x * kMatvecBlockOC + threadIdx.y;

        if ( oc >= OC ) return;

        const uint8_t* w_row = weights_packed + static_cast<int64_t>( oc ) * ( C / 2 );
        const int num_groups = C / kGroupSize;

        const int c_start = threadIdx.x * kNibblesPerThread;
        const int c_step = kMatvecThreadsPerOC * kNibblesPerThread;

        uint32_t w_stage[ kSubWords ];
        int4 x_stage[ kSubWords ];
        __half scale_stage{};

        const auto stage = [&]( int chunk_c )
        {
            if constexpr ( kNibblesPerThread == 32 )
            {
                const int4 w_packed4 = *reinterpret_cast<const int4*>( w_row + chunk_c / 2 );
                w_stage[ 0 ] = static_cast<uint32_t>( w_packed4.x );
                w_stage[ 1 ] = static_cast<uint32_t>( w_packed4.y );
                w_stage[ 2 ] = static_cast<uint32_t>( w_packed4.z );
                w_stage[ 3 ] = static_cast<uint32_t>( w_packed4.w );
            }
            else
            {
                const int2 w_packed2 = *reinterpret_cast<const int2*>( w_row + chunk_c / 2 );
                w_stage[ 0 ] = static_cast<uint32_t>( w_packed2.x );
                w_stage[ 1 ] = static_cast<uint32_t>( w_packed2.y );
            }

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
                x_stage[ j ] = *reinterpret_cast<const int4*>( x + chunk_c + j * 8 );

            scale_stage = scales[ static_cast<int64_t>( oc ) * num_groups + chunk_c / kGroupSize ];
        };

        float acc = 0.0f;

        if ( c_start < C )
            stage( c_start );

        for ( int c = c_start; c < C; c += c_step )
        {
            uint32_t w_words[ kSubWords ];
            int4 x_words[ kSubWords ];

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                w_words[ j ] = w_stage[ j ];
                x_words[ j ] = x_stage[ j ];
            }

            const float scale = __half2float( scale_stage );

            if ( c + c_step < C )
                stage( c + c_step );

            float sub_even = 0.0f;
            float sub_odd = 0.0f;

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                const __nv_bfloat162* x_pairs = reinterpret_cast<const __nv_bfloat162*>( &x_words[ j ] );

                const float2 x0 = __bfloat1622float2( x_pairs[ 0 ] );
                const float2 x1 = __bfloat1622float2( x_pairs[ 1 ] );
                const float2 x2 = __bfloat1622float2( x_pairs[ 2 ] );
                const float2 x3 = __bfloat1622float2( x_pairs[ 3 ] );

                const uint32_t w = w_words[ j ];
                float& sub = ( j % 2 == 0 ) ? sub_even : sub_odd;

                sub += x0.x * int4_step( w, 0 ) + x0.y * int4_step( w, 1 )
                     + x1.x * int4_step( w, 2 ) + x1.y * int4_step( w, 3 )
                     + x2.x * int4_step( w, 4 ) + x2.y * int4_step( w, 5 )
                     + x3.x * int4_step( w, 6 ) + x3.y * int4_step( w, 7 );
            }

            acc = fmaf( scale, sub_even + sub_odd, acc );
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            const float bias_val = ( bias != nullptr ) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    /**
     * @brief Decode-path matvec with BF16 activations and INT6 weights (per-group IEEE half scale).
     *
     * y[oc] = sum over groups g of scale[oc, g] * sum_{c in g}( x[c] * ( code[oc, c] - 32 ) ) + bias[oc], the layout
     * of Int6Packing.ixx: a row is its codes' low nibbles, then their high two bits. Each product is exact in FP32,
     * so only the sums round. Geometry and software pipeline are those of matvec_decode_bf16_qint4_kernel; a thread's
     * chunk reads kCodesPerThread / 2 low-plane bytes and kCodesPerThread / 4 high-plane bytes.
     */
    template<int kGroupSize, int kCodesPerThread>
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qint6_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const uint8_t* __restrict__       weights_packed,
            const __half* __restrict__        scales,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        static_assert( kCodesPerThread == 16 || kCodesPerThread == 32,
            "matvec_decode_bf16_qint6_kernel supports 16-code or 32-code chunks" );
        static_assert( kGroupSize % kCodesPerThread == 0,
            "a per-thread chunk must lie entirely within one quantization group" );

        constexpr int kSubWords = kCodesPerThread / 8;
        constexpr int kHighWords = kCodesPerThread / 16;

        const int oc = blockIdx.x * kMatvecBlockOC + threadIdx.y;

        if ( oc >= OC ) return;

        const uint8_t* w_row = weights_packed + static_cast<int64_t>( oc ) * ( C / 2 + C / 4 );
        const uint8_t* w_high = w_row + C / 2;
        const int num_groups = C / kGroupSize;

        const int c_start = threadIdx.x * kCodesPerThread;
        const int c_step = kMatvecThreadsPerOC * kCodesPerThread;

        uint32_t low_stage[ kSubWords ];
        uint32_t high_stage[ kHighWords ];
        int4 x_stage[ kSubWords ];
        __half scale_stage{};

        const auto stage = [&]( int chunk_c )
        {
            if constexpr ( kCodesPerThread == 32 )
            {
                const int4 low = *reinterpret_cast<const int4*>( w_row + chunk_c / 2 );
                low_stage[ 0 ] = static_cast<uint32_t>( low.x );
                low_stage[ 1 ] = static_cast<uint32_t>( low.y );
                low_stage[ 2 ] = static_cast<uint32_t>( low.z );
                low_stage[ 3 ] = static_cast<uint32_t>( low.w );

                const int2 high = *reinterpret_cast<const int2*>( w_high + chunk_c / 4 );
                high_stage[ 0 ] = static_cast<uint32_t>( high.x );
                high_stage[ 1 ] = static_cast<uint32_t>( high.y );
            }
            else
            {
                const int2 low = *reinterpret_cast<const int2*>( w_row + chunk_c / 2 );
                low_stage[ 0 ] = static_cast<uint32_t>( low.x );
                low_stage[ 1 ] = static_cast<uint32_t>( low.y );

                high_stage[ 0 ] = *reinterpret_cast<const uint32_t*>( w_high + chunk_c / 4 );
            }

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
                x_stage[ j ] = *reinterpret_cast<const int4*>( x + chunk_c + j * 8 );

            scale_stage = scales[ static_cast<int64_t>( oc ) * num_groups + chunk_c / kGroupSize ];
        };

        float acc = 0.0f;

        if ( c_start < C )
            stage( c_start );

        for ( int c = c_start; c < C; c += c_step )
        {
            uint32_t low_words[ kSubWords ];
            uint32_t high_words[ kHighWords ];
            int4 x_words[ kSubWords ];

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                low_words[ j ] = low_stage[ j ];
                x_words[ j ] = x_stage[ j ];
            }

#pragma unroll
            for ( int j = 0; j < kHighWords; ++j )
                high_words[ j ] = high_stage[ j ];

            const float scale = __half2float( scale_stage );

            if ( c + c_step < C )
                stage( c + c_step );

            float sub_even = 0.0f;
            float sub_odd = 0.0f;

#pragma unroll
            for ( int j = 0; j < kSubWords; ++j )
            {
                const __nv_bfloat162* x_pairs = reinterpret_cast<const __nv_bfloat162*>( &x_words[ j ] );

                const float2 x0 = __bfloat1622float2( x_pairs[ 0 ] );
                const float2 x1 = __bfloat1622float2( x_pairs[ 1 ] );
                const float2 x2 = __bfloat1622float2( x_pairs[ 2 ] );
                const float2 x3 = __bfloat1622float2( x_pairs[ 3 ] );

                // Codes 8j..8j+7 of the chunk: their high bits are fields 8 * ( j % 2 ) .. +7 of high word j / 2.
                const uint32_t low = low_words[ j ];
                const uint32_t high = high_words[ j / 2 ];
                const int h = 8 * ( j % 2 );
                float& sub = ( j % 2 == 0 ) ? sub_even : sub_odd;

                sub += x0.x * int6_step( low, 0, high, h + 0 ) + x0.y * int6_step( low, 1, high, h + 1 )
                     + x1.x * int6_step( low, 2, high, h + 2 ) + x1.y * int6_step( low, 3, high, h + 3 )
                     + x2.x * int6_step( low, 4, high, h + 4 ) + x2.y * int6_step( low, 5, high, h + 5 )
                     + x3.x * int6_step( low, 6, high, h + 6 ) + x3.y * int6_step( low, 7, high, h + 7 );
            }

            acc = fmaf( scale, sub_even + sub_odd, acc );
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            const float bias_val = ( bias != nullptr ) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    /**
     * @brief Decode-path matvec with BF16 activations and INT8 weights (per-group IEEE half scale).
     *
     * y[oc] = sum over groups g of scale[oc, g] * sum_{c in g}( x[c] * code[oc, c] ) + bias[oc], the layout of
     * Int8Packing.ixx. Each product is exact in FP32, so only the sums round. A thread takes 8 columns, inside one group.
     */
    __device__ __forceinline__ void matvec_decode_bf16_qint8_block(
        __nv_bfloat16* __restrict__       y,
        const __nv_bfloat16* __restrict__ x,
        const uint8_t* __restrict__       codes,
        const __half* __restrict__        scales,
        const __nv_bfloat16* __restrict__ bias,
        int C,
        int OC,
        int block )
    {
        constexpr int kColumnsPerThread = 8;
        constexpr int kGroupSize = 32;

        const int oc = block * kMatvecBlockOC + threadIdx.y;

        if ( oc >= OC ) return;

        const uint8_t* row_codes = codes + static_cast<int64_t>( oc ) * C;
        const __half* row_scales = scales + static_cast<int64_t>( oc ) * ( C / kGroupSize );

        float acc = 0.0f;

#pragma unroll 4
        for ( int c = threadIdx.x * kColumnsPerThread; c < C; c += kMatvecThreadsPerOC * kColumnsPerThread )
        {
            const int4 x_words = *reinterpret_cast<const int4*>( x + c );
            const int2 code_words = *reinterpret_cast<const int2*>( row_codes + c );
            const auto* x_pairs = reinterpret_cast<const __nv_bfloat162*>( &x_words );
            const auto* code = reinterpret_cast<const signed char*>( &code_words );

            float sub = 0.0f;

#pragma unroll
            for ( int p = 0; p < kColumnsPerThread / 2; ++p )
            {
                const float2 pair = __bfloat1622float2( x_pairs[ p ] );
                sub += pair.x * code[ 2 * p ] + pair.y * code[ 2 * p + 1 ];
            }

            acc = fmaf( sub, __half2float( row_scales[ c / kGroupSize ] ), acc );
        }

#pragma unroll
        for ( int offset = kMatvecThreadsPerOC / 2; offset > 0; offset >>= 1 )
        {
            acc += __shfl_down_sync( 0xffffffff, acc, offset );
        }

        if ( threadIdx.x == 0 )
        {
            const float bias_val = ( bias != nullptr ) ? __bfloat162float( bias[ oc ] ) : 0.0f;
            y[ oc ] = __float2bfloat16( acc + bias_val );
        }
    }

    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_bf16_qint8_kernel(
            __nv_bfloat16* __restrict__       y,
            const __nv_bfloat16* __restrict__ x,
            const uint8_t* __restrict__       codes,
            const __half* __restrict__        scales,
            const __nv_bfloat16* __restrict__ bias,
            int C,
            int OC )
    {
        matvec_decode_bf16_qint8_block( y, x, codes, scales, bias, C, OC, blockIdx.x );
    }

    /// Several products of one row (CudaDecodeTogether.cuh), each block at its format's matvec.
    template<DecodeRowsFormat kFormat>
    __global__ void __launch_bounds__( kMatvecThreadsPerOC* kMatvecBlockOC )
        matvec_decode_together_kernel( const __nv_bfloat16* __restrict__ x, const DecodeProducts products, int C )
    {
        int block = blockIdx.x;
        const DecodeProduct product = decodeProductOf( products, kMatvecBlockOC, block );

        if constexpr ( kFormat == DecodeRowsFormat::Int8 )
        {
            matvec_decode_bf16_qint8_block( product.y, x, static_cast<const uint8_t*>( product.weights.codes ),
                static_cast<const __half*>( product.weights.scales ), product.bias, C, product.OC, block );
        }
        else
        {
            matvec_decode_bf16_block( product.y, x, static_cast<const __nv_bfloat16*>( product.weights.codes ), product.bias,
                C, product.OC, block );
        }
    }

    void cuda_matvec_decode_together_bf16(
        const __nv_bfloat16* x, const DecodeProduct* products, int count, int C, cudaStream_t stream )
    {
        const DecodeProducts arranged = arrangeDecodeProducts( products, count, C, "cuda_matvec_decode_together_bf16" );
        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( decodeBlocks( arranged, kMatvecBlockOC ) );

        if ( arranged.product[ 0 ].weights.format == DecodeRowsFormat::Int8 )
            matvec_decode_together_kernel<DecodeRowsFormat::Int8><<<grid, block, 0, stream>>>( x, arranged, C );
        else
            matvec_decode_together_kernel<DecodeRowsFormat::Bf16><<<grid, block, 0, stream>>>( x, arranged, C );
    }

    void cuda_matvec_decode_bf16(
        __nv_bfloat16* y,
        const __nv_bfloat16* x,
        const __nv_bfloat16* weight,
        const __nv_bfloat16* bias,
        int C,
        int OC,
        cudaStream_t stream )
    {
        assert( C % 4 == 0 && "cuda_matvec_decode_bf16: C must be divisible by 4 for int2/bfloat162 loads" );

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( (OC + kMatvecBlockOC - 1) / kMatvecBlockOC );

        matvec_decode_bf16_kernel<<<grid, block, 0, stream>>>( y, x, weight, bias, C, OC );
    }

    void cuda_matvec_decode_bf16_qfp8(
        __nv_bfloat16* y,
        const __nv_bfloat16* x,
        const __nv_fp8_e4m3* weight,
        const float* scales,
        const __nv_bfloat16* bias,
        int C,
        int OC,
        cudaStream_t stream )
    {
        assert( C % 8 == 0 && "cuda_matvec_decode_bf16_qfp8: C must be divisible by 8 for int2 FP8 loads" );

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( (OC + kMatvecBlockOC - 1) / kMatvecBlockOC );

        matvec_decode_bf16_qfp8_kernel<<<grid, block, 0, stream>>>( y, x, weight, scales, bias, C, OC );
    }

    void cuda_matvec_decode_bf16_qfp4(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const float*         scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream )
    {
        assert( C % 8 == 0 && "cuda_matvec_decode_bf16_qfp4: C must be divisible by 8" );

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( ( OC + kMatvecBlockOC - 1 ) / kMatvecBlockOC );

        // D6 dispatch ladder by reduction length (measured 2026-07-04, RTX 4070):
        // 32-nibble (128-bit) loads win only when the per-thread loop is long
        // enough to hide load latency (C = 15360: 379 -> 396 GB/s) and regress
        // the short shapes (C <= 4096: 3-4 iterations, ~260-350 GB/s). Short
        // shapes take the 16-nibble (64-bit) variant -- the load width of the
        // ~484 GB/s lm_head proof point -- and the 8-nibble kernel remains the
        // general fallback for C % 16 != 0.
        constexpr int kWideMinimumC = 8192;
        const int nibbles_per_thread =
            ( C % 32 == 0 && C >= kWideMinimumC ) ? 32 :
            ( C % 16 == 0 ) ? 16 : 8;

        switch ( group_size )
        {
            case 64:
                if ( nibbles_per_thread == 32 )
                    matvec_decode_bf16_qfp4_wide_kernel<64, 32><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                else if ( nibbles_per_thread == 16 )
                    matvec_decode_bf16_qfp4_wide_kernel<64, 16><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                else
                    matvec_decode_bf16_qfp4_kernel<64><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                break;

            case 128:
                if ( nibbles_per_thread == 32 )
                    matvec_decode_bf16_qfp4_wide_kernel<128, 32><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                else if ( nibbles_per_thread == 16 )
                    matvec_decode_bf16_qfp4_wide_kernel<128, 16><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                else
                    matvec_decode_bf16_qfp4_kernel<128><<<grid, block, 0, stream>>>(
                        y, x, weights_packed, scales, bias, C, OC );
                break;

            default:
                assert( false && "cuda_matvec_decode_bf16_qfp4: unsupported group_size (must be 64 or 128)" );
                break;
        }
    }

    void cuda_matvec_decode_bf16_qint4(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream )
    {
        if ( group_size != 32 || C % 32 != 0 )
        {
            throw std::invalid_argument( std::format(
                "cuda_matvec_decode_bf16_qint4: group_size {} with C {} is unsupported; the group must be 32 "
                "and divide C", group_size, C ) );
        }

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( ( OC + kMatvecBlockOC - 1 ) / kMatvecBlockOC );

        // The FP4 kernel's load-width ladder: 128-bit loads only once the per-thread loop is long enough to
        // hide their latency.
        constexpr int kWideMinimumC = 8192;

        if ( C >= kWideMinimumC )
            matvec_decode_bf16_qint4_kernel<32, 32><<<grid, block, 0, stream>>>(
                y, x, weights_packed, scales, bias, C, OC );
        else
            matvec_decode_bf16_qint4_kernel<32, 16><<<grid, block, 0, stream>>>(
                y, x, weights_packed, scales, bias, C, OC );
    }

    void cuda_matvec_decode_bf16_qint6(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream )
    {
        if ( group_size != 32 || C % 64 != 0 )
        {
            throw std::invalid_argument( std::format(
                "cuda_matvec_decode_bf16_qint6: group_size {} with C {} is unsupported; the group must be 32 "
                "and C a multiple of 64", group_size, C ) );
        }

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( ( OC + kMatvecBlockOC - 1 ) / kMatvecBlockOC );

        constexpr int kWideMinimumC = 8192;

        if ( C >= kWideMinimumC )
            matvec_decode_bf16_qint6_kernel<32, 32><<<grid, block, 0, stream>>>(
                y, x, weights_packed, scales, bias, C, OC );
        else
            matvec_decode_bf16_qint6_kernel<32, 16><<<grid, block, 0, stream>>>(
                y, x, weights_packed, scales, bias, C, OC );
    }

    void cuda_matvec_decode_bf16_qint8(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       codes,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream )
    {
        if ( group_size != 32 || C % 32 != 0 )
        {
            throw std::invalid_argument( std::format(
                "cuda_matvec_decode_bf16_qint8: group_size {} with C {} is unsupported; the group must be 32 "
                "and C a multiple of 32", group_size, C ) );
        }

        const dim3 block( kMatvecThreadsPerOC, kMatvecBlockOC );
        const dim3 grid( ( OC + kMatvecBlockOC - 1 ) / kMatvecBlockOC );

        matvec_decode_bf16_qint8_kernel<<<grid, block, 0, stream>>>( y, x, codes, scales, bias, C, OC );
    }
}