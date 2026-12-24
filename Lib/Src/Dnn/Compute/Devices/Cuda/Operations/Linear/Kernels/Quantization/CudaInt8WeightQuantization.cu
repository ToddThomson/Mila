/**
 * @file CudaInt8WeightQuantization.cu
 * @brief Per-group BF16->INT8 weight quantization, one warp per group of 32, and the expansion back to BF16.
 *
 * The rule is Int8Packing.ixx's, and every arithmetic step uses an explicitly rounded intrinsic so that no
 * compiler setting (fast math, contraction) can move a code.
 */

#include <algorithm>
#include <stdexcept>
#include <format>
#include "CudaInt8WeightQuantization.cuh"

namespace Mila::Dnn::Compute::Cuda::Linear
{
    namespace
    {
        constexpr int kGroupSize = 32;
        constexpr int kGroupsPerBlock = 8;
        constexpr unsigned kFullWarp = 0xFFFFFFFFu;

        /**
         * Grid (out_features, ceil(groups / kGroupsPerBlock)); block kGroupsPerBlock warps. Warp w of block
         * (row, y) encodes group y * kGroupsPerBlock + w of that row; lane l holds its element l.
         */
        __global__ void quantize_int8_per_group_kernel(
            const __nv_bfloat16* __restrict__ source,
            uint8_t*             __restrict__ codes,
            __half*              __restrict__ scales,
            int                              in_features )
        {
            const int lane = static_cast<int>( threadIdx.x ) & 31;
            const int group = static_cast<int>( blockIdx.y ) * kGroupsPerBlock + ( static_cast<int>( threadIdx.x ) >> 5 );
            const int groups_per_row = in_features / kGroupSize;

            if ( group >= groups_per_row )
                return;

            const int64_t row = blockIdx.x;
            const int64_t element = row * in_features + group * kGroupSize + lane;
            const float value = __bfloat162float( source[ element ] );

            float magnitude = fabsf( value );

            for ( int offset = 16; offset > 0; offset >>= 1 )
                magnitude = fmaxf( magnitude, __shfl_xor_sync( kFullWarp, magnitude, offset ) );

            // The code is taken against the scale as stored.
            const __half stored = __float2half_rn( __fdiv_rn( magnitude, 127.0f ) );
            const float scale = __half2float( stored );
            const float step = scale > 0.0f ? rintf( __fdiv_rn( value, scale ) ) : 0.0f;

            codes[ element ] = static_cast<uint8_t>( static_cast<int8_t>( fminf( fmaxf( step, -127.0f ), 127.0f ) ) );

            if ( lane == 0 )
                scales[ row * groups_per_row + group ] = stored;
        }

        /// One block a row; a thread takes every 256th run of 8 columns.
        __global__ void dequantize_int8_to_bf16_kernel(
            __nv_bfloat16* __restrict__ output,
            const uint8_t* __restrict__ codes,
            const __half*  __restrict__ scales,
            int                         in_features )
        {
            constexpr int kColumnsPerThread = 8;

            const int64_t row = blockIdx.x;
            const uint8_t* row_codes = codes + row * in_features;
            const __half* row_scales = scales + row * ( in_features / kGroupSize );
            __nv_bfloat16* row_output = output + row * in_features;

            for ( int c = threadIdx.x * kColumnsPerThread; c < in_features; c += blockDim.x * kColumnsPerThread )
            {
                const uint2 packed = *reinterpret_cast<const uint2*>( row_codes + c );
                const char* code = reinterpret_cast<const char*>( &packed );
                const float scale = __half2float( row_scales[ c / kGroupSize ] );

                __nv_bfloat162 pairs[ 4 ];

#pragma unroll
                for ( int p = 0; p < 4; ++p )
                {
                    pairs[ p ] = __floats2bfloat162_rn(
                        static_cast<float>( static_cast<signed char>( code[ 2 * p ] ) ) * scale,
                        static_cast<float>( static_cast<signed char>( code[ 2 * p + 1 ] ) ) * scale );
                }

                *reinterpret_cast<uint4*>( row_output + c ) = *reinterpret_cast<const uint4*>( pairs );
            }
        }
    }

    void cuda_quantize_int8_per_group(
        const void*  src_bf16,
        void*        dst_codes,
        void*        dst_scales,
        int64_t      out_features,
        int64_t      in_features,
        int          group_size,
        void*        dev_staging,
        size_t       staging_bytes,
        cudaStream_t stream )
    {
        if ( group_size != kGroupSize || in_features % kGroupSize != 0 )
        {
            throw std::runtime_error( std::format(
                "cuda_quantize_int8_per_group: group_size {} with in_features {} is unsupported; "
                "the group must be {} and divide in_features", group_size, in_features, kGroupSize ) );
        }

        const size_t row_bytes = static_cast<size_t>( in_features ) * sizeof( __nv_bfloat16 );

        if ( staging_bytes < row_bytes )
        {
            throw std::runtime_error( std::format(
                "cuda_quantize_int8_per_group: staging buffer of {} bytes cannot hold one row of {} bytes",
                staging_bytes, row_bytes ) );
        }

        const int64_t rows_per_chunk = static_cast<int64_t>( staging_bytes / row_bytes );
        const int64_t groups_per_row = in_features / kGroupSize;

        for ( int64_t row = 0; row < out_features; row += rows_per_chunk )
        {
            const int64_t rows = std::min( rows_per_chunk, out_features - row );
            const auto* chunk_source = static_cast<const __nv_bfloat16*>( src_bf16 ) + row * in_features;

            cudaError_t error = cudaMemcpyAsync(
                dev_staging, chunk_source, static_cast<size_t>( rows ) * row_bytes, cudaMemcpyHostToDevice, stream );

            if ( error != cudaSuccess )
            {
                throw std::runtime_error( std::format(
                    "cuda_quantize_int8_per_group: source upload failed at row {}: {}",
                    row, cudaGetErrorString( error ) ) );
            }

            const dim3 grid(
                static_cast<unsigned>( rows ),
                static_cast<unsigned>( ( groups_per_row + kGroupsPerBlock - 1 ) / kGroupsPerBlock ) );

            quantize_int8_per_group_kernel<<<grid, kGroupsPerBlock * 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>( dev_staging ),
                static_cast<uint8_t*>( dst_codes ) + row * in_features,
                static_cast<__half*>( dst_scales ) + row * groups_per_row,
                static_cast<int>( in_features ) );

            error = cudaGetLastError();

            if ( error != cudaSuccess )
            {
                throw std::runtime_error( std::format(
                    "cuda_quantize_int8_per_group: kernel launch failed: {}", cudaGetErrorString( error ) ) );
            }
        }
    }

    void cuda_int8_dequantize_to_bf16(
        __nv_bfloat16* output,
        const uint8_t* codes,
        const __half*  scales,
        int            out_features,
        int            in_features,
        cudaStream_t   stream )
    {
        constexpr int kThreads = 256;

        dequantize_int8_to_bf16_kernel<<<static_cast<unsigned>( out_features ), kThreads, 0, stream>>>(
            output, codes, scales, in_features );
    }

} // namespace Mila::Dnn::Compute::Cuda::Linear
