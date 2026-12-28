/**
 * @file LayerNorm.Bf16.cu
 * @brief BF16 CUDA kernel and host launcher for layer normalization of contiguous rows.
 *
 * All arithmetic is performed in float32; BF16 is used only for I/O.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "LayerNorm.cuh"

namespace Mila::Dnn::Compute::Cuda::LayerNorm
{
    namespace
    {
        // Sum of v over the warp, returned to every lane.
        __device__ __forceinline__ float warpSum( float v )
        {
            for ( int offset = WARP_SIZE / 2; offset > 0; offset /= 2 )
                v += __shfl_xor_sync( 0xffffffff, v, offset );

            return v;
        }
    }

    // One warp per row. The mean is taken in a pass of its own, so the variance is summed about it: subtracting
    // a squared mean from a mean of squares loses a flat row's variance, which is what epsilon is weighed against.
    __global__ void layernorm_forward_bf16_contig_kernel(
        __nv_bfloat16* __restrict__ out,
        const __nv_bfloat16* __restrict__ inp,
        const __nv_bfloat16* __restrict__ weight,
        const __nv_bfloat16* __restrict__ bias,
        int num_slices, int norm_dim, float epsilon )
    {
        const int lane_id = threadIdx.x % WARP_SIZE;
        const int idx = blockIdx.x * ( blockDim.x / WARP_SIZE ) + threadIdx.x / WARP_SIZE;

        if ( idx >= num_slices )
        {
            return;
        }

        const size_t row = static_cast<size_t>( idx ) * static_cast<size_t>( norm_dim );
        const __nv_bfloat16* x = inp + row;
        __nv_bfloat16* o = out + row;

        float sum = 0.0f;

        for ( int i = lane_id; i < norm_dim; i += WARP_SIZE )
        {
            sum += __bfloat162float( x[ i ] );
        }

        const float mean = warpSum( sum ) / static_cast<float>( norm_dim );

        float squares = 0.0f;

        for ( int i = lane_id; i < norm_dim; i += WARP_SIZE )
        {
            const float centered = __bfloat162float( x[ i ] ) - mean;
            squares += centered * centered;
        }

        const float rstd = rsqrtf( warpSum( squares ) / static_cast<float>( norm_dim ) + epsilon );

        for ( int i = lane_id; i < norm_dim; i += WARP_SIZE )
        {
            const float w = weight ? __bfloat162float( weight[ i ] ) : 1.0f;
            const float b = bias ? __bfloat162float( bias[ i ] ) : 0.0f;

            o[ i ] = __float2bfloat16( ( __bfloat162float( x[ i ] ) - mean ) * rstd * w + b );
        }
    }

    void cuda_layernorm_forward_bf16_contig(
        __nv_bfloat16* Y,
        const __nv_bfloat16* X,
        const __nv_bfloat16* weight, const __nv_bfloat16* bias,
        int num_slices, int norm_dim,
        float epsilon,
        cudaStream_t stream )
    {
        const int block_size = 512;
        const int grid_size = ceil_div( num_slices * WARP_SIZE, block_size );

        layernorm_forward_bf16_contig_kernel<<<grid_size, block_size, 0, stream>>>(
            Y, X, weight, bias, num_slices, norm_dim, epsilon );

        cudaCheck( cudaGetLastError() );
    }
}
