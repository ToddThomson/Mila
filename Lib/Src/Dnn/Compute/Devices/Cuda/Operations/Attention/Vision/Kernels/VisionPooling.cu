// VisionPooling.cu
//
// The end of a vision tower: each token is the average of its patches, standardized. FP32 from the first sum to the last
// product, because the bias is taken from a value of its own size: Gemma 4 26B-A4B's reaches 53,760, where BF16 steps by 256.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include "CudaUtils.h"
#include "VisionPooling.cuh"

namespace Mila::Dnn::Compute::Cuda::Vision
{
    namespace
    {
        __global__ void vision_pooling_kernel( const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ bias,
            const __nv_bfloat16* __restrict__ scale, __nv_bfloat16* __restrict__ Y, int tokens, int group, int width, float gain )
        {
            const std::size_t index = static_cast<std::size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;

            if ( index >= static_cast<std::size_t>( tokens ) * width )
                return;

            const std::size_t token = index / width;
            const int channel = static_cast<int>( index % width );
            const __nv_bfloat16* values = X + token * group * width + channel;
            float sum = 0.0f;

            for ( int patch = 0; patch < group; ++patch )
                sum += __bfloat162float( values[ static_cast<std::size_t>( patch ) * width ] );

            const float mean = sum / static_cast<float>( group );

            Y[ index ] = __float2bfloat16_rn(
                ( mean * gain - __bfloat162float( bias[ channel ] ) ) * __bfloat162float( scale[ channel ] ) );
        }
    }

    void cuda_vision_pooling_bf16( const __nv_bfloat16* X, const __nv_bfloat16* bias, const __nv_bfloat16* scale,
        __nv_bfloat16* Y, int tokens, int group, int width, float gain, cudaStream_t stream )
    {
        constexpr int kPoolingThreads = 256;
        const std::size_t values = static_cast<std::size_t>( tokens ) * width;
        const unsigned blocks = static_cast<unsigned>( ( values + kPoolingThreads - 1 ) / kPoolingThreads );

        vision_pooling_kernel <<< blocks, kPoolingThreads, 0, stream >>> ( X, bias, scale, Y, tokens, group, width, gain );
        cudaCheck( cudaGetLastError() );
    }
}
