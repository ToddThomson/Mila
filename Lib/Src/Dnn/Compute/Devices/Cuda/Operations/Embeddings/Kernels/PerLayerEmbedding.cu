/**
 * @file PerLayerEmbedding.cu
 * @brief Kernels and host launchers for the elementwise steps of Qwen 4's per-layer embedding, FP32 and BF16.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "PerLayerEmbedding.cuh"

namespace Mila::Dnn::Compute::Cuda::Embedding
{
    namespace
    {
        constexpr int kGateBlockSize = 256;
        constexpr int kCombineBlockSize = 256;

        __device__ __forceinline__ float load( float value ) { return value; }
        __device__ __forceinline__ float load( __nv_bfloat16 value ) { return __bfloat162float( value ); }

        template<typename T>
        __device__ __forceinline__ T store( float value );

        template<>
        __device__ __forceinline__ float store<float>( float value ) { return value; }

        template<>
        __device__ __forceinline__ __nv_bfloat16 store<__nv_bfloat16>( float value ) { return __float2bfloat16( value ); }

        template<typename T>
        __global__ void gate_kernel( T* __restrict__ gated, const T* __restrict__ key, const T* __restrict__ query,
            const T* __restrict__ value, int streams, int model_dim, float sqrt_model_dim )
        {
            __shared__ float partial[ kGateBlockSize ];
            __shared__ float gate;

            const int row = blockIdx.x / streams;
            const int stream_index = blockIdx.x % streams;
            const long long base = ( static_cast<long long>( row ) * streams + stream_index ) * model_dim;

            float sum = 0.0f;

            for ( int h = threadIdx.x; h < model_dim; h += blockDim.x )
            {
                sum += load( key[ base + h ] ) * load( query[ base + h ] );
            }

            partial[ threadIdx.x ] = sum;
            __syncthreads();

            for ( int width = blockDim.x / 2; width > 0; width /= 2 )
            {
                if ( threadIdx.x < width )
                {
                    partial[ threadIdx.x ] += partial[ threadIdx.x + width ];
                }

                __syncthreads();
            }

            if ( threadIdx.x == 0 )
            {
                const float score = partial[ 0 ] / sqrt_model_dim;
                const float magnitude = sqrtf( fmaxf( fabsf( score ), 1e-6f ) );

                // sign(0) is 0, as torch.sign gives it, so a zero score gates by sigmoid(0).
                const float signed_score = score > 0.0f ? magnitude : ( score < 0.0f ? -magnitude : 0.0f );

                gate = 1.0f / ( 1.0f + expf( -signed_score ) );
            }

            __syncthreads();

            const T* value_row = value + static_cast<long long>( row ) * model_dim;

            for ( int h = threadIdx.x; h < model_dim; h += blockDim.x )
            {
                gated[ base + h ] = store<T>( gate * load( value_row[ h ] ) );
            }
        }

        template<typename T>
        __global__ void combine_kernel( T* __restrict__ output, const T* __restrict__ residual, const T* __restrict__ gated,
            const T* __restrict__ conv, int count )
        {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;

            if ( i < count )
            {
                const float c = load( conv[ i ] );

                output[ i ] = store<T>( load( residual[ i ] ) + ( load( gated[ i ] ) + c / ( 1.0f + expf( -c ) ) ) );
            }
        }

        template<typename T>
        void launchGate( T* gated, const T* key, const T* query, const T* value, int rows, int streams, int model_dim, cudaStream_t stream )
        {
            const int blocks = rows * streams;

            if ( blocks > 0 )
            {
                gate_kernel<T><<<blocks, kGateBlockSize, 0, stream>>>(
                    gated, key, query, value, streams, model_dim, sqrtf( static_cast<float>( model_dim ) ) );
            }

            cudaCheck( cudaGetLastError() );
        }

        template<typename T>
        void launchCombine( T* output, const T* residual, const T* gated, const T* conv, int count, cudaStream_t stream )
        {
            if ( count > 0 )
            {
                combine_kernel<T><<<ceil_div( count, kCombineBlockSize ), kCombineBlockSize, 0, stream>>>(
                    output, residual, gated, conv, count );
            }

            cudaCheck( cudaGetLastError() );
        }
    }

    void cuda_per_layer_embedding_gate( float* gated, const float* key, const float* query, const float* value,
        int rows, int streams, int model_dim, cudaStream_t stream )
    {
        launchGate( gated, key, query, value, rows, streams, model_dim, stream );
    }

    void cuda_per_layer_embedding_gate( __nv_bfloat16* gated, const __nv_bfloat16* key, const __nv_bfloat16* query,
        const __nv_bfloat16* value, int rows, int streams, int model_dim, cudaStream_t stream )
    {
        launchGate( gated, key, query, value, rows, streams, model_dim, stream );
    }

    void cuda_per_layer_embedding_combine( float* output, const float* residual, const float* gated, const float* conv,
        int count, cudaStream_t stream )
    {
        launchCombine( output, residual, gated, conv, count, stream );
    }

    void cuda_per_layer_embedding_combine( __nv_bfloat16* output, const __nv_bfloat16* residual, const __nv_bfloat16* gated,
        const __nv_bfloat16* conv, int count, cudaStream_t stream )
    {
        launchCombine( output, residual, gated, conv, count, stream );
    }
}
