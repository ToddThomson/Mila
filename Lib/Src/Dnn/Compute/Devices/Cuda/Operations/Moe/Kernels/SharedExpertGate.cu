/**
 * @file SharedExpertGate.cu
 * @brief The shared expert's gate: one dot product per row, its sigmoid, and the gated sum, FP32 and BF16.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "device_launch_parameters.h"
#include "CudaUtils.h"
#include "SharedExpertGate.cuh"

namespace Mila::Dnn::Compute::Cuda::Moe
{
    namespace
    {
        constexpr int kBlockSize = 256;
        constexpr int kWarpSize = 32;

        __device__ __forceinline__ float load( float value ) { return value; }
        __device__ __forceinline__ float load( __nv_bfloat16 value ) { return __bfloat162float( value ); }

        template<typename T>
        __device__ __forceinline__ T store( float value );

        template<>
        __device__ __forceinline__ float store<float>( float value ) { return value; }

        template<>
        __device__ __forceinline__ __nv_bfloat16 store<__nv_bfloat16>( float value ) { return __float2bfloat16( value ); }

        // Every thread of the block reads the whole row's input before any thread writes, so output may alias routed
        // but never input.
        template<typename T>
        __global__ void shared_expert_gate_kernel( T* output, const T* __restrict__ input, const T* __restrict__ weight,
            const T* routed, const T* __restrict__ shared, int hidden_size )
        {
            __shared__ float warp_sums[ kBlockSize / kWarpSize ];
            __shared__ float gate;

            const int row = blockIdx.x;
            const T* row_input = input + static_cast<long long>( row ) * hidden_size;

            float partial = 0.0f;

            for ( int h = threadIdx.x; h < hidden_size; h += blockDim.x )
            {
                partial += load( row_input[ h ] ) * load( weight[ h ] );
            }

            for ( int offset = kWarpSize / 2; offset > 0; offset /= 2 )
            {
                partial += __shfl_down_sync( 0xffffffffu, partial, offset );
            }

            const int lane = threadIdx.x % kWarpSize;
            const int warp = threadIdx.x / kWarpSize;

            if ( lane == 0 )
            {
                warp_sums[ warp ] = partial;
            }

            __syncthreads();

            if ( threadIdx.x == 0 )
            {
                float logit = 0.0f;

                for ( int i = 0; i < kBlockSize / kWarpSize; ++i )
                {
                    logit += warp_sums[ i ];
                }

                gate = 1.0f / ( 1.0f + expf( -logit ) );
            }

            __syncthreads();

            const long long base = static_cast<long long>( row ) * hidden_size;

            for ( int h = threadIdx.x; h < hidden_size; h += blockDim.x )
            {
                output[ base + h ] = store<T>( load( routed[ base + h ] ) + gate * load( shared[ base + h ] ) );
            }
        }

        template<typename T>
        void launch( T* output, const T* input, const T* weight, const T* routed, const T* shared,
            int rows, int hidden_size, cudaStream_t stream )
        {
            if ( rows > 0 )
            {
                shared_expert_gate_kernel<T><<<rows, kBlockSize, 0, stream>>>( output, input, weight, routed, shared, hidden_size );
            }

            cudaCheck( cudaGetLastError() );
        }
    }

    void cuda_shared_expert_gate( float* output, const float* input, const float* weight, const float* routed,
        const float* shared, int rows, int hidden_size, cudaStream_t stream )
    {
        launch( output, input, weight, routed, shared, rows, hidden_size, stream );
    }

    void cuda_shared_expert_gate( __nv_bfloat16* output, const __nv_bfloat16* input, const __nv_bfloat16* weight,
        const __nv_bfloat16* routed, const __nv_bfloat16* shared, int rows, int hidden_size, cudaStream_t stream )
    {
        launch( output, input, weight, routed, shared, rows, hidden_size, stream );
    }
}
