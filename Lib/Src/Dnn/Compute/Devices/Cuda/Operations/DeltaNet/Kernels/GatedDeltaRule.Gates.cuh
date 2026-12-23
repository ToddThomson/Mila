#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::DeltaNet
{
    __device__ __forceinline__ float toFloat( float x ) { return x; }
    __device__ __forceinline__ float toFloat( __nv_bfloat16 x ) { return __bfloat162float( x ); }

    // Matches torch.nn.functional.softplus, including its beta=1 threshold=20 cutover: past 20 the exp overflows long
    // before log1p could matter, and x IS the answer. Precise expf, not __expf: the FP32 arm is checked against a
    // float32 oracle at 1e-5, and the gates are a small part of either kernel's time.
    __device__ __forceinline__ float softplus( float x )
    {
        return x > 20.0f ? x : log1pf( expf( x ) );
    }

    __device__ __forceinline__ float sigmoid( float x )
    {
        return 1.0f / ( 1.0f + expf( -x ) );
    }
}
