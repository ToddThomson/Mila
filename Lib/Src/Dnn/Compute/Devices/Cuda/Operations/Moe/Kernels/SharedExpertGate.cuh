#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @brief output[r, h] = routed[r, h] + sigmoid( input[r, :] . weight ) * shared[r, h], overloaded on storage type.
     *
     * One block per row; the dot product and the sigmoid are in float at either storage type, and the gate is never
     * rounded to the storage type before it scales. @p output may be @p routed. Every argument is fixed for a decode
     * step, so a recorded step replays unchanged.
     */
    void cuda_shared_expert_gate( float* output, const float* input, const float* weight, const float* routed,
        const float* shared, int rows, int hidden_size, cudaStream_t stream );
    void cuda_shared_expert_gate( __nv_bfloat16* output, const __nv_bfloat16* input, const __nv_bfloat16* weight,
        const __nv_bfloat16* routed, const __nv_bfloat16* shared, int rows, int hidden_size, cudaStream_t stream );
}
