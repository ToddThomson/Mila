#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>

namespace Mila::Dnn::Compute::Cuda::DeltaNet
{
    constexpr int kMmaMaxHeadDim = 128;

    /// Whether launchGatedDeltaRuleMma takes heads of these dims: whole 16 x 16 tiles, up to 128.
    constexpr bool gatedDeltaRuleMmaTakes( int head_k_dim, int head_v_dim )
    {
        return head_k_dim % 16 == 0 && head_v_dim % 16 == 0 && head_k_dim > 0 && head_v_dim > 0
            && head_k_dim <= kMmaMaxHeadDim && head_v_dim <= kMmaMaxHeadDim;
    }

    /// The dynamic shared memory a CTA of launchGatedDeltaRuleMma takes, which the device must allow.
    size_t gatedDeltaRuleMmaSharedBytes( int head_k_dim, int head_v_dim );

    /**
     * @brief cuda_gated_delta_rule_bf16's chunked form on the tensor cores; @p state is [batch, heads, head_k_dim, head_v_dim].
     *
     * The same recurrence to float summation order and the two BF16 parts an FP32 factor is read in.
     */
    void launchGatedDeltaRuleMma( __nv_bfloat16* out, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
        const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* state,
        int batch, int steps, int num_k_heads, int num_v_heads, int head_k_dim, int head_v_dim, cudaStream_t stream );
}
