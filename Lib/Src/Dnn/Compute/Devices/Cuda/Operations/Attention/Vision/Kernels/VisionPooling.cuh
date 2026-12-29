#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::Vision
{
    /**
     * @brief Average each token's patches, then standardize: Y = ( mean * gain - bias ) * scale, in FP32 throughout.
     *
     * @param X     [tokens * group, width]: a token's patches are consecutive rows.
     * @param bias  [width], in the units of the mean times the gain.
     * @param scale [width].
     * @param Y     [tokens, width], not X.
     */
    void cuda_vision_pooling_bf16( const __nv_bfloat16* X, const __nv_bfloat16* bias, const __nv_bfloat16* scale,
        __nv_bfloat16* Y, int tokens, int group, int width, float gain, cudaStream_t stream );
}
