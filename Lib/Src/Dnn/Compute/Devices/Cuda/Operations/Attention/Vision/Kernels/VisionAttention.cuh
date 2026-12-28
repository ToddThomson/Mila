#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::Vision
{
    /// The one head size the kernels serve: both towers Mila runs have 16 heads of 72.
    inline constexpr int kVisionHeadSize = 72;

    /**
     * @brief Turn each head of @p values [patches, heads, 72] in place by its patch's position on two axes.
     *
     * @param positions  [patches, 2]: the first 18 pairs of a head turn by the first number, the last 18 by the second.
     * @param whole_head Channel i pairs with i + 36; otherwise with i + 18 inside each half of the head.
     */
    void cuda_vision_rope_bf16( __nv_bfloat16* values, const int* positions, int patches, int heads,
        bool whole_head, float theta, cudaStream_t stream );

    /**
     * @brief Attention in which every patch attends every patch: Y = softmax( scale * Q K^T ) V, head by head.
     *
     * All four are [patches, heads, 72], contiguous and aligned to 16 bytes. Needs no memory beside them.
     */
    void cuda_vision_attention_bf16( const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
        __nv_bfloat16* Y, int patches, int heads, float scale, cudaStream_t stream );
}
