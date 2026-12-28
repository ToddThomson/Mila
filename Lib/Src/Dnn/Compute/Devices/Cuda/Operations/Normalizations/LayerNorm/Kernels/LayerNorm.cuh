#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::LayerNorm
{
    inline constexpr int WARP_SIZE = 32;

    /**
     * @brief FP32 layer normalization forward pass.
     *
     * @param Y Normalized output
     * @param mean Per-slice mean statistics (outer_size * inner_size elements)
     * @param rstd Per-slice reciprocal standard deviation (outer_size * inner_size elements)
     * @param X Input tensor
     * @param weight Scaling parameters (norm_dim elements)
     * @param bias Shift parameters (norm_dim elements)
     * @param outer_size Product of dimensions before normalization axis
     * @param inner_size Product of dimensions after normalization axis
     * @param norm_dim Size of normalized dimension
     * @param epsilon Small constant for numerical stability
     * @param stream CUDA stream for asynchronous execution
     */
    void cuda_layernorm_forward_fp32(
        float* Y,
        float* mean, float* rstd,
        const float* X,
        const float* weight, const float* bias,
        int outer_size, int inner_size, int norm_dim,
        float epsilon,
        cudaStream_t stream );

    void cuda_layernorm_forward_fp32_contig(
        float* Y,
        float* mean, float* rstd,
        const float* X,
        const float* weight, const float* bias,
        int num_slices, int norm_dim,
        float epsilon,
        cudaStream_t stream );

    /**
     * @brief FP32 layer normalization backward pass.
     *
     * @param dX Input gradient (same shape as X)
     * @param dweight Weight parameter gradient accumulator (norm_dim elements)
     * @param dbias Bias parameter gradient accumulator (norm_dim elements)
     * @param dY Output gradient
     * @param X Original forward pass input
     * @param weight Forward pass weight parameters
     * @param mean Forward pass mean statistics
     * @param rstd Forward pass reciprocal standard deviation
     * @param outer_size Product of dimensions before normalization axis
     * @param inner_size Product of dimensions after normalization axis
     * @param norm_dim Size of normalized dimension
     * @param stream CUDA stream for asynchronous execution
     */
    void cuda_layernorm_backward_fp32(
        float* dX,
        float* dweight, float* dbias,
        const float* dY,
        const float* X,
        const float* weight,
        const float* mean, const float* rstd,
        int outer_size, int inner_size, int norm_dim,
        cudaStream_t stream );

    void cuda_layernorm_backward_fp32_contig(
        float* dX,
        float* dweight, float* dbias,
        const float* dY,
        const float* X,
        const float* weight,
        const float* mean, const float* rstd,
        int num_slices, int norm_dim,
        cudaStream_t stream );

    /**
     * @brief BF16 layer normalization forward pass over contiguous rows. There is no backward pass at BF16.
     *
     * Every sum and product is in FP32; no statistics are kept.
     *
     * @param Y Normalized output, num_slices rows of norm_dim
     * @param X Input, the same shape
     * @param weight Scaling parameters (norm_dim elements), null for none
     * @param bias Shift parameters (norm_dim elements), null for none
     */
    void cuda_layernorm_forward_bf16_contig(
        __nv_bfloat16* Y,
        const __nv_bfloat16* X,
        const __nv_bfloat16* weight, const __nv_bfloat16* bias,
        int num_slices, int norm_dim,
        float epsilon,
        cudaStream_t stream );
}
