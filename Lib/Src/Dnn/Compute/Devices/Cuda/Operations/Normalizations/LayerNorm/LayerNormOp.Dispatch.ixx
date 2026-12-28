module;
#include <cublasLt.h>
#include <cuda_bf16.h>
#include "Kernels/LayerNorm.cuh"

export module Compute.CudaLayerNormOp:Dispatch;

import std;

namespace Mila::Dnn::Compute::Cuda::LayerNorm
{
    namespace Detail
    {
        /**
         * @brief CUDA kernel dispatcher for LayerNorm operations.
         *
         * Specialized for float (FP32) and __nv_bfloat16 (BF16, contiguous rows forward only).
         */
        template <typename TNative>
            requires std::is_same_v<TNative, float> || std::is_same_v<TNative, __nv_bfloat16>
        struct cuda_layernorm_impl;

        template <>
        struct cuda_layernorm_impl<float>
        {
            cuda_layernorm_impl() = default;

            static inline void forward(
                float* Y, const float* X,
                const float* weight, const float* bias,
                float* mean, float* rstd,
                int outer_size, int inner_size, int norm_dim,
                float epsilon,
                cudaStream_t stream )
            {
                cuda_layernorm_forward_fp32( Y, mean, rstd, X, weight, bias, outer_size, inner_size, norm_dim, epsilon, stream );
            }

            static inline void forward_fast(
                float* Y, const float* X,
                const float* weight, const float* bias,
                float* mean, float* rstd,
                int num_slices, int norm_dim,
                float epsilon,
                cudaStream_t stream )
            {
                cuda_layernorm_forward_fp32_contig( Y, mean, rstd, X, weight, bias, num_slices, norm_dim, epsilon, stream );
            }

            static inline void backward(
                float* dX, float* dweight, float* dbias,
                const float* dY, const float* X, const float* weight,
                const float* mean, const float* rstd,
                int outer_size, int inner_size, int norm_dim,
                cudaStream_t stream )
            {
                cuda_layernorm_backward_fp32( dX, dweight, dbias, dY, X, weight, mean, rstd, outer_size, inner_size, norm_dim, stream );
            }

            static inline void backward_fast(
                float* dX, float* dweight, float* dbias,
                const float* dY, const float* X, const float* weight,
                const float* mean, const float* rstd,
                int num_slices, int norm_dim,
                cudaStream_t stream )
            {
                cuda_layernorm_backward_fp32_contig( dX, dweight, dbias, dY, X, weight, mean, rstd, num_slices, norm_dim, stream );
            }
        };

        template <>
        struct cuda_layernorm_impl<__nv_bfloat16>
        {
            cuda_layernorm_impl() = default;

            static inline void forward_fast(
                __nv_bfloat16* Y, const __nv_bfloat16* X,
                const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                int num_slices, int norm_dim,
                float epsilon,
                cudaStream_t stream )
            {
                cuda_layernorm_forward_bf16_contig( Y, X, weight, bias, num_slices, norm_dim, epsilon, stream );
            }
        };
    }
}
