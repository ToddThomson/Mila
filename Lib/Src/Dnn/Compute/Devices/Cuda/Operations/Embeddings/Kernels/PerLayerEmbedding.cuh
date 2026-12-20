#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace Mila::Dnn::Compute::Cuda::Embedding
{
    /**
     * @brief The per-stream gate of Qwen 4's per-layer embedding, applied to the value.
     *
     *   s_i         = < K_i, Q_i > / sqrt(H)                   over one stream's H elements, summed in FP32
     *   s_i         = sign(s_i) * sqrt( max(|s_i|, 1e-6) )
     *   gated[i, h] = sigmoid(s_i) * V[h]
     *
     * One block per (row, stream).
     *
     * @param key [rows, n * H], the normalized key; @param query [rows, n * H], the normalized stream;
     * @param value [rows, H]; @param gated [rows, n * H].
     */
    void cuda_per_layer_embedding_gate( float* gated, const float* key, const float* query, const float* value,
        int rows, int streams, int model_dim, cudaStream_t stream );
    void cuda_per_layer_embedding_gate( __nv_bfloat16* gated, const __nv_bfloat16* key, const __nv_bfloat16* query,
        const __nv_bfloat16* value, int rows, int streams, int model_dim, cudaStream_t stream );

    /// output = stream + ( gated + silu( conv ) ), elementwise in FP32.
    void cuda_per_layer_embedding_combine( float* output, const float* residual, const float* gated, const float* conv,
        int count, cudaStream_t stream );
    void cuda_per_layer_embedding_combine( __nv_bfloat16* output, const __nv_bfloat16* residual, const __nv_bfloat16* gated,
        const __nv_bfloat16* conv, int count, cudaStream_t stream );
}
