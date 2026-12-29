#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "../../../Encodings/Rope/Kernels/Rope.cuh"

namespace Mila::Dnn::Compute::Cuda::Qsa
{
    /**
     * @brief The indexer's geometry for one call (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.3).
     *
     * A block b holds the tokens b * compress_ratio .. b * compress_ratio + compress_ratio - 1; a query at position p
     * sees (p + 1) / compress_ratio complete blocks and a tail of the rest.
     */
    struct QsaIndexerShape
    {
        int batch;
        int tokens;            ///< T, the call's tokens: a prefill chunk, or 1 in decode
        int heads;             ///< query heads; there is one key head
        int head_dim;
        int compress_ratio;
        int block_budget;      ///< blocks a query keeps
        int selection_width;   ///< budget + compress_ratio - 1, the width of a query's selection row
        int max_blocks;        ///< the compressed-key cache's rows per sequence
        int rotary_dim;        ///< leading channels of a head that rotate
        float epsilon;
    };

    /**
     * @brief Where the call's first token sits: on the device in decode, so a recorded step replays at every position,
     * or the host value in prefill.
     */
    struct QsaPosition
    {
        int host;
        const int* device;     ///< read in place of host when not null
        const int* rotary;     ///< where each cache row stands (RotaryPositions.cuh); null where a position is its row
    };

    /// Rotate each query head in place at its token's position. @p query is [B, T, heads, head_dim].
    void cuda_qsa_rope_queries_fp32( float* query, const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream );
    void cuda_qsa_rope_queries_bf16( __nv_bfloat16* query, const Rope::RopeAngleParameters& angles,
        const QsaIndexerShape& shape, QsaPosition position, cudaStream_t stream );

    /**
     * @brief The compressed key of every block that completes in this call, into @p cache [B, max_blocks, head_dim].
     *
     * kc[b] = RoPE_at(b * ratio)( RmsNorm_k( mean( raw keys of block b ) ) ), at its first token's position. A block's earlier tokens are read from
     * @p open_block [B, ratio, head_dim], the raw keys of the block still open before the call; its later ones from
     * @p keys [B, T, head_dim]. Run before cuda_qsa_store_open_block, which overwrites the slots read here.
     */
    void cuda_qsa_compress_fp32( float* cache, const float* open_block, const float* keys, const float* norm_weight,
        const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape, QsaPosition position, cudaStream_t stream );
    void cuda_qsa_compress_bf16( __nv_bfloat16* cache, const __nv_bfloat16* open_block, const __nv_bfloat16* keys,
        const __nv_bfloat16* norm_weight, const Rope::RopeAngleParameters& angles, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream );

    /// The raw keys of the block left open after this call, each into slot position % ratio of @p open_block.
    void cuda_qsa_store_open_block_fp32( float* open_block, const float* keys, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream );
    void cuda_qsa_store_open_block_bf16( __nv_bfloat16* open_block, const __nv_bfloat16* keys, const QsaIndexerShape& shape,
        QsaPosition position, cudaStream_t stream );

    /**
     * @brief Each query's score of each block it sees: sum over heads of relu( q_h . kc[b] ) / sqrt( head_dim ).
     *
     * Queries row_begin .. row_begin + rows - 1 of the call, into @p scores [B, rows, score_stride]. @p grid_blocks
     * bounds the blocks any of them sees: the host knows it in prefill; in decode it is max_blocks, and the kernel
     * reads how many there are from the device.
     */
    void cuda_qsa_score_fp32( float* scores, const float* query, const float* cache, const QsaIndexerShape& shape,
        QsaPosition position, int row_begin, int rows, int score_stride, int grid_blocks, cudaStream_t stream );
    void cuda_qsa_score_bf16( float* scores, const __nv_bfloat16* query, const __nv_bfloat16* cache,
        const QsaIndexerShape& shape, QsaPosition position, int row_begin, int rows, int score_stride, int grid_blocks,
        cudaStream_t stream );

    /**
     * @brief Each query's selection, into @p selected [B, T, selection_width]: the token positions of its top
     * block_budget blocks and its tail, ascending, -1 in the slots left over.
     *
     * A query that sees no more blocks than the budget keeps every token it sees, and reads no score. Of equal scores
     * at the cut, the lower blocks are kept.
     */
    void cuda_qsa_select( int* selected, const float* scores, const QsaIndexerShape& shape, QsaPosition position,
        int row_begin, int rows, int score_stride, cudaStream_t stream );
}
