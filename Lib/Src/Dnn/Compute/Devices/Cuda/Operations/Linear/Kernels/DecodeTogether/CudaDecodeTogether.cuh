/**
 * @file CudaDecodeTogether.cuh
 * @brief Decode's products of one input by several weight matrices, in one launch.
 *
 * A small product launched alone waits on the memory's latency and leaves the device nearly empty. Beside a larger one
 * of the same input it runs in the time the larger takes, and the launches between them are gone.
 */

#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "../DecodeRows/CudaDecodeRows.cuh"

namespace Mila::Dnn::Compute::Cuda::Linear
{
    /// The most products one launch takes.
    inline constexpr int kDecodeTogetherMaximum = 5;

    /// One product of the shared input: y[r, oc] = sum_c x[r, c] * W[oc, c] + bias[oc] for oc < OC.
    struct DecodeProduct
    {
        __nv_bfloat16* y;
        DecodeRowsWeights weights;      ///< Bf16 or Int8, the same format in every product of a launch
        const __nv_bfloat16* bias;      ///< may be null
        int OC;
    };

    /**
     * @brief The products of one row, each output bit for bit what the format's decode matvec writes.
     *
     * @throws std::invalid_argument for a count outside 1 to kDecodeTogetherMaximum, a format other than Bf16 and Int8,
     *         formats that differ, or a C the format's matvec refuses.
     */
    void cuda_matvec_decode_together_bf16(
        const __nv_bfloat16* x, const DecodeProduct* products, int count, int C, cudaStream_t stream );

    /**
     * @brief The products of 1 to kDecodeRowsMaximum rows, each output bit for bit what cuda_decode_rows_bf16() writes.
     *
     * @throws std::invalid_argument as cuda_matvec_decode_together_bf16() and cuda_decode_rows_bf16() do.
     */
    void cuda_decode_rows_together_bf16(
        const __nv_bfloat16* x, const DecodeProduct* products, int count, int rows, int C, cudaStream_t stream );

    /// A launch's products, by value.
    struct DecodeProducts
    {
        DecodeProduct product[ kDecodeTogetherMaximum ];
        int count;
    };

    /**
     * @brief Check a launch's products and put the fewest outputs first: their blocks are as long as the others' and would
     *        otherwise run on alone at the end.
     */
    DecodeProducts arrangeDecodeProducts( const DecodeProduct* products, int count, int C, const char* caller );

    inline int decodeBlocks( const DecodeProducts& products, int outputs_per_block )
    {
        int blocks = 0;

        for ( int i = 0; i < products.count; ++i )
            blocks += ( products.product[ i ].OC + outputs_per_block - 1 ) / outputs_per_block;

        return blocks;
    }

    /// The product CUDA block @p block belongs to, which becomes its index among that product's own blocks.
    __device__ __forceinline__ DecodeProduct decodeProductOf( const DecodeProducts& products, int outputs_per_block, int& block )
    {
        DecodeProduct product = products.product[ 0 ];
        int blocks = ( product.OC + outputs_per_block - 1 ) / outputs_per_block;
        bool found = block < blocks;

        for ( int i = 1; i < kDecodeTogetherMaximum; ++i )
        {
            if ( !found && i < products.count )
            {
                block -= blocks;
                product = products.product[ i ];
                blocks = ( product.OC + outputs_per_block - 1 ) / outputs_per_block;
                found = block < blocks;
            }
        }

        return product;
    }
}
