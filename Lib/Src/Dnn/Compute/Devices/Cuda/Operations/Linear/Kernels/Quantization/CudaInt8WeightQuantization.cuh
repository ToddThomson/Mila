/**
 * @file CudaInt8WeightQuantization.cuh
 * @brief Per-group BF16->INT8 weight quantization for CudaLinearOp, and its expansion back to BF16 for a prefill.
 *
 * Quantizing produces exactly the codes and scales of the CPU reference codec in Int8Packing.ixx.
 */

#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace Mila::Dnn::Compute::Cuda::Linear
{
    /**
     * @brief Per-group BF16->INT8 quantization with async device upload.
     *
     * All device operations are issued on stream; nothing synchronizes.
     *
     * @param src_bf16      Host pointer to BF16 weights [out_features * in_features], pinned for async DMA.
     * @param dst_codes     Device codes [out_features * in_features], layout of Int8Packing.ixx.
     * @param dst_scales    Device IEEE half scales [out_features * in_features / group_size].
     * @param out_features  Rows.
     * @param in_features   Columns; a multiple of group_size.
     * @param group_size    Must be 32.
     * @param dev_staging   Device buffer of at least one BF16 row; rows are quantized in blocks that fit.
     * @param staging_bytes Capacity of dev_staging.
     * @param stream        CUDA stream.
     *
     * @throws std::runtime_error on an unsupported group size, a staging buffer smaller than one row, or a
     *         failed CUDA call.
     */
    void cuda_quantize_int8_per_group(
        const void*  src_bf16,
        void*        dst_codes,
        void*        dst_scales,
        int64_t      out_features,
        int64_t      in_features,
        int          group_size,
        void*        dev_staging,
        size_t       staging_bytes,
        cudaStream_t stream );

    /**
     * @brief Expand rows of INT8 codes into a BF16 staging buffer, each weight code * scale rounded once.
     *
     * @param output       Device BF16 buffer [out_features, in_features].
     * @param codes        Device codes [out_features, in_features].
     * @param scales       Device IEEE half scales [out_features, in_features / 32].
     */
    void cuda_int8_dequantize_to_bf16(
        __nv_bfloat16* output,
        const uint8_t* codes,
        const __half*  scales,
        int            out_features,
        int            in_features,
        cudaStream_t   stream );

} // namespace Mila::Dnn::Compute::Cuda::Linear
