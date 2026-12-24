#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace Mila::Dnn::Compute::Cuda::Linear
{
    // ========================================================================
    // FP32 Kernels
    // ========================================================================
    void cuda_matvec_decode_fp32(
        float* y,
        const float* x,
        const float* weight,
        const float* bias,
        int C,
        int OC,
        cudaStream_t stream );

    // Reduction kernels
    void cuda_reduce_sum_batch_fp32(
        float* dBias,
        const float* dY,
        int outer_size,
        int out_features,
        cudaStream_t stream );

    // ========================================================================
    // BF16 Kernels
    // ========================================================================
    void cuda_matvec_decode_bf16(
    __nv_bfloat16* y,
        const __nv_bfloat16* x,
        const __nv_bfloat16* weight,
        const __nv_bfloat16* bias,
        int C,
        int OC,
        cudaStream_t stream );

    /**
     * @brief BF16 activation x FP8-E4M3 weight decode-path matvec with per-channel dequantization.
     *
     * Computes y[oc] = scale[oc] * sum(x[c] * (float)weight[oc, c]) + bias[oc].
     * Requires C % 8 == 0 (8 FP8 elements per int2 load).
     */
    void cuda_matvec_decode_bf16_qfp8(
        __nv_bfloat16* y,
        const __nv_bfloat16* x,
        const __nv_fp8_e4m3* weight,
        const float* scales,
        const __nv_bfloat16* bias,
        int C,
        int OC,
        cudaStream_t stream );

    /**
     * @brief BF16 activation x FP4-E2M1 weight decode-path matvec with per-group dequantization.
     *
     * Computes y[oc] = sum_c( x[c] * fp4_decode(W[oc,c]) * scale[oc, c/group_size] ) + bias[oc].
     * Weights are stored as packed FP4-E2M1 nibbles (2 per byte: low=even col, high=odd col).
     * Scales are float32 [OC, C/group_size] — one scale per group along K.
     *
     * Requires C % 8 == 0. group_size must be 64 or 128.
     *
     * @param weights_packed  Device uint8 packed FP4 weights [OC x C/2].
     * @param scales          Device float32 per-group scales [OC x C/group_size].
     * @param group_size      Quantization group size along C (64 or 128).
     */
    void cuda_matvec_decode_bf16_qfp4(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const float*         scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream );

    /**
     * @brief BF16 activation x INT4 weight decode-path matvec with per-group IEEE half scales.
     *
     * Computes y[oc] = sum_c( x[c] * ( code[oc,c] - 8 ) * scale[oc, c/group_size] ) + bias[oc], the layout of
     * Int4Packing.ixx: codes packed two per byte (low = even column), scales [OC, C/group_size].
     *
     * @throws std::invalid_argument unless group_size is 32 and divides C.
     */
    void cuda_matvec_decode_bf16_qint4(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream );

    /**
     * @brief BF16 activation x INT6 weight decode-path matvec with per-group IEEE half scales.
     *
     * Computes y[oc] = sum_c( x[c] * ( code[oc,c] - 32 ) * scale[oc, c/group_size] ) + bias[oc], the layout of
     * Int6Packing.ixx: each row [3 * C / 4] bytes, its codes' low nibbles then their high two bits; scales
     * [OC, C/group_size].
     *
     * @throws std::invalid_argument unless group_size is 32 and C a multiple of 64.
     */
    void cuda_matvec_decode_bf16_qint6(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       weights_packed,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream );

    /**
     * @brief BF16 activation x INT8 weight decode-path matvec with per-group IEEE half scales.
     *
     * Computes y[oc] = sum_c( x[c] * code[oc,c] * scale[oc, c/group_size] ) + bias[oc], the layout of Int8Packing.ixx:
     * codes [OC, C], scales [OC, C/group_size].
     *
     * @throws std::invalid_argument unless group_size is 32 and C a multiple of 32.
     */
    void cuda_matvec_decode_bf16_qint8(
        __nv_bfloat16*       y,
        const __nv_bfloat16* x,
        const uint8_t*       codes,
        const __half*        scales,
        const __nv_bfloat16* bias,
        int                  C,
        int                  OC,
        int                  group_size,
        cudaStream_t         stream );

    /**
     * @brief BF16 bias gradient reduction: dBias[out] += sum over the batch of dY[row, out].
     *
     * Accumulates in FP32 and converts once on the final store; a BF16 running sum stops
     * accumulating once a term falls more than 256x below the partial. Handles any
     * out_features (no 32-multiple restriction, unlike the FP32 pair).
     */
    void cuda_reduce_sum_batch_bf16(
        __nv_bfloat16* dBias,
        const __nv_bfloat16* dY,
        int batch_size,
        int out_features,
        cudaStream_t stream );

    // REVIEW: FP16 has no bias-gradient reduction. Scoped by the "Remove FP16" decision
    // (BACKLOG, Production Hardening) -- implement only if FP16 survives that trace.

    //void cuda_reduce_sum_batch_fp16(
    //    half* dBias,
    //    const half* dY,
    //    int batch_size,
    //    int out_features,
    //    cudaStream_t stream );

    // Matmul functions
    void cuda_matmul_forward_fp32(
        float* Y,
        const float* X,
        const float* weight, const float* bias,
        int outer_size, int C, int OC,
        cudaStream_t stream );

    void cuda_matmul_backward_fp32(
        float* dX,
        float* dW,
        float* dB,
        const float* dY,
        const float* X,
        const float* weight,
        int outer_size, int C, int OC,
        cudaStream_t stream );

    void cuda_matmul_forward_fp16(
        half* Y, const half* X,
        const half* weight, const half* bias,
        int outer_size, int C, int OC,
        cudaStream_t stream );

    // ========================================================================
    // FP8 Prefill Kernels
    // ========================================================================

    /**
     * @brief Apply per-channel scales to a BF16 output matrix in-place.
     *
     * Computes output[t, out] *= scales[out] for all t in [0, outer_size).
     * Post-GEMM correction for the native FP8 cuBLASLt path.
     */
    void cuda_fp8_apply_per_channel_scales(
        __nv_bfloat16* output,
        const float* scales,
        int outer_size,
        int out_features,
        cudaStream_t stream );

    /**
     * @brief Dequantize FP8-E4M3 weights to BF16 using per-channel scales.
     *
     * Computes output[out, k] = float(input[out, k]) * scales[out].
     * Produces a temporary BF16 weight copy for the BF16 fallback GEMM path.
     */
    void cuda_fp8_dequantize_to_bf16(
        __nv_bfloat16* output,
        const __nv_fp8_e4m3* input,
        const float* scales,
        int out_features,
        int in_features,
        cudaStream_t stream );
}
