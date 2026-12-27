/**
 * @file CudaTensorOps.Random.ixx
 * @brief CUDA random initialization partition for tensor buffers.
 *
 * Provides device-dispatched normal and uniform random initialization using cuRAND.
 * Reuses the cached cuRAND generator from CudaExecutionContext when provided,
 * avoiding per-call generator creation overhead.
 */

module;
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <curand.h>
#include "Kernels/Random.h"
#include "Kernels/Transfer.Copy.h"

export module Compute.CudaTensorOps:Random;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Compute.ExecutionContext;
import Compute.IExecutionContext;
import Compute.DeviceType;
//import Compute.DeviceTraits;
import Compute.DeviceId;
import Compute.CudaTensorDataType;
import Core.RandomGenerator;

import Cuda.Helpers;
import Cuda.Error;

namespace Mila::Dnn::Compute::Cuda
{
    using namespace Mila::Dnn::Compute;

    namespace
    {
        // cuRAND emits FP32; anything narrower is produced by generating into an FP32
        // scratch buffer and converting. FP32/BF16/FP16 have that conversion; the FP8 and
        // packed-FP4 types do not, and are rejected at compile time rather than narrowed
        // silently -- train-from-scratch into a 4-bit weight is not a meaningful request,
        // and the `is_float_type` constraint alone would otherwise admit it.
        // The message each use sites passes to static_assert is spelled out there rather
        // than shared from a constant: static_assert's operand must be a string literal
        // until C++26, so a named const char* is a syntax error, not a factoring.
        template<typename TNative>
        inline constexpr bool kIsSupportedRandomType =
            std::is_same_v<TNative, float> ||
            std::is_same_v<TNative, __nv_bfloat16> ||
            std::is_same_v<TNative, __half>;
    }

    export struct RandomOps
    {
        /**
         * @brief Fill a float tensor with values drawn from N(mean, stddev^2) using cuRAND.
         *
         * When exec_context is provided, the cached generator from CudaExecutionContext
         * is reused. Without a context, a temporary generator is created and destroyed
         * per call, seeded from Core::RandomGenerator.
         *
         * curandGenerateNormal requires an even element count (Box-Muller pairs). If the
         * tensor has an odd element count, a temporary device buffer of size n+1 is
         * allocated, the full even count is generated into it, and n elements are copied
         * to the tensor. This is zero-overhead for even-sized tensors.
         *
         * @tparam TDataType Floating-point tensor data type.
         * @tparam TMemoryResource CUDA memory resource type.
         * @param tensor Destination tensor (pre-allocated).
         * @param mean Mean of the normal distribution.
         * @param stddev Standard deviation of the normal distribution.
         * @param exec_context Optional execution context for stream and generator reuse (borrowed, not owned).
         *
         * BF16 and FP16 tensors are generated into an FP32 scratch buffer and narrowed by
         * launch_convert_copy_kernel; FP32 generates in place. FP8 and FP4 are a compile
         * error rather than a silent narrowing -- see the static_assert below.
         *
         * @throws std::runtime_error On cuRAND or CUDA failure.
         */
        template<TensorDataType TDataType, typename TMemoryResource>
            requires isValidTensor<TDataType, TMemoryResource> && TensorDataTypeTraits<TDataType>::is_float_type
        static void fill_normal(
            Tensor<TDataType, TMemoryResource>& tensor,
            float mean,
            float stddev,
            IExecutionContext* exec_context = nullptr )
        {
            using NativeType = typename Cuda::TensorDataTypeMap<TDataType>::device_type;
            static_assert( kIsSupportedRandomType<NativeType>,
                "CudaTensorOps random fills support FP32, BF16 and FP16 only. FP8 and FP4 tensors "
                "are quantized from a loaded checkpoint, not randomly initialized." );

            constexpr bool kIsFp32 = std::is_same_v<NativeType, float>;

            std::size_t n = static_cast<std::size_t>( tensor.size() );
            if ( n == 0 )
                return;

            void* raw_dst = static_cast<ITensor&>(tensor).rawData();
            if ( !raw_dst )
                return;

            cudaStream_t stream = nullptr;
            bool needs_sync = false;
            curandGenerator_t gen = nullptr;
            bool owns_gen = false;

            if ( exec_context )
            {
                auto* cuda_ctx = cast_context_<DeviceType::Cuda>( exec_context );
                stream = cuda_ctx->getStream();
                gen = cuda_ctx->getCurandGenerator();
            }
            else
            {
                DeviceId device_id = tensor.getDeviceId();
                
                Cuda::setCurrentDevice( device_id.index );
                
                needs_sync = true;
                gen = make_temp_generator_( nullptr );
                owns_gen = true;
            }

            // curandGenerateNormal requires an even count (Box-Muller pairs).
            std::size_t gen_count = n + (n & 1);

            // Two independent reasons to generate somewhere other than the tensor:
            // an odd count needs one element of padding, and a non-FP32 tensor cannot
            // receive cuRAND output at all -- its buffer is half (BF16/FP16) the size of
            // the FP32 values cuRAND writes, so generating in place overruns it.
            const bool needs_scratch = !kIsFp32 || (n & 1);

            float* temp_buf = nullptr;
            float* gen_dst = static_cast<float*>(raw_dst);

            if ( needs_scratch )
            {
                // As void**, which calls the C function. The header's typed cudaMalloc is a static template, so naming
                // it here would name an entity private to this translation unit from each one that instantiates this.
                cudaError_t err = cudaMalloc( reinterpret_cast<void**>( &temp_buf ), gen_count * sizeof(float) );

                if ( err != cudaSuccess )
                {
                    cudaDiscardLastError();
                    if ( owns_gen ) curandDestroyGenerator( gen );
                    throw std::runtime_error( "cudaMalloc failed for normal distribution scratch buffer" );
                }

                gen_dst = temp_buf;
            }

            curandStatus_t status = curandGenerateNormal( gen, gen_dst, gen_count, mean, stddev );

            if ( status != CURAND_STATUS_SUCCESS )
            {
                if ( temp_buf ) cudaFree( temp_buf );
                if ( owns_gen ) curandDestroyGenerator( gen );
                throw std::runtime_error( "curandGenerateNormal failed" );
            }

            if ( temp_buf )
            {
                if constexpr ( kIsFp32 )
                {
                    cudaMemcpyAsync( raw_dst, temp_buf, n * sizeof(float), cudaMemcpyDeviceToDevice, stream );
                }
                else
                {
                    Cuda::launch_convert_copy_kernel<float, NativeType>(
                        temp_buf, static_cast<NativeType*>(raw_dst), n, stream );
                }

                // cudaFree synchronizes the device, so the async copy/convert above has
                // completed before the scratch buffer goes away.
                cudaFree( temp_buf );
            }

            if ( owns_gen )
                curandDestroyGenerator( gen );

            if ( needs_sync )
            {
                cudaError_t err = cudaStreamSynchronize( stream );

                if ( err != cudaSuccess )
                    throw std::runtime_error( std::string( "cudaStreamSynchronize failed: " ) + cudaGetErrorString( err ) );
            }
        }

        /**
         * @brief Fill a float tensor with uniform values in [min_val, max_val) using cuRAND.
         *
         * cuRAND generates values in [0, 1), which are scaled and shifted to [min_val, max_val)
         * by a device kernel. When exec_context is provided, the cached generator is reused.
         * Without a context, a temporary generator is created and destroyed per call.
         *
         * @tparam TDataType Floating-point tensor data type.
         * @tparam TMemoryResource CUDA memory resource type.
         * @param tensor Destination tensor (pre-allocated).
         * @param min_val Lower bound of the uniform range (inclusive).
         * @param max_val Upper bound of the uniform range (exclusive).
         * @param exec_context Optional execution context for stream and generator reuse (borrowed, not owned).
         *
         * BF16 and FP16 tensors are generated and scaled in an FP32 scratch buffer, then
         * narrowed; FP32 works in place. The scale/shift happens before the narrowing so
         * the arithmetic runs at full precision and only the final value is rounded.
         *
         * @throws std::runtime_error On cuRAND or CUDA failure.
         */
        template<TensorDataType TDataType, typename TMemoryResource>
            requires isValidTensor<TDataType, TMemoryResource> && TensorDataTypeTraits<TDataType>::is_float_type
        static void fill_uniform(
            Tensor<TDataType, TMemoryResource>& tensor,
            float min_val,
            float max_val,
            IExecutionContext* exec_context = nullptr )
        {
            using NativeType = typename Cuda::TensorDataTypeMap<TDataType>::device_type;
            static_assert( kIsSupportedRandomType<NativeType>,
                "CudaTensorOps random fills support FP32, BF16 and FP16 only. FP8 and FP4 tensors "
                "are quantized from a loaded checkpoint, not randomly initialized." );

            constexpr bool kIsFp32 = std::is_same_v<NativeType, float>;

            std::size_t n = static_cast<std::size_t>( tensor.size() );
            if ( n == 0 )
                return;

            void* raw_dst = static_cast<ITensor&>(tensor).rawData();
            if ( !raw_dst )
                return;

            cudaStream_t stream = nullptr;
            bool needs_sync = false;
            curandGenerator_t gen = nullptr;
            bool owns_gen = false;

            if ( exec_context )
            {
                auto* cuda_ctx = cast_context_<DeviceType::Cuda>( exec_context );
                stream = cuda_ctx->getStream();
                gen = cuda_ctx->getCurandGenerator();
            }
            else
            {
                DeviceId device_id = tensor.getDeviceId();
                
                Cuda::setCurrentDevice( device_id.index );
                
                needs_sync = true;
                gen = make_temp_generator_( nullptr );
                owns_gen = true;
            }

            // A non-FP32 tensor cannot receive cuRAND output: its buffer is half the size
            // of the FP32 values cuRAND writes, so generating in place overruns it.
            float* temp_buf = nullptr;
            float* dst = static_cast<float*>( raw_dst );

            if constexpr ( !kIsFp32 )
            {
                // As void**, for the reason fill_normal gives.
                cudaError_t err = cudaMalloc( reinterpret_cast<void**>( &temp_buf ), n * sizeof(float) );

                if ( err != cudaSuccess )
                {
                    cudaDiscardLastError();
                    if ( owns_gen ) curandDestroyGenerator( gen );
                    throw std::runtime_error( "cudaMalloc failed for uniform distribution scratch buffer" );
                }

                dst = temp_buf;
            }

            curandStatus_t status = curandGenerateUniform( gen, dst, n );

            if ( status != CURAND_STATUS_SUCCESS )
            {
                if ( temp_buf ) cudaFree( temp_buf );
                if ( owns_gen ) curandDestroyGenerator( gen );
                throw std::runtime_error( "curandGenerateUniform failed" );
            }

            // Scale generated [0, 1) values to [min_val, max_val) at FP32, then narrow.
            Cuda::launch_scale_shift( dst, n, min_val, max_val, stream );

            // if constexpr, not a runtime test on temp_buf: launch_convert_copy_kernel
            // has no <float, float> instantiation, so on the FP32 instantiation a runtime
            // guard would still have to compile a call that does not link. The scratch
            // buffer is allocated unconditionally above whenever the type is not FP32, so
            // reaching here on that branch means temp_buf is non-null.
            if constexpr ( !kIsFp32 )
            {
                Cuda::launch_convert_copy_kernel<float, NativeType>(
                    temp_buf, static_cast<NativeType*>(raw_dst), n, stream );

                // cudaFree synchronizes the device, so the convert above has completed.
                cudaFree( temp_buf );
            }

            if ( owns_gen )
                curandDestroyGenerator( gen );

            if ( needs_sync )
            {
                cudaError_t err = cudaStreamSynchronize( stream );

                if ( err != cudaSuccess )
                    throw std::runtime_error( std::string( "cudaStreamSynchronize failed: " ) + cudaGetErrorString( err ) );
            }
        }

    private:
        
        // Creates and seeds a temporary cuRAND generator bound to the given stream.
        // Caller owns the returned generator and must call curandDestroyGenerator on it.
        static curandGenerator_t make_temp_generator_( cudaStream_t stream )
        {
            curandGenerator_t gen = nullptr;
            curandStatus_t status = curandCreateGenerator( &gen, CURAND_RNG_PSEUDO_DEFAULT );

            if ( status != CURAND_STATUS_SUCCESS )
                throw std::runtime_error( "Failed to create cuRAND generator" );

            auto seed = static_cast<unsigned long long>( Core::RandomGenerator::getInstance().getSeed() );
            status = curandSetPseudoRandomGeneratorSeed( gen, seed );

            if ( status != CURAND_STATUS_SUCCESS )
            {
                curandDestroyGenerator( gen );
                throw std::runtime_error( "Failed to seed cuRAND generator" );
            }

            status = curandSetStream( gen, stream );

            if ( status != CURAND_STATUS_SUCCESS )
            {
                curandDestroyGenerator( gen );
                throw std::runtime_error( "Failed to bind cuRAND generator to stream" );
            }

            return gen;
        }
    };
}