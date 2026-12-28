/**
 * @file LayerNormOp.ixx
 * @brief CUDA implementation of Layer Normalization operation.
 */

module;
#include <cuda_bf16.h>
#include "Kernels/LayerNorm.cuh"

export module Compute.CudaLayerNormOp;

import std;
import :Dispatch;

import Dnn.Components.LayerNormConfig;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorHostTypeMap;
import Dnn.TensorPartitioning;
import Dnn.ComponentConfig;
import Compute.OperationBase;
import Compute.DeviceType;

// DEBUG:
import Compute.Device;
import Compute.DeviceId;
import Dnn.TensorOps;
import Compute.CpuMemoryResource;

import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.OperationType;
import Dnn.Component;
import Compute.MemoryResource;
import Compute.CudaDeviceMemoryResource;
import Compute.CudaTensorDataType;
import Compute.CudaDevice;
import Logging.Logger;

namespace Mila::Dnn::Compute::Cuda::LayerNorm
{
    using namespace Mila::Dnn;

    /**
     * @brief CUDA implementation of Layer Normalization.
     *
     * Normalizes activations along a specified axis by computing mean and variance,
     * then applying an affine transformation with learnable weight and bias parameters.
     *
     * Design philosophy:
     * - Two-phase initialization: build() allocates resources, forward()/backward() dispatch to kernels
     * - Component owns weight/bias parameters, operation caches device pointers
     * - Operation owns ephemeral forward-pass statistics (mean/rstd) required for backward
     * - All dimension computation happens once in build() for zero-overhead hot-path execution
     *
     * At BF16 it is inference only and normalizes the last axis only: what Gemma 4's image embedder runs. Both limits are
     * refused at build().
     *
     * @tparam TPrecision Abstract tensor precision (FP32, BF16)
     */
    export template<TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, DeviceType::Cuda>
    class CudaLayerNormOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using MR = CudaDeviceMemoryResource;
        using OperationBaseType = Operation<DeviceType::Cuda, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;

        /// The BF16 kernel covers contiguous rows and has no backward pass.
        static constexpr bool kForwardRowsOnly = ( TPrecision == TensorDataType::BF16 );

        CudaLayerNormOp( IExecutionContext* context, const LayerNormConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaLayerNormOp" ) )
            , config_( config )
            , impl_()
        {
            config_.validate();
        }

        /**
         * @brief Bind component-owned parameter tensors.
         *
         * Caches native device pointers for zero-overhead hot-path access.
         * Weight is required; bias is optional based on configuration.
         *
         * @param weight Scaling parameter applied after normalization (required)
         * @param bias Shift parameter applied after normalization (optional)
         *
         * @throws std::invalid_argument If weight is null or not a CUDA tensor
         * @throws std::invalid_argument If bias is required by config but null or not a CUDA tensor
         *
         * @note Must be called before build()
         */
        void setParameters( ITensor* weight, ITensor* bias ) override
        {
            if ( !weight )
            {
                throw std::invalid_argument( "CudaLayerNormOp::setParameters - weight parameter is required" );
            }

            if ( weight->getDeviceType() != DeviceType::Cuda )
            {
                throw std::invalid_argument( "CudaLayerNormOp::setParameters - weight must be a CUDA tensor" );
            }

            weight_ = static_cast<NativeType*>( weight->rawData() );
            weight_size_ = weight->size();

            if ( config_.hasBias() )
            {
                if ( !bias )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::setParameters - bias parameter expected but null was provided" );
                }

                if ( bias->getDeviceType() != DeviceType::Cuda )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::setParameters - bias must be a CUDA tensor" );
                }

                bias_ = static_cast<NativeType*>( bias->rawData() );
            }
            else
            {
                bias_ = nullptr;
            }
        }

        /**
         * @brief Bind component-owned parameter gradient tensors for training.
         *
         * Caches native device gradient pointers for backward pass writes.
         * Weight gradient is required; bias gradient is optional based on configuration.
         *
         * @param weight_grad Gradient accumulator for weight parameter (required)
         * @param bias_grad Gradient accumulator for bias parameter (optional)
         *
         * @throws std::invalid_argument If weight_grad is null or not a CUDA tensor
         * @throws std::invalid_argument If bias_grad is required by config but null or not a CUDA tensor
         *
         * @note Must be called before training (backward pass)
         */
        void setGradients( ITensor* weight_grad, ITensor* bias_grad ) override
        {
            if ( !weight_grad )
            {
                throw std::invalid_argument( "CudaLayerNormOp::setGradients - weight gradient is required" );
            }

            if ( weight_grad->getDeviceType() != DeviceType::Cuda )
            {
                throw std::invalid_argument( "CudaLayerNormOp::setGradients - weight gradient must be a CUDA tensor" );
            }

            weight_grad_ = static_cast<NativeType*>( weight_grad->rawData() );

            if ( config_.hasBias() )
            {
                if ( !bias_grad )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::setGradients - bias gradient expected but null was provided" );
                }

                if ( bias_grad->getDeviceType() != DeviceType::Cuda )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::setGradients - bias gradient must be a CUDA tensor" );
                }

                bias_grad_ = static_cast<NativeType*>( bias_grad->rawData() );
            }
            else
            {
                bias_grad_ = nullptr;
            }
        }

        /**
         * @brief Prepare operation for execution with concrete input shape.
         *
         * Cold-path initialization: computes normalization axis, partitions tensor dimensions,
         * and allocates forward-pass statistics storage.
         *
         * Dimension partitioning:
         * - norm_axis: The axis along which normalization is applied
         * - outer_size: Product of all dimensions before norm_axis
         * - inner_size: Product of all dimensions after norm_axis
         * - norm_dim: Size of the dimension at norm_axis
         *
         * Example: For shape [2, 3, 4, 5] with axis=2:
         * - norm_axis = 2
         * - outer_size = 2 * 3 = 6
         * - inner_size = 5
         * - norm_dim = 4
         *
         * Forward-pass statistics (mean, rstd) are allocated with size outer_size * inner_size
         * to store one mean/rstd value per normalized slice.
         *
         * @param input_shape Shape of input tensor to be normalized
         *
         * @throws std::runtime_error If parameters not bound via setParameters()
         * @throws std::invalid_argument If input shape incompatible with configuration
         * @throws std::invalid_argument If computed normalization axis is out of range
         *
         * @note After build(), forward() and backward() become pure dispatch with zero overhead
         */
        void build( const BuildContext& config ) override
        {
            if ( weight_ == nullptr )
            {
                throw std::runtime_error( "CudaLayerNormOp::build requires parameters bound via setParameters() before build()" );
            }

            if ( config_.hasBias() && bias_ == nullptr )
            {
                throw std::runtime_error( "CudaLayerNormOp::build - bias expected by config but not bound via setParameters()" );
            }

            const auto& input_shape = config.inputShape();

            validateNormalizedShape_( input_shape );

            int outer_size = 0;
            int inner_size = 0;
            int norm_dim = 0;
            std::int64_t num_slices = 0;
            std::int64_t normalized_features = 0;
            std::int64_t norm_axis = -1;

            computeRuntimePartition_( input_shape, norm_axis, outer_size, inner_size, norm_dim, num_slices, normalized_features );

            if ( weight_size_ != 0 && normalized_features != weight_size_ )
            {
                throw std::invalid_argument( "CudaLayerNormOp::build - weight size does not match normalized features" );
            }

            max_input_shape_ = input_shape;
            max_outer_size_ = outer_size;
            max_inner_size_ = inner_size;
            max_norm_dim_ = norm_dim;
            max_num_slices_ = num_slices;

            if constexpr ( kForwardRowsOnly )
            {
                if ( config.isTrainingMode() )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::build - BF16 has no backward pass; train at FP32" );
                }

                if ( inner_size != 1 )
                {
                    throw std::invalid_argument( "CudaLayerNormOp::build - BF16 normalizes the last axis only" );
                }
            }
            else
            {
                auto device = context_->getDeviceId();

                mean_tensor_ = std::make_shared<TensorType>( device, shape_t{ max_num_slices_ } );
                mean_tensor_->setName( "mean" );
                mean_ = static_cast<NativeType*>(mean_tensor_->rawData());

                rstd_tensor_ = std::make_shared<TensorType>( device, shape_t{ max_num_slices_ } );
                rstd_tensor_->setName( "rstd" );
                rstd_ = static_cast<NativeType*>(rstd_tensor_->rawData());
            }

            OperationBaseType::build( config );
        }

        /**
         * @brief Execute forward pass (hot path).
         *
         * Computes normalized output and caches forward-pass statistics (mean, rstd)
         * required for backward gradient computation.
         *
         * @param input Input tensor to normalize
         * @param output Normalized output tensor (same shape as input)
         */
        void forward( const ITensor& input, ITensor& output ) const
        {
            const auto& input_shape = input.shape();

            validateRuntimeShape_( input_shape );

            int outer_size = 0;
            int inner_size = 0;
            int norm_dim = 0;
            std::int64_t num_slices = 0;
            std::int64_t normalized_features = 0;
            std::int64_t norm_axis = -1;

            computeRuntimePartition_( input_shape, norm_axis, outer_size, inner_size, norm_dim, num_slices, normalized_features );

            if ( num_slices > max_num_slices_ )
            {
                throw std::runtime_error( "CudaLayerNormOp::forward - runtime slices exceed built max" );
            }

            if ( weight_size_ != 0 && normalized_features != weight_size_ )
            {
                throw std::runtime_error( "CudaLayerNormOp::forward - normalized features mismatch weight size" );
            }

            const NativeType* X = static_cast<const NativeType*>(input.rawData());
            NativeType* Y = static_cast<NativeType*>(output.rawData());

            cudaStream_t stream = context_->getStream();

            if constexpr ( kForwardRowsOnly )
            {
                Detail::cuda_layernorm_impl<NativeType>::forward_fast(
                    Y, X, weight_, bias_, static_cast<int>(num_slices), norm_dim, config_.getEpsilon(), stream );
            }
            else if ( norm_axis == static_cast<std::int64_t>(input_shape.size() - 1) && inner_size == 1 )
            {
                Detail::cuda_layernorm_impl<NativeType>::forward_fast(
                    Y, X,
                    weight_, bias_,
                    mean_, rstd_,
                    static_cast<int>(num_slices), norm_dim,
                    config_.getEpsilon(),
                    stream );
            }
            else
            {
                Detail::cuda_layernorm_impl<NativeType>::forward(
                    Y, X,
                    weight_, bias_,
                    mean_, rstd_,
                    outer_size, inner_size, norm_dim,
                    config_.getEpsilon(),
                    stream );
            }

            context_->synchronize();
        }

        /**
         * @brief Execute backward pass (hot path).
         *
         * Computes input gradient and accumulates parameter gradients using
         * forward-pass statistics cached during forward().
         *
         * @param input Original forward-pass input (required for gradient computation)
         * @param output_grad Gradient of loss with respect to output
         * @param input_grad Gradient of loss with respect to input (computed)
         */
        void backward(
            const ITensor& input,
            const ITensor& output_grad,
            ITensor& input_grad ) const
            requires ( !kForwardRowsOnly )
        {
            const auto& input_shape = input.shape();

            validateRuntimeShape_( input_shape );

            int outer_size = 0;
            int inner_size = 0;
            int norm_dim = 0;
            std::int64_t num_slices = 0;
            std::int64_t normalized_features = 0;
            std::int64_t norm_axis = -1;

            computeRuntimePartition_( input_shape, norm_axis, outer_size, inner_size, norm_dim, num_slices, normalized_features );

            if ( num_slices > max_num_slices_ )
            {
                throw std::runtime_error( "CudaLayerNormOp::backward - runtime slices exceed built max" );
            }

            if ( weight_size_ != 0 && normalized_features != weight_size_ )
            {
                throw std::runtime_error( "CudaLayerNormOp::backward - normalized features mismatch weight size" );
            }

            const NativeType* X = static_cast<const NativeType*>(input.rawData());
            const NativeType* dY = static_cast<const NativeType*>(output_grad.rawData());
            NativeType* dX = static_cast<NativeType*>(input_grad.rawData());

            cudaStream_t stream = context_->getStream();

            if ( norm_axis == static_cast<std::int64_t>(input_shape.size() - 1) && inner_size == 1 )
            {
                Detail::cuda_layernorm_impl<NativeType>::backward_fast(
                    dX, weight_grad_, bias_grad_,
                    dY, X, weight_,
                    mean_, rstd_,
                    static_cast<int>(num_slices), norm_dim,
                    stream );
            }
            else
            {
                Detail::cuda_layernorm_impl<NativeType>::backward(
                    dX, weight_grad_, bias_grad_,
                    dY, X, weight_,
                    mean_, rstd_,
                    outer_size, inner_size, norm_dim,
                    stream );
            }
        }

        OperationType getOperationType() const override
        {
            return OperationType::LayerNormOp;
        }

        std::string getName() const override
        {
            return "Cuda::LayerNormOp";
        }

        const LayerNormConfig& getConfig() const
        {
            return config_;
        }

    private:
        LayerNormConfig config_;
        CudaExecutionContext* context_;
        Detail::cuda_layernorm_impl<NativeType> impl_;

        NativeType* weight_{ nullptr };
        NativeType* bias_{ nullptr };
        NativeType* weight_grad_{ nullptr };
        NativeType* bias_grad_{ nullptr };
        std::int64_t weight_size_{ 0 };

        std::shared_ptr<TensorType> mean_tensor_;
        std::shared_ptr<TensorType> rstd_tensor_;
        NativeType* mean_{ nullptr };
        NativeType* rstd_{ nullptr };

        std::int64_t norm_axis_{ -1 };
        shape_t max_input_shape_;
        int max_outer_size_{ 0 };
        int max_inner_size_{ 0 };
        int max_norm_dim_{ 0 };
        dim_t max_num_slices_{ 0 };

        void validateNormalizedShape_( const shape_t& input_shape ) const
        {
            if ( !config_.getNormalizedShape().empty() )
            {
                if ( input_shape.size() < config_.getNormalizedShape().size() )
                {
                    throw std::invalid_argument( "CudaLayerNormOp - input rank is less than normalized_shape rank" );
                }

                std::size_t offset = input_shape.size() - config_.getNormalizedShape().size();

                for ( std::size_t i = 0; i < config_.getNormalizedShape().size(); ++i )
                {
                    if ( input_shape[ offset + i ] != config_.getNormalizedShape()[ i ] )
                    {
                        throw std::invalid_argument( "CudaLayerNormOp - input trailing dimensions don't match normalized_shape" );
                    }
                }
            }
            else if ( !config_.getAxis().has_value() )
            {
                throw std::invalid_argument( "CudaLayerNormOp - configuration must specify normalized_shape or axis" );
            }
        }

        void validateRuntimeShape_( const shape_t& input_shape ) const
        {
            validateNormalizedShape_( input_shape );

            if ( input_shape.size() != max_input_shape_.size() )
            {
                throw std::invalid_argument( "CudaLayerNormOp - runtime rank does not match built rank" );
            }

            for ( std::size_t i = 0; i < input_shape.size(); ++i )
            {
                if ( input_shape[ i ] > max_input_shape_[ i ] )
                {
                    throw std::invalid_argument( "CudaLayerNormOp - runtime dimension exceeds built max" );
                }
            }
        }

        void computeRuntimePartition_(
            const shape_t& input_shape,
            std::int64_t& norm_axis,
            int& outer_size,
            int& inner_size,
            int& norm_dim,
            std::int64_t& num_slices,
            std::int64_t& normalized_features ) const
        {
            const std::int64_t ndim = static_cast<std::int64_t>(input_shape.size());

            std::int64_t axis = -1;

            if ( config_.getAxis().has_value() )
            {
                axis = config_.getAxis().value();
            }
            else
            {
                axis = static_cast<std::int64_t>(input_shape.size()) -
                    static_cast<std::int64_t>(config_.getNormalizedShape().size());
            }

            if ( axis < 0 )
            {
                axis += ndim;
            }

            if ( axis < 0 || axis >= ndim )
            {
                throw std::invalid_argument( "CudaLayerNormOp - computed axis out of range" );
            }

            std::int64_t outer = 1;

            for ( std::int64_t i = 0; i < axis; ++i )
            {
                outer *= static_cast<std::int64_t>( input_shape[ i ] );
            }

            std::int64_t inner = 1;

            for ( std::int64_t i = axis + 1; i < ndim; ++i )
            {
                inner *= static_cast<std::int64_t>( input_shape[ i ] );
            }

            const std::int64_t dim = static_cast<std::int64_t>( input_shape[ axis ] );

            norm_axis = axis;
            outer_size = static_cast<int>( outer );
            inner_size = static_cast<int>( inner );
            norm_dim = static_cast<int>( dim );
            num_slices = outer * inner;

            if ( config_.getNormalizedShape().empty() )
            {
                normalized_features = dim;
            }
            else
            {
                normalized_features = dim * inner;
            }
        }

    };

}
