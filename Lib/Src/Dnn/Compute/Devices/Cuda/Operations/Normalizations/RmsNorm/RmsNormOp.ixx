/**
 * @file RmsNormOp.ixx
 * @brief CUDA implementation of RMS Normalization operation.
 */

module;
#include <cuda_fp16.h>
#include "Kernels/RmsNorm.cuh"

// DEBUG: Remove these when not needed.

export module Compute.CudaRmsNormOp;

import std;
import :Dispatch;

import Dnn.Components.RmsNormConfig;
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
import Compute.DeviceAllocation;
import Logging.Logger;

namespace Mila::Dnn::Compute::Cuda::RmsNorm
{
    using namespace Mila::Dnn;

    /**
     * @brief CUDA implementation of RMS Normalization.
     *
     * Normalizes activations using root-mean-square across a specified axis,
     * then applies an optional affine transform with learnable weight and bias.
     *
     * This class mirrors the LayerNorm op structure but calls RMS-specific kernels.
     *
     * @tparam TPrecision Abstract tensor precision (FP32, FP16, etc.)
     */
    export template<TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, DeviceType::Cuda>
    class CudaRmsNormOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using MR = CudaDeviceMemoryResource;
        using OperationBaseType = Operation<DeviceType::Cuda, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;

        CudaRmsNormOp( IExecutionContext* context, const RmsNormConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaRmsNormOp" ) )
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
         */
        void setParameters( ITensor* weight, ITensor* bias ) override
        {
            if ( !weight )
            {
                throw std::invalid_argument( "CudaRmsNormOp::setParameters - weight parameter is required" );
            }

            if ( weight->getDeviceType() != DeviceType::Cuda )
            {
                throw std::invalid_argument( "CudaRmsNormOp::setParameters - weight must be a CUDA tensor" );
            }

            weight_ = static_cast<NativeType*>(weight->rawData());

            if ( config_.hasBias() )
            {
                if ( !bias )
                {
                    throw std::invalid_argument( "CudaRmsNormOp::setParameters - bias parameter expected but null was provided" );
                }

                if ( bias->getDeviceType() != DeviceType::Cuda )
                {
                    throw std::invalid_argument( "CudaRmsNormOp::setParameters - bias must be a CUDA tensor" );
                }

                bias_ = static_cast<NativeType*>(bias->rawData());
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
         *
         * @param weight_grad Gradient accumulator for weight parameter (required)
         * @param bias_grad Gradient accumulator for bias parameter (optional)
         */
        void setGradients( ITensor* weight_grad, ITensor* bias_grad ) override
        {
            if ( !weight_grad )
            {
                throw std::invalid_argument( "CudaRmsNormOp::setGradients - weight gradient is required" );
            }

            if ( weight_grad->getDeviceType() != DeviceType::Cuda )
            {
                throw std::invalid_argument( "CudaRmsNormOp::setGradients - weight gradient must be a CUDA tensor" );
            }

            weight_grad_ = static_cast<NativeType*>(weight_grad->rawData());

            if ( config_.hasBias() )
            {
                if ( !bias_grad )
                {
                    throw std::invalid_argument( "CudaRmsNormOp::setGradients - bias gradient expected but null was provided" );
                }

                if ( bias_grad->getDeviceType() != DeviceType::Cuda )
                {
                    throw std::invalid_argument( "CudaRmsNormOp::setGradients - bias gradient must be a CUDA tensor" );
                }

                bias_grad_ = static_cast<NativeType*>(bias_grad->rawData());
            }
            else
            {
                bias_grad_ = nullptr;
            }
        }

        /**
         * @brief Prepare operation for execution with concrete input shape.
         *
         * Computes normalization axis, partitions tensor dimensions, and, in a training build,
         * allocates the forward-pass statistics backward() reads.
         */
        void build( const BuildContext& config ) override
        {
            if ( weight_ == nullptr )
            {
                throw std::runtime_error( "CudaRmsNormOp::build requires parameters bound via setParameters() before build()" );
            }

            if ( config_.hasBias() && bias_ == nullptr )
            {
                throw std::runtime_error( "CudaRmsNormOp::build - bias expected by config but not bound via setParameters()" );
            }

            const auto& input_shape = config.inputShape();

            if ( !config_.getNormalizedShape().empty() )
            {
                if ( input_shape.size() < config_.getNormalizedShape().size() )
                {
                    throw std::invalid_argument( "CudaRmsNormOp::build - input rank is less than normalized_shape rank" );
                }

                std::size_t offset = input_shape.size() - config_.getNormalizedShape().size();

                for ( std::size_t i = 0; i < config_.getNormalizedShape().size(); ++i )
                {
                    if ( input_shape[ offset + i ] != config_.getNormalizedShape()[ i ] )
                    {
                        throw std::invalid_argument( "CudaRmsNormOp::build - input trailing dimensions don't match normalized_shape" );
                    }
                }
            }
            else if ( !config_.getAxis().has_value() )
            {
                throw std::invalid_argument( "CudaRmsNormOp::build - configuration must specify normalized_shape or axis before build()" );
            }

            const auto& shape = input_shape;
            const std::int64_t ndim = static_cast<std::int64_t>(shape.size());

            std::int64_t axis = -1;

            if ( config_.getAxis().has_value() )
            {
                axis = config_.getAxis().value();
            }
            else
            {
                axis = static_cast<std::int64_t>(shape.size()) - static_cast<std::int64_t>(config_.getNormalizedShape().size());
            }

            if ( axis < 0 )
            {
                axis += ndim;
            }

            if ( axis < 0 || axis >= ndim )
            {
                throw std::invalid_argument( "CudaRmsNormOp::build - computed axis out of range" );
            }

            norm_axis_ = axis;

            std::int64_t outer = 1;
            for ( std::int64_t i = 0; i < axis; ++i )
            {
                outer *= static_cast<std::int64_t>( shape[ i ] );
            }

            std::int64_t inner = 1;
            for ( std::int64_t i = axis + 1; i < ndim; ++i )
            {
                inner *= static_cast<std::int64_t>( shape[ i ] );
            }

            const std::int64_t dim = static_cast<std::int64_t>( shape[ axis ] );
            const std::int64_t group_size = config_.getGroupSize() > 0 ? static_cast<std::int64_t>( config_.getGroupSize() ) : dim;

            if ( dim % group_size != 0 )
            {
                throw std::invalid_argument( "CudaRmsNormOp::build - group size does not divide the normalized extent" );
            }

            groups_ = static_cast<int>( dim / group_size );

            // The kernels launch each group as a slice and find its weight span from the slice index,
            // which holds only while slices are contiguous rows.
            if ( groups_ > 1 && inner != 1 )
            {
                throw std::invalid_argument( "CudaRmsNormOp::build - a grouped norm must normalize the innermost axis" );
            }

            const std::int64_t num_slices = outer * groups_ * inner;

            outer_size_ = static_cast<int>( outer );
            inner_size_ = static_cast<int>( inner );
            norm_dim_ = static_cast<int>( dim );

            max_slices_ = num_slices;
            rstd_tensor_.reset();
            rstd_ = nullptr;

            // Only backward() reads the statistics, so an inference build holds none.
            if ( config.isTrainingMode() )
            {
                rstd_tensor_ = std::make_shared<TensorType>( context_->getDeviceId(), shape_t{ num_slices }, "rstd" );
                rstd_ = static_cast<NativeType*>(rstd_tensor_->rawData());
            }

            OperationBaseType::build( config );
        }

        /**
         * @brief Execute forward pass (hot path).
         *
         * Computes RMS-normalized output and, in a training build, keeps the statistics backward() reads.
         * Launch geometry is derived from the runtime input shape; build() fixes only the
         * normalization axis and the maximum slice count.
         */
        void forward( const ITensor& input, ITensor& output ) const
        {
            const auto& input_shape = input.shape();
            const std::int64_t ndim = static_cast<std::int64_t>( input_shape.size() );

            // Launch geometry follows the runtime tensor, not the build shape: components
            // are built once at the widest (prefill chunk) shape but decode calls arrive
            // with a single row. Mirrors CudaLayerNormOp::forward.
            if ( norm_axis_ >= ndim || static_cast<std::int64_t>( input_shape[ norm_axis_ ] ) != norm_dim_ )
            {
                throw std::runtime_error( "CudaRmsNormOp::forward - input shape is incompatible with the built normalization axis" );
            }

            std::int64_t outer = 1;

            for ( std::int64_t i = 0; i < norm_axis_; ++i )
            {
                outer *= static_cast<std::int64_t>( input_shape[ i ] );
            }

            std::int64_t inner = 1;

            for ( std::int64_t i = norm_axis_ + 1; i < ndim; ++i )
            {
                inner *= static_cast<std::int64_t>( input_shape[ i ] );
            }

            if ( outer * groups_ * inner > max_slices_ )
            {
                throw std::runtime_error( "CudaRmsNormOp::forward - runtime slice count exceeds the built maximum" );
            }

            const NativeType* X = static_cast<const NativeType*>(input.rawData());
            NativeType* Y = static_cast<NativeType*>(output.rawData());

            cudaStream_t stream = context_->getStream();

            Detail::cuda_rmsnorm_impl<NativeType>::forward(
                Y, X,
                weight_, bias_,
                rstd_,
                static_cast<int>( outer * groups_ ), static_cast<int>( inner ), norm_dim_ / groups_,
                config_.getEpsilon(), config_.getUnitOffset(), groups_,
                stream );
        }

        /**
         * @brief Execute backward pass (hot path).
         *
         * Computes input gradient and accumulates parameter gradients using
         * forward-pass statistics cached during forward().
         */
        void backward(
            const ITensor& input,
            const ITensor& output_grad,
            ITensor& input_grad ) const
        {
            if ( rstd_ == nullptr )
            {
                throw std::logic_error( "CudaRmsNormOp::backward - the operation was not built for training" );
            }

            const NativeType* X = static_cast<const NativeType*>(input.rawData());
            const NativeType* dY = static_cast<const NativeType*>(output_grad.rawData());
            NativeType* dX = static_cast<NativeType*>(input_grad.rawData());

            cudaStream_t stream = context_->getStream();

            Detail::cuda_rmsnorm_impl<NativeType>::backward(
                dX, weight_grad_, bias_grad_,
                dY, X, weight_,
                rstd_,
                outer_size_ * groups_, inner_size_, norm_dim_ / groups_, config_.getUnitOffset(), groups_,
                stream );
        }

        std::size_t getStateMemorySize() const override
        {
            return rstd_tensor_ ? occupiedTensorBytes( *rstd_tensor_ ) : 0;
        }

        std::size_t getRequiredStateMemorySize( const BuildContext& context ) const override
        {
            if ( !context.isTrainingMode() )
            {
                return 0;
            }

            const auto& shape = context.inputShape();
            const std::int64_t rank = static_cast<std::int64_t>( shape.size() );
            std::int64_t axis = config_.getAxis().has_value() ? config_.getAxis().value()
                : rank - static_cast<std::int64_t>( config_.getNormalizedShape().size() );
            axis = axis < 0 ? axis + rank : axis;

            const dim_t dim = shape[ static_cast<std::size_t>( axis ) ];
            const dim_t group_size = config_.getGroupSize() > 0 ? config_.getGroupSize() : dim;
            dim_t slices = dim / group_size;

            for ( std::int64_t i = 0; i < rank; ++i )
            {
                slices *= i == axis ? 1 : shape[ static_cast<std::size_t>( i ) ];
            }

            return occupiedDeviceBytes( storageBytes<TPrecision>( slices ), context.getAllocationGranularity() );
        }

        OperationType getOperationType() const override
        {
            return OperationType::RmsNormOp;
        }

        std::string getName() const override
        {
            return "Cuda::RmsNormOp";
        }

        const RmsNormConfig& getConfig() const
        {
            return config_;
        }

    private:
        RmsNormConfig config_;
        CudaExecutionContext* context_;
        Detail::cuda_rmsnorm_impl<NativeType> impl_;

        NativeType* weight_{ nullptr };
        NativeType* bias_{ nullptr };
        NativeType* weight_grad_{ nullptr };
        NativeType* bias_grad_{ nullptr };

        std::shared_ptr<TensorType> rstd_tensor_;
        NativeType* rstd_{ nullptr };

        /// The most slices a forward pass may have, from the shape built for.
        std::int64_t max_slices_{ 0 };

        std::int64_t norm_axis_{ -1 };
        int outer_size_{ 0 };
        int inner_size_{ 0 };
        int norm_dim_{ 0 };
        int groups_{ 1 };
    };

}