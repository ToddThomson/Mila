/**
 * @file CudaVisionAttentionOp.ixx
 * @brief A vision tower's attention on CUDA: positions on two axes, and every patch of one image attending every other.
 */

module;
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "Kernels/VisionAttention.cuh"

export module Compute.CudaVisionAttentionOp;

import std;
import Dnn.Components.VisionAttentionConfig;
import Dnn.Components.VisionRotaryLayout;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Compute.OperationBase;
import Compute.OperationType;
import Compute.DeviceType;
import Compute.IExecutionContext;
import Compute.ExecutionContext;

namespace Mila::Dnn::Compute::Cuda::Vision
{
    using namespace Mila::Dnn;

    /**
     * @brief Attention over the patches of one image, already projected and normalized. It keeps no state and needs no
     *        memory beside its tensors.
     */
    export template<TensorDataType TPrecision>
        requires ( TPrecision == TensorDataType::BF16 )
    class CudaVisionAttentionOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;
        using ConfigType = VisionAttentionConfig;

        /// @throws std::invalid_argument for a head size the kernel does not serve.
        CudaVisionAttentionOp( IExecutionContext* context, const VisionAttentionConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaVisionAttentionOp" ) )
            , config_( config )
        {
            config_.validate();

            if ( config_.getHeadDim() != kVisionHeadSize )
            {
                throw std::invalid_argument( std::format(
                    "CudaVisionAttentionOp: the kernel serves heads of {}, not {}", kVisionHeadSize, config_.getHeadDim() ) );
            }
        }

        /**
         * @brief Attend one image's patches.
         *
         * @param query     [patches, model_dim], turned in place to its patches' positions.
         * @param key       The same shape, turned in place too.
         * @param value     The same shape.
         * @param positions INT32 [patches, 2]: the axis the first half of a head turns by, then the other.
         * @param output    The same shape as @p query, and none of the inputs.
         */
        void forward( ITensor& query, ITensor& key, const ITensor& value, const ITensor& positions, ITensor& output ) const
        {
            const dim_t patches = positions.size() / 2;
            const dim_t elements = patches * config_.getModelDim();

            if ( patches == 0 || positions.size() % 2 != 0 || positions.getDataType() != TensorDataType::INT32 )
                throw std::invalid_argument( "CudaVisionAttentionOp: positions must be INT32, two for each patch" );

            for ( const ITensor* tensor : { static_cast<const ITensor*>( &query ), static_cast<const ITensor*>( &key ), &value,
                      static_cast<const ITensor*>( &output ) } )
            {
                if ( tensor->size() != elements || tensor->getDataType() != TPrecision )
                {
                    throw std::invalid_argument( std::format(
                        "CudaVisionAttentionOp: {} patches need tensors of {} BF16 values, and one holds {}",
                        patches, elements, tensor->size() ) );
                }
            }

            const int count = narrowToKernelIndex( patches );
            const int heads = narrowToKernelIndex( config_.getNumHeads() );
            const bool whole_head = config_.getRotaryLayout() == VisionRotaryLayout::WholeHead;
            const auto* at = static_cast<const int*>( positions.rawData() );
            auto* q = static_cast<__nv_bfloat16*>( query.rawData() );
            auto* k = static_cast<__nv_bfloat16*>( key.rawData() );
            cudaStream_t stream = context_->getStream();

            cuda_vision_rope_bf16( q, at, count, heads, whole_head, config_.getRoPETheta(), stream );
            cuda_vision_rope_bf16( k, at, count, heads, whole_head, config_.getRoPETheta(), stream );
            cuda_vision_attention_bf16( q, k, static_cast<const __nv_bfloat16*>( value.rawData() ),
                static_cast<__nv_bfloat16*>( output.rawData() ), count, heads, config_.getAttentionScale(), stream );
        }

        OperationType getOperationType() const override
        {
            return OperationType::VisionAttentionOp;
        }

        std::string getName() const override
        {
            return "Cuda::VisionAttentionOp";
        }

    private:

        CudaExecutionContext* context_{ nullptr };
        VisionAttentionConfig config_;
    };
}
