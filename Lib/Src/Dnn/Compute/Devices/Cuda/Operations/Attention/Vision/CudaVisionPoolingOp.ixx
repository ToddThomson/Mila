/**
 * @file CudaVisionPoolingOp.ixx
 * @brief The end of a vision tower on CUDA: each token the average of its patches, standardized in FP32.
 */

module;
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "Kernels/VisionPooling.cuh"

export module Compute.CudaVisionPoolingOp;

import std;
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
     * @brief Y = ( mean of a token's patches * gain - bias ) * scale. It keeps no state and needs no memory beside its tensors.
     */
    export template<TensorDataType TPrecision>
        requires ( TPrecision == TensorDataType::BF16 )
    class CudaVisionPoolingOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;

        /**
         * @param width The tower's width.
         * @param group Patches a token is averaged from.
         * @param gain  What the average is multiplied by before the bias is taken from it.
         */
        CudaVisionPoolingOp( IExecutionContext* context, dim_t width, dim_t group, float gain )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaVisionPoolingOp" ) )
            , width_( width ), group_( group ), gain_( gain )
        {
            if ( width < 1 || group < 1 )
            {
                throw std::invalid_argument( std::format(
                    "CudaVisionPoolingOp: a width of {} and {} patches a token must both be > 0", width, group ) );
            }
        }

        /**
         * @param input  [tokens * group, width], a token's patches in consecutive rows.
         * @param bias   [width].
         * @param scale  [width].
         * @param output [tokens, width], and not the input.
         */
        void forward( const ITensor& input, const ITensor& bias, const ITensor& scale, ITensor& output ) const
        {
            const dim_t tokens = output.size() / width_;

            if ( tokens == 0 || output.size() != tokens * width_ || input.size() != tokens * group_ * width_
                || bias.size() != width_ || scale.size() != width_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaVisionPoolingOp: {} values do not pool {} to a token into {}, at a width of {}",
                    input.size(), group_, output.size(), width_ ) );
            }

            for ( const ITensor* tensor : { &input, &bias, &scale, static_cast<const ITensor*>( &output ) } )
            {
                if ( tensor->getDataType() != TPrecision )
                    throw std::invalid_argument( "CudaVisionPoolingOp: every tensor must be BF16" );
            }

            cuda_vision_pooling_bf16( static_cast<const __nv_bfloat16*>( input.rawData() ),
                static_cast<const __nv_bfloat16*>( bias.rawData() ), static_cast<const __nv_bfloat16*>( scale.rawData() ),
                static_cast<__nv_bfloat16*>( output.rawData() ), narrowToKernelIndex( tokens ), narrowToKernelIndex( group_ ),
                narrowToKernelIndex( width_ ), gain_, context_->getStream() );
        }

        OperationType getOperationType() const override
        {
            return OperationType::VisionPoolingOp;
        }

        std::string getName() const override
        {
            return "Cuda::VisionPoolingOp";
        }

    private:

        CudaExecutionContext* context_{ nullptr };
        dim_t width_;
        dim_t group_;
        float gain_;
    };
}
