/**
 * @file CudaSharedExpertGateOp.ixx
 * @brief CUDA shared-expert gate: the routed output plus the shared expert's, scaled by a learned per-token gate.
 */

module;
#include "Kernels/SharedExpertGate.cuh"
#include <cuda_bf16.h>

export module Compute.CudaSharedExpertGateOp;

import std;
import Dnn.Components.SharedExpertGateConfig;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.Component;
import Compute.OperationBase;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.OperationType;
import Compute.CudaTensorDataType;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @brief output = routed + sigmoid( input . weight ) * shared, one gate per row (Qwen 4's shared expert).
     *
     * One launch: the dot product, the sigmoid and the gated sum are fused, the gate held in float.
     */
    export template<TensorDataType TPrecision>
    class CudaSharedExpertGateOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using OperationBaseType = Operation<DeviceType::Cuda, TPrecision>;
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;

        CudaSharedExpertGateOp( IExecutionContext* context, const SharedExpertGateConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaSharedExpertGateOp" ) ),
              config_( config )
        {
            config_.validate();
        }

        /**
         * @brief Bind the gate's weight [1, hidden_size]. There is no bias.
         */
        void setParameters( ITensor* weight, ITensor* bias ) override
        {
            if ( bias != nullptr )
            {
                throw std::invalid_argument( "CudaSharedExpertGateOp: the gate has no bias" );
            }

            weight_ = weight;
        }

        void build( const BuildContext& build_context ) override
        {
            OperationBaseType::build( build_context );
        }

        /**
         * @param input  [..., hidden_size], the token the feed-forward read.
         * @param routed [..., hidden_size], the routed experts' combined output.
         * @param shared [..., hidden_size], the shared expert's output.
         * @param output [..., hidden_size], written; may be @p routed, never @p input.
         */
        void forward( const ITensor& input, const ITensor& routed, const ITensor& shared, ITensor& output ) const
        {
            const dim_t hidden_size = config_.getHiddenSize();

            if ( weight_ == nullptr )
            {
                throw std::logic_error( "CudaSharedExpertGateOp::forward: the weight was never bound" );
            }

            if ( weight_->size() != hidden_size )
            {
                throw std::invalid_argument( std::format(
                    "CudaSharedExpertGateOp::forward: the weight has {} elements, expected {}", weight_->size(), hidden_size ) );
            }

            if ( input.size() % hidden_size != 0 )
            {
                throw std::invalid_argument( std::format(
                    "CudaSharedExpertGateOp::forward: {} inputs is not a whole number of {}-wide rows", input.size(), hidden_size ) );
            }

            if ( routed.size() != input.size() || shared.size() != input.size() || output.size() != input.size() )
            {
                throw std::invalid_argument( "CudaSharedExpertGateOp::forward: input, routed, shared and output must be the same size" );
            }

            if ( output.rawData() == input.rawData() )
            {
                throw std::invalid_argument( "CudaSharedExpertGateOp::forward: the output may not be the input" );
            }

            const dim_t rows = input.size() / hidden_size;

            cuda_shared_expert_gate(
                static_cast<NativeType*>( output.rawData() ),
                static_cast<const NativeType*>( input.rawData() ),
                static_cast<const NativeType*>( weight_->rawData() ),
                static_cast<const NativeType*>( routed.rawData() ),
                static_cast<const NativeType*>( shared.rawData() ),
                narrowToKernelIndex( rows ), narrowToKernelIndex( hidden_size ), context_->getStream() );
        }

        OperationType getOperationType() const override
        {
            return OperationType::SharedExpertGateOp;
        }

        std::string getName() const override
        {
            return "Cuda::SharedExpertGateOp";
        }

    private:
        CudaExecutionContext* context_{ nullptr };
        SharedExpertGateConfig config_;
        ITensor* weight_{ nullptr };
    };
}
