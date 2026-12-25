/**
 * @file MetalSharedExpertGateOp.ixx
 * @brief Metal shared-expert gate: the routed output plus the shared expert's, scaled by a learned per-token gate.
 */

export module Compute.MetalSharedExpertGateOp;

import std;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.IExecutionContext;
import Compute.MetalExecutionContext;
import Compute.MetalKernelLibrary;
import Compute.MetalTensorDataTypeMap;
import Compute.OperationBase;
import Compute.OperationType;
import Dnn.Component;
import Dnn.Components.SharedExpertGateConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::Moe
{
    /// output = routed + sigmoid( input . weight ) * shared, one gate per row (Qwen 4's shared expert), in one launch.
    export template<TensorDataType TPrecision>
    class MetalSharedExpertGateOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:

        MetalSharedExpertGateOp( IExecutionContext* context, const SharedExpertGateConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalSharedExpertGateOp" ) ),
              config_( config ),
              pipeline_( context_->device().kernels().pipeline( std::format( "shared_expert_gate_{}", MetalTensorDataTypeMap<TPrecision>::kernel_type ) ) )
        {
            config_.validate();
        }

        /// Bind the gate's weight [1, hidden_size]. @throws std::invalid_argument For a bias: the gate has none.
        void setParameters( ITensor* weight, ITensor* bias ) override
        {
            if ( bias != nullptr )
            {
                throw std::invalid_argument( "MetalSharedExpertGateOp: the gate has no bias" );
            }

            weight_ = weight;
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        /**
         * @param input  [..., hidden_size], the token the feed-forward read.
         * @param routed [..., hidden_size], the routed experts' combined output.
         * @param shared [..., hidden_size], the shared expert's output.
         * @param output [..., hidden_size], written; may be @p routed, never @p input.
         * @throws std::logic_error When the weight was never bound.
         * @throws std::invalid_argument When the tensors do not match, or the output is the input.
         */
        void forward( const ITensor& input, const ITensor& routed, const ITensor& shared, ITensor& output ) const
        {
            const dim_t hidden_size = config_.getHiddenSize();

            if ( weight_ == nullptr )
            {
                throw std::logic_error( "MetalSharedExpertGateOp::forward: the weight was never bound" );
            }

            if ( weight_->size() != hidden_size )
            {
                throw std::invalid_argument( std::format(
                    "MetalSharedExpertGateOp::forward: the weight has {} elements, expected {}", weight_->size(), hidden_size ) );
            }

            if ( input.size() % hidden_size != 0 )
            {
                throw std::invalid_argument( std::format(
                    "MetalSharedExpertGateOp::forward: {} inputs is not a whole number of {}-wide rows", input.size(), hidden_size ) );
            }

            if ( routed.size() != input.size() || shared.size() != input.size() || output.size() != input.size() )
            {
                throw std::invalid_argument( "MetalSharedExpertGateOp::forward: input, routed, shared and output must be the same size" );
            }

            if ( static_cast<const ITensor&>( output ).rawData() == input.rawData() )
            {
                throw std::invalid_argument( "MetalSharedExpertGateOp::forward: the output may not be the input" );
            }

            const dim_t rows = input.size() / hidden_size;

            if ( rows == 0 )
            {
                return;
            }

            const std::uint32_t width = static_cast<std::uint32_t>( narrowToKernelIndex( hidden_size ) );
            const std::array<const void*, 5> buffers{ input.rawData(), static_cast<const ITensor*>( weight_ )->rawData(),
                routed.rawData(), shared.rawData(), static_cast<const ITensor&>( output ).rawData() };

            context_->dispatchThreadgroups(
                pipeline_, buffers, std::as_bytes( std::span( &width, 1 ) ), static_cast<std::size_t>( narrowToKernelIndex( rows ) ), 1 );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::SharedExpertGateOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.SharedExpertGate";
        }

    private:

        MetalExecutionContext* context_;
        SharedExpertGateConfig config_;
        MetalPipeline pipeline_;
        ITensor* weight_{ nullptr };
    };
}
