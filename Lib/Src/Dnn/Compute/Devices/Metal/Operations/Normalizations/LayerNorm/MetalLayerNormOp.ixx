/**
 * @file MetalLayerNormOp.ixx
 * @brief Layer normalization on Metal, over the innermost axis.
 */

export module Compute.MetalLayerNormOp;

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
import Dnn.Components.LayerNormConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::LayerNorm
{
    /**
     * @brief output = ( input - mean ) * rstd * weight + bias, with the mean and rstd taken over each row.
     *
     * Forward only and over the innermost axis only, which is what Gemma 4's image embedder runs. Both limits are refused at build.
     */
    export template<TensorDataType TPrecision>
    class MetalLayerNormOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:

        MetalLayerNormOp( IExecutionContext* context, const LayerNormConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalLayerNormOp" ) ),
              config_( config ),
              pipeline_( context_->device().kernels().pipeline(
                  std::format( "layer_norm_{}", MetalTensorDataTypeMap<TPrecision>::kernel_type ) ) )
        {
            config_.validate();
        }

        void setParameters( ITensor* weight, ITensor* bias ) override
        {
            weight_ = weight;
            bias_ = bias;
        }

        /// @throws std::invalid_argument For training, or a norm over any axis but the innermost.
        void build( const BuildContext& build_context ) override
        {
            if ( weight_ == nullptr )
            {
                throw std::runtime_error( "MetalLayerNormOp::build - setParameters() must be called before build()" );
            }

            if ( config_.hasBias() && bias_ == nullptr )
            {
                throw std::runtime_error( "MetalLayerNormOp::build - bias expected by config but not bound" );
            }

            if ( build_context.isTrainingMode() )
            {
                throw std::invalid_argument( "MetalLayerNormOp::build - layer normalization has no backward pass on Metal" );
            }

            const shape_t& shape = build_context.inputShape();
            const bool innermost = config_.getAxis().has_value()
                ? config_.getAxis().value() == -1 || config_.getAxis().value() == static_cast<std::int64_t>( shape.size() ) - 1
                : config_.getNormalizedShape().size() == 1;

            if ( !innermost )
            {
                throw std::invalid_argument( "MetalLayerNormOp::build - only the innermost axis can be normalized on Metal" );
            }

            width_ = shape.back();

            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        void forward( const ITensor& input, ITensor& output ) const
        {
            const LayerNormShape shape{
                static_cast<std::uint32_t>( narrowToKernelIndex( width_ ) ), bias_ != nullptr ? 1u : 0u, config_.getEpsilon() };

            const std::array<const void*, 4> buffers{
                input.rawData(), weight_->rawData(), bias_ != nullptr ? bias_->rawData() : weight_->rawData(), output.rawData() };

            context_->dispatchThreadgroups( pipeline_, buffers, std::as_bytes( std::span( &shape, 1 ) ),
                static_cast<std::size_t>( narrowToKernelIndex( input.size() / width_ ) ), 1 );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::LayerNormOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.LayerNorm";
        }

    private:

        // The kernel's LayerNormShape, field for field.
        struct LayerNormShape
        {
            std::uint32_t elements;
            std::uint32_t has_bias;
            float epsilon;
        };

        MetalExecutionContext* context_;
        LayerNormConfig config_;
        MetalPipeline pipeline_;
        ITensor* weight_{ nullptr };
        ITensor* bias_{ nullptr };
        dim_t width_{ 0 };
    };
}
