/**
 * @file MetalGatedResidualOp.ixx
 * @brief The gated residual's elementwise steps on Metal.
 *
 * The projections and the grouped norm are GatedResidual's children; this holds only what lies between them.
 */

export module Compute.MetalGatedResidualOp;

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
import Dnn.Components.GatedResidualConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::Residual
{
    /**
     * @brief The four elementwise steps of a gated residual over n streams of width H.
     *
     *   activateDown:      a = silu( down / n )                              [rows, rank]
     *   mix:               x[h] = mean_i( sigmoid( up[i, h] ) * N[i, h] )    [rows, H]
     *   injectionWeights:  g[i] = 2 * sigmoid( inject[i] / n )               [rows, n]
     *   inject:            S'[i, h] = S[i, h] + g[i] * y[h]                  [rows, n * H]
     *
     * N is the grouped-normalized stream and S the stream as it entered; the update adds to S, not to N.
     */
    export template<TensorDataType TPrecision>
    class MetalGatedResidualOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:

        MetalGatedResidualOp( IExecutionContext* context, const GatedResidualConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalGatedResidualOp" ) ),
              activate_down_( pipelineOf( "activate_down" ) ),
              mix_( pipelineOf( "mix" ) ),
              injection_weights_( pipelineOf( "injection_weights" ) ),
              inject_( pipelineOf( "inject" ) )
        {
            config.validate();

            streams_ = config.getStreams();
            model_dim_ = config.getModelDim();

            shape_ = { static_cast<std::uint32_t>( narrowToKernelIndex( streams_ ) ), static_cast<std::uint32_t>( narrowToKernelIndex( model_dim_ ) ),
                1.0f / static_cast<float>( streams_ ) };
        }

        void activateDown( const ITensor& down, ITensor& output ) const
        {
            requireSize( output, down.size(), "activateDown" );
            encode( activate_down_, std::array<const void*, 2>{ down.rawData(), output.rawData() }, down.size() );
        }

        void mix( const ITensor& normed, const ITensor& up, ITensor& mixed ) const
        {
            const dim_t rows = rowsOf( normed, "mix" );

            requireSize( up, normed.size(), "mix" );
            requireSize( mixed, rows * model_dim_, "mix" );

            // The kernel's index into the streams is wider than the count of threads.
            ( void )narrowToKernelIndex( normed.size() );
            encode( mix_, std::array<const void*, 3>{ normed.rawData(), up.rawData(), mixed.rawData() }, mixed.size() );
        }

        void injectionWeights( const ITensor& inject, ITensor& weights ) const
        {
            requireSize( weights, inject.size(), "injectionWeights" );
            encode( injection_weights_, std::array<const void*, 2>{ inject.rawData(), weights.rawData() }, inject.size() );
        }

        void inject( const ITensor& stream, const ITensor& weights, const ITensor& sublayer_output, ITensor& output ) const
        {
            const dim_t rows = rowsOf( stream, "inject" );

            requireSize( weights, rows * streams_, "inject" );
            requireSize( sublayer_output, rows * model_dim_, "inject" );
            requireSize( output, stream.size(), "inject" );

            encode( inject_, std::array<const void*, 4>{ stream.rawData(), weights.rawData(), sublayer_output.rawData(), output.rawData() },
                stream.size() );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::GatedResidualOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.GatedResidual";
        }

    private:

        // The kernels' GatedResidualShape.
        struct Shape
        {
            std::uint32_t streams;
            std::uint32_t model_dim;
            float inverse_streams;
        };

        MetalPipeline pipelineOf( std::string_view step ) const
        {
            return context_->device().kernels().pipeline( std::format( "gated_residual_{}_{}", step, MetalTensorDataTypeMap<TPrecision>::kernel_type ) );
        }

        void encode( const MetalPipeline& pipeline, std::span<const void* const> buffers, dim_t elements ) const
        {
            if ( elements > 0 )
            {
                context_->dispatch( pipeline, buffers, std::as_bytes( std::span( &shape_, 1 ) ), static_cast<std::size_t>( narrowToKernelIndex( elements ) ) );
            }
        }

        [[nodiscard]] dim_t rowsOf( const ITensor& stream, std::string_view caller ) const
        {
            const dim_t width = streams_ * model_dim_;

            if ( stream.size() % width != 0 )
            {
                throw std::invalid_argument( std::format(
                    "MetalGatedResidualOp::{}: {} elements is not a whole number of {}-wide rows", caller, stream.size(), width ) );
            }

            return stream.size() / width;
        }

        static void requireSize( const ITensor& tensor, dim_t expected, std::string_view caller )
        {
            if ( tensor.size() != expected )
            {
                throw std::invalid_argument( std::format(
                    "MetalGatedResidualOp::{}: a tensor has {} elements, expected {}", caller, tensor.size(), expected ) );
            }
        }

        MetalExecutionContext* context_;
        MetalPipeline activate_down_;
        MetalPipeline mix_;
        MetalPipeline injection_weights_;
        MetalPipeline inject_;

        dim_t streams_{ 0 };
        dim_t model_dim_{ 0 };
        Shape shape_{};
    };
}
