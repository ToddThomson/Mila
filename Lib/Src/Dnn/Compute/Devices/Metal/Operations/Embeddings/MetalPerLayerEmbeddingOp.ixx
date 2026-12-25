/**
 * @file MetalPerLayerEmbeddingOp.ixx
 * @brief The per-layer embedding's elementwise steps on Metal.
 *
 * The n-gram embedding, the projections, the grouped norms and the convolution are PerLayerEmbedding's children; this holds only
 * what lies between them.
 */

export module Compute.MetalPerLayerEmbeddingOp;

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
import Dnn.Components.PerLayerEmbeddingConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::Embedding
{
    /**
     * @brief The two steps of a per-layer embedding over n streams of width H.
     *
     *   gate:     G[i, h] = sigmoid( signed_sqrt( < K_i, Q_i > / sqrt(H) ) ) * V[h]     [rows, n * H]
     *   combine:  S'      = S + ( G + silu( C ) )                                      [rows, n * H]
     *
     * K is the normalized key projection, Q the normalized stream, V the value projection and C the convolution of the
     * normalized G.
     */
    export template<TensorDataType TPrecision>
    class MetalPerLayerEmbeddingOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:

        MetalPerLayerEmbeddingOp( IExecutionContext* context, const PerLayerEmbeddingConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalPerLayerEmbeddingOp" ) ),
              gate_( pipelineOf( "gate" ) ),
              combine_( pipelineOf( "combine" ) )
        {
            config.validate();

            streams_ = config.getStreams();
            model_dim_ = config.getModelDim();
        }

        void gate( const ITensor& key, const ITensor& query, const ITensor& value, ITensor& gated ) const
        {
            const dim_t rows = query.size() / ( streams_ * model_dim_ );

            if ( query.size() != rows * streams_ * model_dim_ || key.size() != query.size() || gated.size() != query.size()
                || value.size() != rows * model_dim_ )
            {
                throw std::invalid_argument( "MetalPerLayerEmbeddingOp::gate: key, query and gated must be [rows, n * H], value [rows, H]" );
            }

            if ( rows == 0 )
            {
                return;
            }

            const Shape shape{ static_cast<std::uint32_t>( narrowToKernelIndex( streams_ ) ), static_cast<std::uint32_t>( narrowToKernelIndex( model_dim_ ) ),
                std::sqrt( static_cast<float>( model_dim_ ) ) };
            const std::array<const void*, 4> buffers{ key.rawData(), query.rawData(), value.rawData(), gated.rawData() };

            context_->dispatchThreadgroups(
                gate_, buffers, std::as_bytes( std::span( &shape, 1 ) ), static_cast<std::size_t>( narrowToKernelIndex( rows * streams_ ) ), 1 );
        }

        void combine( const ITensor& stream, const ITensor& gated, const ITensor& convolved, ITensor& output ) const
        {
            if ( gated.size() != stream.size() || convolved.size() != stream.size() || output.size() != stream.size() )
            {
                throw std::invalid_argument( "MetalPerLayerEmbeddingOp::combine: every operand must be the stream's size" );
            }

            if ( stream.size() == 0 )
            {
                return;
            }

            const std::array<const void*, 4> buffers{ stream.rawData(), gated.rawData(), convolved.rawData(), output.rawData() };

            context_->dispatch( combine_, buffers, {}, static_cast<std::size_t>( narrowToKernelIndex( stream.size() ) ) );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::PerLayerEmbeddingOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.PerLayerEmbedding";
        }

    private:

        // The kernel's PerLayerEmbeddingShape.
        struct Shape
        {
            std::uint32_t streams;
            std::uint32_t model_dim;
            float sqrt_model_dim;
        };

        MetalPipeline pipelineOf( std::string_view step ) const
        {
            return context_->device().kernels().pipeline( std::format( "per_layer_embedding_{}_{}", step, MetalTensorDataTypeMap<TPrecision>::kernel_type ) );
        }

        MetalExecutionContext* context_;
        MetalPipeline gate_;
        MetalPipeline combine_;

        dim_t streams_{ 0 };
        dim_t model_dim_{ 0 };
    };
}
