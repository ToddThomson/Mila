/**
 * @file CudaPerLayerEmbeddingOp.ixx
 * @brief CUDA implementation of the per-layer embedding's elementwise steps, FP32 and BF16.
 *
 * The n-gram embedding, the projections, the grouped norms and the convolution are PerLayerEmbedding's children;
 * this holds only what lies between them.
 */

module;
#include "Kernels/PerLayerEmbedding.cuh"
#include <cuda_bf16.h>

export module Compute.CudaPerLayerEmbeddingOp;

import std;
import Dnn.Components.PerLayerEmbeddingConfig;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.Component;
import Compute.OperationBase;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.OperationType;
import Compute.CudaTensorDataType;

namespace Mila::Dnn::Compute::Cuda::Embedding
{
    /**
     * @brief The two elementwise steps of a per-layer embedding over n streams of width H.
     *
     *   gate:     G[i, h] = sigmoid( signed_sqrt( < K_i, Q_i > / sqrt(H) ) ) * V[h]     [rows, n * H]
     *   combine:  S'      = S + ( G + silu( C ) )                                      [rows, n * H]
     *
     * K is the normalized key projection, Q the normalized stream, V the value projection and C the convolution of
     * the normalized G.
     */
    export template<TensorDataType TPrecision>
    class CudaPerLayerEmbeddingOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;
        using ConfigType = PerLayerEmbeddingConfig;

        CudaPerLayerEmbeddingOp( IExecutionContext* context, const PerLayerEmbeddingConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaPerLayerEmbeddingOp" ) ), config_( config )
        {
            config_.validate();

            streams_ = config_.getStreams();
            model_dim_ = config_.getModelDim();
        }

        void gate( const ITensor& key, const ITensor& query, const ITensor& value, ITensor& gated ) const
        {
            const dim_t rows = rowsOf( query, streams_ * model_dim_, "gate" );

            if ( key.size() != query.size() || gated.size() != query.size() || value.size() != rows * model_dim_ )
            {
                throw std::runtime_error( "CudaPerLayerEmbeddingOp::gate - key, query and gated must be [rows, n * H], value [rows, H]" );
            }

            cuda_per_layer_embedding_gate( data( gated ), data( key ), data( query ), data( value ),
                narrowToKernelIndex( rows ), narrowToKernelIndex( streams_ ), narrowToKernelIndex( model_dim_ ),
                context_->getStream() );
        }

        void combine( const ITensor& stream, const ITensor& gated, const ITensor& conv, ITensor& output ) const
        {
            if ( gated.size() != stream.size() || conv.size() != stream.size() || output.size() != stream.size() )
            {
                throw std::runtime_error( "CudaPerLayerEmbeddingOp::combine - every operand must be the stream's size" );
            }

            cuda_per_layer_embedding_combine( data( output ), data( stream ), data( gated ), data( conv ),
                narrowToKernelIndex( stream.size() ), context_->getStream() );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Cuda, TPrecision>::build( build_context );
        }

        OperationType getOperationType() const override
        {
            return OperationType::PerLayerEmbeddingOp;
        }

        std::string getName() const override
        {
            return "Cuda::PerLayerEmbeddingOp";
        }

    private:
        static NativeType* data( ITensor& tensor )
        {
            return static_cast<NativeType*>( tensor.rawData() );
        }

        static const NativeType* data( const ITensor& tensor )
        {
            return static_cast<const NativeType*>( tensor.rawData() );
        }

        static dim_t rowsOf( const ITensor& tensor, dim_t width, const char* caller )
        {
            if ( tensor.size() % width != 0 )
            {
                throw std::runtime_error( std::string( "CudaPerLayerEmbeddingOp::" ) + caller + " - input is not a whole number of rows" );
            }

            return tensor.size() / width;
        }

        CudaExecutionContext* context_{ nullptr };
        PerLayerEmbeddingConfig config_;

        dim_t streams_{ 0 };
        dim_t model_dim_{ 0 };
    };
}
