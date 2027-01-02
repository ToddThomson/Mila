/**
 * @file CudaQsaIndexerOp.ixx
 * @brief CUDA implementation of Qwen sparse attention's indexer past its projection and query norm, FP32 and BF16.
 *
 * The projection and the query norm are QsaIndexer's children; this rotates the queries, keeps the compressed-key
 * cache and selects each query's tokens.
 */

module;
#include "Kernels/QsaIndexer.cuh"
#include <cuda_bf16.h>

export module Compute.CudaQsaIndexerOp;

import std;
import Dnn.Components.QsaIndexerConfig;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.Component;
import Compute.OperationBase;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.OperationType;
import Compute.CudaTensorDataType;
import Compute.KvCachePlanes;
import Compute.CudaKvCacheCopy;

namespace Mila::Dnn::Compute::Cuda::Qsa
{
    /**
     * @brief The indexer's steps after its query norm (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.3).
     *
     *   rotateQueries:  q_h = RoPE( q_h ), in place                                     [B, T, heads, head_dim]
     *   compress:       kc[b] = RoPE_at(4b)( RmsNorm_k( mean( k_raw of block b ) ) )    each block completing
     *   select:         each query's top blocks and tail, as token positions             [B, T, selection_width]
     *
     * In decode the position is read from the execution context's device copy, so a recorded step replays at every
     * position: the block that completes, the blocks scored and the tail all follow it.
     */
    export template<TensorDataType TPrecision>
    class CudaQsaIndexerOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;
        using ConfigType = QsaIndexerConfig;

        /// Whether it turns a row by the position the context holds for it (IExecutionContext::setRotaryPositions).
        static constexpr bool kReadsRotaryPositions = true;

        CudaQsaIndexerOp( IExecutionContext* context, const QsaIndexerConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaQsaIndexerOp" ) ), config_( config )
        {
            config_.validate();

            angles_ = Rope::makeRopeAngleParameters( narrowToKernelIndex( config_.getHeadDim() ),
                narrowToKernelIndex( config_.getRotaryDim() ), 1, config_.getRoPETheta(), 1.0f, 1.0f, 1.0f, 0 );
        }

        /// Rotate @p query [B, T, heads, head_dim] in place, token t at position + t.
        void rotateQueries( ITensor& query, dim_t batch, dim_t tokens, dim_t position, bool is_decode ) const
        {
            requireSize( query, batch * tokens * config_.getNumHeads() * config_.getHeadDim(), "rotateQueries", "query" );

            const auto shape = shapeOf( batch, tokens );

            if constexpr ( TPrecision == TensorDataType::FP32 )
                cuda_qsa_rope_queries_fp32( data( query ), angles_, shape, positionOf( position, is_decode ), context_->getStream() );
            else
                cuda_qsa_rope_queries_bf16( data( query ), angles_, shape, positionOf( position, is_decode ), context_->getStream() );
        }

        /**
         * @brief Add the compressed key of every block completing in this call to @p cache, then keep the raw keys of
         * the block left open in @p open_block.
         *
         * @param cache       [B, max_blocks, head_dim].
         * @param open_block  [B, compress_ratio, head_dim], the raw keys of the block not yet complete.
         * @param keys        [B, T, head_dim], the call's raw keys: no norm, no rotation.
         * @param norm_weight [head_dim], the key norm's weight.
         * @param store_open_block False leaves @p open_block as it was, for tokens that may yet be rejected; the ones
         *        that stay are stored by storeOpenBlock().
         */
        void compress( ITensor& cache, ITensor& open_block, const ITensor& keys, const ITensor& norm_weight,
            dim_t batch, dim_t tokens, dim_t position, bool is_decode, bool store_open_block = true ) const
        {
            const dim_t d = config_.getHeadDim();

            requireSize( cache, batch * config_.getMaxBlocks() * d, "compress", "cache" );
            requireSize( open_block, batch * config_.getCompressRatio() * d, "compress", "open_block" );
            requireSize( keys, batch * tokens * d, "compress", "keys" );
            requireSize( norm_weight, d, "compress", "norm_weight" );

            const auto shape = shapeOf( batch, tokens );
            const auto at = positionOf( position, is_decode );
            cudaStream_t stream = context_->getStream();

            if constexpr ( TPrecision == TensorDataType::FP32 )
            {
                cuda_qsa_compress_fp32( data( cache ), data( open_block ), data( keys ), data( norm_weight ), angles_, shape, at, stream );
            }
            else
            {
                cuda_qsa_compress_bf16( data( cache ), data( open_block ), data( keys ), data( norm_weight ), angles_, shape, at, stream );
            }

            if ( store_open_block )
                storeOpenBlockAt( open_block, keys, shape, at );
        }

        /// Keep the raw keys of the block left open after @p tokens tokens from @p position, a position the host knows.
        void storeOpenBlock( ITensor& open_block, const ITensor& keys, dim_t batch, dim_t tokens, dim_t position ) const
        {
            const dim_t d = config_.getHeadDim();

            requireSize( open_block, batch * config_.getCompressRatio() * d, "storeOpenBlock", "open_block" );
            requireSize( keys, batch * tokens * d, "storeOpenBlock", "keys" );

            storeOpenBlockAt( open_block, keys, shapeOf( batch, tokens ), positionOf( position, false ) );
        }

        /**
         * @brief Each query's selected token positions into @p selected [B, T, selection_width].
         *
         * @param query  [B, T, heads, head_dim], rotated.
         * @param cache  [B, max_blocks, head_dim], holding every block the call's queries see.
         * @param scores FP32 scratch of at least B * max_blocks elements. A prefill whose queries see more blocks than
         *               one pass of it holds is scored a run of queries at a time.
         */
        void select( ITensor& selected, const ITensor& query, const ITensor& cache, ITensor& scores,
            dim_t batch, dim_t tokens, dim_t position, bool is_decode ) const
        {
            const dim_t max_blocks = config_.getMaxBlocks();

            requireSize( selected, batch * tokens * config_.getSelectionWidth(), "select", "selected" );
            requireSize( query, batch * tokens * config_.getNumHeads() * config_.getHeadDim(), "select", "query" );

            if ( scores.getDataType() != TensorDataType::FP32 || scores.size() < batch * max_blocks )
            {
                throw std::runtime_error( "CudaQsaIndexerOp::select - scores must be FP32 and hold B * max_blocks" );
            }

            const auto shape = shapeOf( batch, tokens );
            const auto at = positionOf( position, is_decode );
            cudaStream_t stream = context_->getStream();
            auto* selected_data = static_cast<int*>( selected.rawData() );
            auto* score_data = static_cast<float*>( scores.rawData() );

            // A recorded decode step scores up to the cache's capacity, and each query reads from the device how many
            // blocks it sees. A prefill knows on the host how many its last query sees.
            const dim_t stride = is_decode ? max_blocks : ( position + tokens ) / config_.getCompressRatio();

            if ( !is_decode && stride <= config_.getBlockBudget() )
            {
                cuda_qsa_select( selected_data, score_data, shape, at, 0, narrowToKernelIndex( tokens ), 1, stream );

                return;
            }

            if ( stride > max_blocks )
            {
                throw std::runtime_error( std::format(
                    "CudaQsaIndexerOp::select - {} tokens exceed the cache's {}", position + tokens, config_.getMaxSequenceLength() ) );
            }

            const dim_t run = std::clamp<dim_t>( scores.size() / ( batch * stride ), 1, tokens );

            for ( dim_t begin = 0; begin < tokens; begin += run )
            {
                const dim_t rows = std::min( run, tokens - begin );

                score( score_data, query, cache, shape, at, begin, rows, stride, stream );
                cuda_qsa_select( selected_data, score_data, shape, at, narrowToKernelIndex( begin ),
                    narrowToKernelIndex( rows ), narrowToKernelIndex( stride ), stream );
            }
        }

        /**
         * @brief The bytes a saved state of @p cached_length positions takes: the compressed key of every complete
         *        block, then the raw keys of the open block's filled rows, for each sequence.
         */
        [[nodiscard]] std::size_t stateBytes( dim_t batch, dim_t cached_length ) const
        {
            const auto [ cache_planes, open_planes ] = statePlanes( nullptr, nullptr, batch );
            const auto [ blocks, open_rows ] = stateRows( cached_length );

            return kvCacheStateBytes( std::span( &cache_planes, 1 ), blocks )
                + kvCacheStateBytes( std::span( &open_planes, 1 ), open_rows );
        }

        /// Copy the state of @p cached_length positions to host memory after the work on the stream; complete when the
        /// stream synchronizes.
        void copyStateOut( const ITensor& cache, const ITensor& open_block, dim_t batch, dim_t cached_length,
            std::span<std::byte> destination ) const
        {
            requireStateTensors( cache, open_block, batch, "copyStateOut" );
            requireKvCacheStateBytes( destination.size(), stateBytes( batch, cached_length ) );

            const auto [ cache_planes, open_planes ] = statePlanes( const_cast<void*>( cache.rawData() ),
                const_cast<void*>( open_block.rawData() ), batch );
            const auto [ blocks, open_rows ] = stateRows( cached_length );
            const std::size_t cache_bytes = kvCacheStateBytes( std::span( &cache_planes, 1 ), blocks );

            enqueueKvCacheRowsToHost( std::span( &cache_planes, 1 ), blocks, destination.first( cache_bytes ), context_->getStream() );
            enqueueKvCacheRowsToHost( std::span( &open_planes, 1 ), open_rows, destination.subspan( cache_bytes ), context_->getStream() );
        }

        /// Put back a state copyStateOut took, before the work that follows on the stream.
        void copyStateIn( ITensor& cache, ITensor& open_block, dim_t batch, dim_t cached_length,
            std::span<const std::byte> source ) const
        {
            requireStateTensors( cache, open_block, batch, "copyStateIn" );
            requireKvCacheStateBytes( source.size(), stateBytes( batch, cached_length ) );

            const auto [ cache_planes, open_planes ] = statePlanes( cache.rawData(), open_block.rawData(), batch );
            const auto [ blocks, open_rows ] = stateRows( cached_length );
            const std::size_t cache_bytes = kvCacheStateBytes( std::span( &cache_planes, 1 ), blocks );

            enqueueKvCacheRowsFromHost( std::span( &cache_planes, 1 ), blocks, source.first( cache_bytes ), context_->getStream() );
            enqueueKvCacheRowsFromHost( std::span( &open_planes, 1 ), open_rows, source.subspan( cache_bytes ), context_->getStream() );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Cuda, TPrecision>::build( build_context );
        }

        OperationType getOperationType() const override
        {
            return OperationType::QsaIndexerOp;
        }

        std::string getName() const override
        {
            return "Cuda::QsaIndexerOp";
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

        static void requireSize( const ITensor& tensor, dim_t expected, const char* caller, const char* operand )
        {
            if ( tensor.size() != expected )
            {
                throw std::runtime_error( std::format( "CudaQsaIndexerOp::{} - {} holds {} elements, expected {}",
                    caller, operand, tensor.size(), expected ) );
            }
        }

        void storeOpenBlockAt( ITensor& open_block, const ITensor& keys, const QsaIndexerShape& shape, QsaPosition at ) const
        {
            if constexpr ( TPrecision == TensorDataType::FP32 )
                cuda_qsa_store_open_block_fp32( data( open_block ), data( keys ), shape, at, context_->getStream() );
            else
                cuda_qsa_store_open_block_bf16( data( open_block ), data( keys ), shape, at, context_->getStream() );
        }

        void score( float* scores, const ITensor& query, const ITensor& cache, const QsaIndexerShape& shape,
            QsaPosition at, dim_t begin, dim_t rows, dim_t stride, cudaStream_t stream ) const
        {
            if constexpr ( TPrecision == TensorDataType::FP32 )
                cuda_qsa_score_fp32( scores, data( query ), data( cache ), shape, at, narrowToKernelIndex( begin ),
                    narrowToKernelIndex( rows ), narrowToKernelIndex( stride ), narrowToKernelIndex( stride ), stream );
            else
                cuda_qsa_score_bf16( scores, data( query ), data( cache ), shape, at, narrowToKernelIndex( begin ),
                    narrowToKernelIndex( rows ), narrowToKernelIndex( stride ), narrowToKernelIndex( stride ), stream );
        }

        /// The cache as B planes of max_blocks rows, the open block as B planes of compress_ratio rows.
        std::pair<KvCachePlanes, KvCachePlanes> statePlanes( void* cache, void* open_block, dim_t batch ) const
        {
            const std::size_t row_bytes = static_cast<std::size_t>( config_.getHeadDim() ) * sizeof( NativeType );
            const auto planes = static_cast<std::size_t>( batch );

            return {
                KvCachePlanes{ cache, planes, static_cast<std::size_t>( config_.getMaxBlocks() ), row_bytes },
                KvCachePlanes{ open_block, planes, static_cast<std::size_t>( config_.getCompressRatio() ), row_bytes } };
        }

        /// Complete blocks, and the open block's rows filled, at @p cached_length positions; the open block is indexed
        /// by position modulo the ratio.
        std::pair<std::size_t, std::size_t> stateRows( dim_t cached_length ) const
        {
            if ( cached_length < 0 || cached_length > config_.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format(
                    "CudaQsaIndexerOp: a state of {} positions, where the cache holds 0 to {}", cached_length,
                    config_.getMaxSequenceLength() ) );
            }

            const dim_t ratio = config_.getCompressRatio();

            return { static_cast<std::size_t>( cached_length / ratio ), static_cast<std::size_t>( cached_length % ratio ) };
        }

        void requireStateTensors( const ITensor& cache, const ITensor& open_block, dim_t batch, const char* caller ) const
        {
            const dim_t d = config_.getHeadDim();

            requireSize( cache, batch * config_.getMaxBlocks() * d, caller, "cache" );
            requireSize( open_block, batch * config_.getCompressRatio() * d, caller, "open_block" );
        }

        QsaIndexerShape shapeOf( dim_t batch, dim_t tokens ) const
        {
            return QsaIndexerShape{
                narrowToKernelIndex( batch ),
                narrowToKernelIndex( tokens ),
                narrowToKernelIndex( config_.getNumHeads() ),
                narrowToKernelIndex( config_.getHeadDim() ),
                narrowToKernelIndex( config_.getCompressRatio() ),
                narrowToKernelIndex( config_.getBlockBudget() ),
                narrowToKernelIndex( config_.getSelectionWidth() ),
                narrowToKernelIndex( config_.getMaxBlocks() ),
                narrowToKernelIndex( config_.getRotaryDim() ),
                config_.getEpsilon() };
        }

        QsaPosition positionOf( dim_t position, bool is_decode ) const
        {
            return QsaPosition{ narrowToKernelIndex( position ), is_decode ? context_->getDecodePosition() : nullptr,
                context_->getRotaryPositions() };
        }

        CudaExecutionContext* context_{ nullptr };
        QsaIndexerConfig config_;
        Rope::RopeAngleParameters angles_{};
    };
}
