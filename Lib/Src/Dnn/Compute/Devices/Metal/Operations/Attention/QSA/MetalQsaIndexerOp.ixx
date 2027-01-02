/**
 * @file MetalQsaIndexerOp.ixx
 * @brief Metal implementation of Qwen sparse attention's indexer past its projection and query norm.
 */

export module Compute.MetalQsaIndexerOp;

import std;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.IExecutionContext;
import Compute.KvCachePlanes;
import Compute.MetalExecutionContext;
import Compute.MetalKernelLibrary;
import Compute.MetalKernelLimits;
import Compute.MetalTensorDataTypeMap;
import Compute.OperationBase;
import Compute.OperationType;
import Dnn.Component;
import Dnn.Components.QsaIndexerConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::Qsa
{
    /**
     * @brief The indexer's steps after its query norm (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.3), as `CudaQsaIndexerOp` has them.
     *
     *   rotateQueries:  q_h = RoPE( q_h ), in place                                     [B, T, heads, head_dim]
     *   compress:       kc[b] = RoPE_at(4b)( RmsNorm_k( mean( k_raw of block b ) ) )    each block completing
     *   select:         each query's top blocks and tail, as token positions             [B, T, selection_width]
     *
     * A decode step reads its position from the execution context, so its work is a pure function of device memory.
     *
     * @tparam TPrecision FP16 or BF16.
     */
    export template<TensorDataType TPrecision>
    class MetalQsaIndexerOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:
        using ConfigType = QsaIndexerConfig;

        /// Whether it turns a row by the position the context holds for it (IExecutionContext::setRotaryPositions).
        static constexpr bool kReadsRotaryPositions = false;

        MetalQsaIndexerOp( IExecutionContext* context, const QsaIndexerConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalQsaIndexerOp" ) ), config_( config )
        {
            config_.validate();

            MetalKernelLibrary& kernels = context_->device().kernels();

            const auto pair = [&]( std::string_view family )
            {
                const std::string_view type = MetalTensorDataTypeMap<TPrecision>::kernel_type;

                return Kernels{ kernels.pipeline( std::format( "{}_prefill_{}", family, type ) ),
                    kernels.pipeline( std::format( "{}_decode_{}", family, type ) ) };
            };

            rotate_ = pair( "qsa_rotate" );
            compress_ = pair( "qsa_compress" );
            store_open_ = pair( "qsa_store_open" );
            score_ = pair( "qsa_score" );
            score_tiles_ = kernels.pipeline( std::format( "qsa_score_tiles_{}", MetalTensorDataTypeMap<TPrecision>::kernel_type ) );
            select_ = Kernels{ kernels.pipeline( "qsa_select_prefill" ), kernels.pipeline( "qsa_select_decode" ) };

            const MetalKernelLimits limits = kernels.limits( "qsa_select_decode" );

            select_simdgroups_ = std::max<std::size_t>( 1,
                std::min( kMostSelectThreads, limits.max_total_threads_per_threadgroup ) / limits.thread_execution_width );
        }

        /// Rotate @p query [B, T, heads, head_dim] in place, token t at position + t.
        void rotateQueries( ITensor& query, dim_t batch, dim_t tokens, dim_t position, bool is_decode ) const
        {
            requireSize( query, batch * tokens * config_.getNumHeads() * config_.getHeadDim(), "rotateQueries", "query" );

            encode( rotate_, std::array{ address( query ) }, shapeOf( batch, tokens, position ), is_decode,
                threads( batch * tokens * config_.getNumHeads() * ( config_.getRotaryDim() / 2 ) ) );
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

            const Shape shape = shapeOf( batch, tokens, position );

            encodeThreadgroups( compress_, std::array{ address( cache ), address( open_block ), address( keys ), address( norm_weight ) }, shape,
                is_decode, threads( batch * ( tokens / config_.getCompressRatio() + 1 ) ), 1 );

            if ( store_open_block )
            {
                storeOpenBlockAt( open_block, keys, shape, is_decode );
            }
        }

        /// Keep the raw keys of the block left open after @p tokens tokens from @p position, a position the host knows.
        void storeOpenBlock( ITensor& open_block, const ITensor& keys, dim_t batch, dim_t tokens, dim_t position ) const
        {
            const dim_t d = config_.getHeadDim();

            requireSize( open_block, batch * config_.getCompressRatio() * d, "storeOpenBlock", "open_block" );
            requireSize( keys, batch * tokens * d, "storeOpenBlock", "keys" );

            storeOpenBlockAt( open_block, keys, shapeOf( batch, tokens, position ), false );
        }

        /**
         * @brief Each query's selected token positions into @p selected [B, T, selection_width].
         *
         * @param query  [B, T, heads, head_dim], rotated.
         * @param cache  [B, max_blocks, head_dim], holding every block the call's queries see.
         * @param scores FP32 scratch of at least B * max_blocks elements. A call whose queries see more blocks than one
         *               pass of it holds is scored a run of queries at a time.
         * @throws std::invalid_argument When a tensor is not the size its shape says, or the tokens pass the cache's end.
         */
        void select( ITensor& selected, const ITensor& query, const ITensor& cache, ITensor& scores,
            dim_t batch, dim_t tokens, dim_t position, bool is_decode ) const
        {
            const dim_t max_blocks = config_.getMaxBlocks();

            requireSize( selected, batch * tokens * config_.getSelectionWidth(), "select", "selected" );
            requireSize( query, batch * tokens * config_.getNumHeads() * config_.getHeadDim(), "select", "query" );
            requireSize( cache, batch * max_blocks * config_.getHeadDim(), "select", "cache" );

            if ( scores.getDataType() != TensorDataType::FP32 || scores.size() < batch * max_blocks )
            {
                throw std::invalid_argument( "MetalQsaIndexerOp::select: the scores must be FP32 and hold B * max_blocks" );
            }

            // A decode step's grid never changes, so it covers the cache's capacity, and each query reads how many blocks it
            // sees. A prefill knows on the host how many its last query sees.
            const dim_t stride = is_decode ? max_blocks : ( position + tokens ) / config_.getCompressRatio();

            Shape shape = shapeOf( batch, tokens, position );

            if ( !is_decode && stride <= config_.getBlockBudget() )
            {
                shape.queries = shape.tokens;
                encodeSelect( selected, scores, shape, false );

                return;
            }

            if ( stride > max_blocks )
            {
                throw std::invalid_argument( std::format(
                    "MetalQsaIndexerOp::select: {} tokens exceed the cache's {}", position + tokens, config_.getMaxSequenceLength() ) );
            }

            const dim_t run = std::clamp<dim_t>( scores.size() / ( batch * stride ), 1, tokens );

            shape.stride = narrowToKernelIndex( stride );

            for ( dim_t begin = 0; begin < tokens; begin += run )
            {
                const dim_t queries = std::min( run, tokens - begin );

                shape.first_query = narrowToKernelIndex( begin );
                shape.queries = narrowToKernelIndex( queries );

                encodeScores( scores, query, cache, shape, is_decode );
                encodeSelect( selected, scores, shape, is_decode );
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

        /// Copied at once, after the context's work: the Mac's memory is the host's, so the copy needs no command of its own.
        void copyStateOut( const ITensor& cache, const ITensor& open_block, dim_t batch, dim_t cached_length,
            std::span<std::byte> destination ) const
        {
            requireStateTensors( cache, open_block, batch, "copyStateOut" );
            requireKvCacheStateBytes( destination.size(), stateBytes( batch, cached_length ) );

            const auto [ cache_planes, open_planes ] = statePlanes( const_cast<void*>( cache.rawData() ),
                const_cast<void*>( open_block.rawData() ), batch );
            const auto [ blocks, open_rows ] = stateRows( cached_length );
            const std::size_t cache_bytes = kvCacheStateBytes( std::span( &cache_planes, 1 ), blocks );

            context_->synchronize();
            copyKvCacheRowsToHost( std::span( &cache_planes, 1 ), blocks, destination.first( cache_bytes ) );
            copyKvCacheRowsToHost( std::span( &open_planes, 1 ), open_rows, destination.subspan( cache_bytes ) );
        }

        /// Put back a state copyStateOut took, after the context's work, so no step still in flight reads the rows it replaces.
        void copyStateIn( ITensor& cache, ITensor& open_block, dim_t batch, dim_t cached_length,
            std::span<const std::byte> source ) const
        {
            requireStateTensors( cache, open_block, batch, "copyStateIn" );
            requireKvCacheStateBytes( source.size(), stateBytes( batch, cached_length ) );

            const auto [ cache_planes, open_planes ] = statePlanes( cache.rawData(), open_block.rawData(), batch );
            const auto [ blocks, open_rows ] = stateRows( cached_length );
            const std::size_t cache_bytes = kvCacheStateBytes( std::span( &cache_planes, 1 ), blocks );

            context_->synchronize();
            copyKvCacheRowsFromHost( std::span( &cache_planes, 1 ), blocks, source.first( cache_bytes ) );
            copyKvCacheRowsFromHost( std::span( &open_planes, 1 ), open_rows, source.subspan( cache_bytes ) );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::QsaIndexerOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.QsaIndexer";
        }

    private:

        // The most threads the selection's threadgroup memory has a slot for (QsaIndexer.metal states the same).
        static constexpr std::size_t kMostSelectThreads = 256;

        // The queries and blocks qsa_score_tiles takes at a time, and the widest head one TensorOp may multiply (MetalBackend.md 4.5).
        static constexpr int kTileQueries = 16;
        static constexpr int kTileBlocks = 64;
        static constexpr int kWidestTileHead = 128;

        // The kernels' QsaShape, field for field.
        struct Shape
        {
            int batch;
            int tokens;
            int heads;
            int head_dim;
            int ratio;
            int block_budget;
            int width;
            int max_blocks;
            int rotary_dim;
            float theta;
            float epsilon;
            int position;
            int first_query;
            int queries;
            int stride;
        };

        // One step's kernel for a prefill, and for a decode, which binds the position's address after its other buffers.
        struct Kernels
        {
            MetalPipeline prefill{ nullptr };
            MetalPipeline decode{ nullptr };
        };

        [[nodiscard]] static const void* address( const ITensor& tensor )
        {
            return tensor.rawData();
        }

        [[nodiscard]] static std::size_t threads( dim_t count )
        {
            return static_cast<std::size_t>( narrowToKernelIndex( count ) );
        }

        static void requireSize( const ITensor& tensor, dim_t expected, const char* caller, const char* operand )
        {
            if ( tensor.size() != expected )
            {
                throw std::invalid_argument( std::format( "MetalQsaIndexerOp::{}: {} holds {} elements, expected {}",
                    caller, operand, tensor.size(), expected ) );
            }
        }

        void requireStateTensors( const ITensor& cache, const ITensor& open_block, dim_t batch, const char* caller ) const
        {
            const dim_t d = config_.getHeadDim();

            requireSize( cache, batch * config_.getMaxBlocks() * d, caller, "cache" );
            requireSize( open_block, batch * config_.getCompressRatio() * d, caller, "open_block" );
        }

        template<std::size_t TBuffers>
        [[nodiscard]] std::array<const void*, TBuffers + 1> withPosition( const std::array<const void*, TBuffers>& buffers ) const
        {
            std::array<const void*, TBuffers + 1> all{};
            std::ranges::copy( buffers, all.begin() );
            all.back() = context_->decodePositionAddress();

            return all;
        }

        template<std::size_t TBuffers>
        void encode( const Kernels& kernels, const std::array<const void*, TBuffers>& buffers, const Shape& shape, bool is_decode, std::size_t count ) const
        {
            const auto constants = std::as_bytes( std::span( &shape, 1 ) );

            if ( is_decode )
            {
                context_->dispatch( kernels.decode, withPosition( buffers ), constants, count );
            } else {
                context_->dispatch( kernels.prefill, buffers, constants, count );
            }
        }

        template<std::size_t TBuffers>
        void encodeThreadgroups( const Kernels& kernels, const std::array<const void*, TBuffers>& buffers, const Shape& shape, bool is_decode,
            std::size_t groups, std::size_t simdgroups ) const
        {
            const auto constants = std::as_bytes( std::span( &shape, 1 ) );

            if ( is_decode )
            {
                context_->dispatchThreadgroups( kernels.decode, withPosition( buffers ), constants, groups, 1, simdgroups );
            } else {
                context_->dispatchThreadgroups( kernels.prefill, buffers, constants, groups, 1, simdgroups );
            }
        }

        /// The scores of the shape's queries: as tiles for a prefill that fills one, and a query and block at a time for the rest.
        void encodeScores( const ITensor& scores, const ITensor& query, const ITensor& cache, const Shape& shape, bool is_decode ) const
        {
            const std::array buffers{ address( scores ), address( query ), address( cache ) };

            if ( is_decode || shape.queries < kTileQueries || shape.stride < kTileBlocks || shape.head_dim > kWidestTileHead )
            {
                encode( score_, buffers, shape, is_decode, threads( static_cast<dim_t>( shape.batch ) * shape.queries * shape.stride ) );

                return;
            }

            context_->dispatchThreadgroups( score_tiles_, buffers, std::as_bytes( std::span( &shape, 1 ) ),
                static_cast<std::size_t>( ( shape.stride + kTileBlocks - 1 ) / kTileBlocks ),
                static_cast<std::size_t>( shape.batch * ( ( shape.queries + kTileQueries - 1 ) / kTileQueries ) ), 1 );
        }

        void encodeSelect( const ITensor& selected, const ITensor& scores, const Shape& shape, bool is_decode ) const
        {
            encodeThreadgroups( select_, std::array{ address( selected ), address( scores ) }, shape, is_decode,
                static_cast<std::size_t>( shape.batch * shape.queries ), select_simdgroups_ );
        }

        void storeOpenBlockAt( const ITensor& open_block, const ITensor& keys, const Shape& shape, bool is_decode ) const
        {
            encode( store_open_, std::array{ address( open_block ), address( keys ) }, shape, is_decode, threads( open_block.size() ) );
        }

        /// The cache as B planes of max_blocks rows, the open block as B planes of compress_ratio rows.
        [[nodiscard]] std::pair<KvCachePlanes, KvCachePlanes> statePlanes( void* cache, void* open_block, dim_t batch ) const
        {
            const std::size_t row_bytes = static_cast<std::size_t>( config_.getHeadDim() ) * TensorDataTypeTraits<TPrecision>::size_in_bytes;
            const auto planes = static_cast<std::size_t>( batch );

            return {
                KvCachePlanes{ cache, planes, static_cast<std::size_t>( config_.getMaxBlocks() ), row_bytes },
                KvCachePlanes{ open_block, planes, static_cast<std::size_t>( config_.getCompressRatio() ), row_bytes } };
        }

        /// Complete blocks, and the open block's rows filled, at @p cached_length positions; the open block is indexed
        /// by position modulo the ratio.
        [[nodiscard]] std::pair<std::size_t, std::size_t> stateRows( dim_t cached_length ) const
        {
            if ( cached_length < 0 || cached_length > config_.getMaxSequenceLength() )
            {
                throw std::invalid_argument( std::format(
                    "MetalQsaIndexerOp: a state of {} positions, where the cache holds 0 to {}", cached_length,
                    config_.getMaxSequenceLength() ) );
            }

            const dim_t ratio = config_.getCompressRatio();

            return { static_cast<std::size_t>( cached_length / ratio ), static_cast<std::size_t>( cached_length % ratio ) };
        }

        [[nodiscard]] Shape shapeOf( dim_t batch, dim_t tokens, dim_t position ) const
        {
            return Shape{
                .batch = narrowToKernelIndex( batch ),
                .tokens = narrowToKernelIndex( tokens ),
                .heads = narrowToKernelIndex( config_.getNumHeads() ),
                .head_dim = narrowToKernelIndex( config_.getHeadDim() ),
                .ratio = narrowToKernelIndex( config_.getCompressRatio() ),
                .block_budget = narrowToKernelIndex( config_.getBlockBudget() ),
                .width = narrowToKernelIndex( config_.getSelectionWidth() ),
                .max_blocks = narrowToKernelIndex( config_.getMaxBlocks() ),
                .rotary_dim = narrowToKernelIndex( config_.getRotaryDim() ),
                .theta = config_.getRoPETheta(),
                .epsilon = config_.getEpsilon(),
                .position = narrowToKernelIndex( position ),
                .first_query = 0,
                .queries = 0,
                .stride = 0 };
        }

        MetalExecutionContext* context_;
        QsaIndexerConfig config_;
        Kernels rotate_;
        Kernels compress_;
        Kernels store_open_;
        Kernels score_;
        MetalPipeline score_tiles_{ nullptr };
        Kernels select_;
        std::size_t select_simdgroups_{ 1 };
    };
}
