/**
 * @file MetalNgramEmbeddingOp.ixx
 * @brief The hashed n-gram embedding on Metal: the hash with its id history, the gather, and the widening of FP8 rows.
 */

export module Compute.MetalNgramEmbeddingOp;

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
import Dnn.Components.NgramEmbeddingConfig;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal::Embedding
{
    /**
     * @brief Hashes each token's n-grams to table rows, advances the id history, and gathers the rows.
     *
     * The hash reads its token ids and history from device memory, so it is a pure function of it. The hash and the gather are
     * separate launches: a table read from a file by the host replaces the gather with a dequantization of the rows it read.
     */
    export template<TensorDataType TPrecision>
    class MetalNgramEmbeddingOp : public Operation<DeviceType::Metal, TPrecision>
    {
    public:

        /// @throws std::invalid_argument For an n-gram size or head count beyond what the kernel holds.
        MetalNgramEmbeddingOp( IExecutionContext* context, const NgramEmbeddingConfig& config )
            : context_( validateExecutionContext_<DeviceType::Metal>( context, "MetalNgramEmbeddingOp" ) ),
              config_( config ),
              hash_( context_->device().kernels().pipeline( "ngram_hash" ) ),
              gather_( context_->device().kernels().pipeline( "ngram_gather" ) ),
              dequantize_( context_->device().kernels().pipeline( std::format( "ngram_dequantize_fp8_{}", MetalTensorDataTypeMap<TPrecision>::kernel_type ) ) )
        {
            config_.validate();

            constants_ = packConstants( config_ );
        }

        void setParameters( ITensor* table, ITensor* /*bias*/ ) override
        {
            table_ = table;
        }

        /**
         * @brief Table rows for every head of every position, then, when @p advance_history, the history advanced past this chunk.
         *
         * @param token_ids [B, T] INT32.
         * @param history   [B, ngram_size - 1] INT32: the ids before this chunk, eos where there were none.
         * @param ngram_ids [B, T, heads] INT32.
         */
        void hash( const ITensor& token_ids, ITensor& history, ITensor& ngram_ids, bool advance_history = true ) const
        {
            const auto& shape = token_ids.shape();

            if ( shape.size() != 2 )
            {
                throw std::invalid_argument( "MetalNgramEmbeddingOp::hash: token ids must be [B, T]" );
            }

            if ( history.size() != shape[0] * config_.getHistoryLength() || ngram_ids.size() != token_ids.size() * config_.getHeads() )
            {
                throw std::invalid_argument( "MetalNgramEmbeddingOp::hash: the history must be [B, ngram_size - 1] and the ids [B, T, heads]" );
            }

            if ( token_ids.size() == 0 )
            {
                return;
            }

            HashConstants constants = constants_;
            constants.length = narrowToKernelIndex( shape[1] );
            constants.advance_history = advance_history ? 1 : 0;

            const std::array<const void*, 3> buffers{ token_ids.rawData(), history.rawData(), ngram_ids.rawData() };

            context_->dispatchThreadgroups( hash_, buffers, std::as_bytes( std::span( &constants, 1 ) ),
                static_cast<std::size_t>( narrowToKernelIndex( shape[0] ) ), 1, kHashSimdgroups );
        }

        /**
         * @brief output = rows * scale, for rows the host gathered from a table stored at FP8 E4M3 with one scale.
         *
         * @param rows   FP8 E4M3 bytes, at least one per output element.
         * @param output [..., heads * row_width].
         */
        void dequantizeRows( const ITensor& rows, float scale, ITensor& output ) const
        {
            if ( rows.size() < output.size() )
            {
                throw std::invalid_argument( "MetalNgramEmbeddingOp::dequantizeRows: fewer rows than the output holds" );
            }

            encode( dequantize_, std::array<const void*, 2>{ rows.rawData(), output.rawData() }, std::as_bytes( std::span( &scale, 1 ) ), output.size() );
        }

        /// output[b, t, head * row_width + c] = table[ngram_ids[b, t, head], c].
        void gather( const ITensor& ngram_ids, ITensor& output ) const
        {
            if ( table_ == nullptr )
            {
                throw std::logic_error( "MetalNgramEmbeddingOp::gather: the table was never bound" );
            }

            const dim_t row_width = config_.getRowWidth();

            if ( output.size() != ngram_ids.size() * row_width )
            {
                throw std::invalid_argument( "MetalNgramEmbeddingOp::gather: the output must be [..., heads * row_width]" );
            }

            const std::array<std::uint32_t, 2> shape{
                static_cast<std::uint32_t>( narrowToKernelIndex( row_width ) ),
                static_cast<std::uint32_t>( narrowToKernelIndex( config_.getTableRows() ) ) };

            encode( gather_, std::array<const void*, 3>{ ngram_ids.rawData(), static_cast<const ITensor*>( table_ )->rawData(), output.rawData() },
                std::as_bytes( std::span( shape ) ), output.size() );
        }

        void build( const BuildContext& build_context ) override
        {
            Operation<DeviceType::Metal, TPrecision>::build( build_context );
        }

        [[nodiscard]] OperationType getOperationType() const override
        {
            return OperationType::NgramEmbeddingOp;
        }

        [[nodiscard]] std::string getName() const override
        {
            return "Metal.NgramEmbedding";
        }

    private:

        // NgramEmbedding.metal's limits, and the threadgroup of 128 a batch row's positions are shared among.
        static constexpr std::size_t kMaxNgramSize = 8;
        static constexpr std::size_t kMaxNgramHeads = 32;
        static constexpr std::size_t kHashSimdgroups = 4;

        // The kernel's NgramHashConstants.
        struct HashConstants
        {
            std::int64_t multipliers[kMaxNgramSize];
            std::int64_t head_vocab_sizes[kMaxNgramHeads];
            std::int64_t head_offsets[kMaxNgramHeads];
            std::int64_t eos_token_id;
            std::int32_t ngram_size;
            std::int32_t heads_per_ngram;
            std::int32_t heads;
            std::int32_t history_length;
            std::int32_t length;
            std::int32_t advance_history;
        };

        static HashConstants packConstants( const NgramEmbeddingConfig& config )
        {
            if ( config.getNgramSize() > static_cast<dim_t>( kMaxNgramSize ) || config.getHeads() > static_cast<dim_t>( kMaxNgramHeads ) )
            {
                throw std::invalid_argument( std::format(
                    "MetalNgramEmbeddingOp: n-gram size {} with {} heads exceeds the Metal hash's limits of {} and {}",
                    config.getNgramSize(), config.getHeads(), kMaxNgramSize, kMaxNgramHeads ) );
            }

            HashConstants constants{};

            std::ranges::copy( config.getMultipliers(), constants.multipliers );
            std::ranges::copy( config.getHeadVocabSizes(), constants.head_vocab_sizes );
            std::ranges::copy( config.getHeadOffsets(), constants.head_offsets );

            constants.eos_token_id = config.getEosTokenId();
            constants.ngram_size = narrowToKernelIndex( config.getNgramSize() );
            constants.heads_per_ngram = narrowToKernelIndex( config.getHeadsPerNgram() );
            constants.heads = narrowToKernelIndex( config.getHeads() );
            constants.history_length = narrowToKernelIndex( config.getHistoryLength() );

            return constants;
        }

        void encode( const MetalPipeline& pipeline, std::span<const void* const> buffers, std::span<const std::byte> constants, dim_t elements ) const
        {
            if ( elements > 0 )
            {
                context_->dispatch( pipeline, buffers, constants, static_cast<std::size_t>( narrowToKernelIndex( elements ) ) );
            }
        }

        MetalExecutionContext* context_;
        NgramEmbeddingConfig config_;
        MetalPipeline hash_;
        MetalPipeline gather_;
        MetalPipeline dequantize_;
        HashConstants constants_{};

        ITensor* table_{ nullptr };
    };
}
