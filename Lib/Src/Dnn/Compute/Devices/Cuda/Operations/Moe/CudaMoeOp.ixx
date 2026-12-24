/**
 * @file CudaMoeOp.ixx
 * @brief CUDA mixture-of-experts bank: the two-pass kernel over the stacked expert tensors.
 *
 * Gated against HuggingFace through MixtureOfExperts (Gemma4MoE.md Phase 6).
 * Under per-group FP4 the passes read packed codes and their group scales in place. A Q4_0 bank has its own
 * kernels: the gather-matvec pair for a decode of one token or a few, the grouped INT8 GEMMs for a prefill. A split
 * Q4_0 bank's prefill reads its host experts from a CudaExpertStaging slot when one is installed.
 */

module;
#include <cuda_runtime_api.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "Kernels/Moe.cuh"
#include "../Linear/Kernels/Quantization/CudaFp4WeightQuantization.cuh"
#include "../Linear/Kernels/Quantization/CudaInt4WeightQuantization.cuh"

export module Compute.CudaMoeOp;

import std;
import Dnn.Components.MixtureOfExpertsConfig;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.Quantization.Weight.Policies;
import Compute.OperationBase;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.OperationType;
import Compute.CudaTensorDataType;
import Compute.CudaExpertStaging;
import Cuda.Error;
import Serialization.Tensor;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @tparam TPrecision          Activation and weight precision (FP32 or BF16).
     * @tparam TFunctor            POD gate functor from Mila::Dnn::Activations exposing fwd(x).
     * @tparam TWeightQuantization NoWeightQuant, or PerGroupFp4<g> or PerGroupInt4<32> at BF16; anything else is
     *                             refused.
     */
    export template<TensorDataType TPrecision, typename TFunctor,
        typename TWeightQuantization = Mila::Dnn::Quant::Weight::NoWeightQuant>
    class CudaMoeOp : public Operation<DeviceType::Cuda, TPrecision>
    {
    public:
        using OperationBaseType = Operation<DeviceType::Cuda, TPrecision>;
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;

        static constexpr bool kIsFp4 = Mila::Dnn::Quant::Weight::HasFp4E2M1Codes<TWeightQuantization>;

        // Q4_0 only: the INT4 quantizer takes a group of 32.
        static constexpr bool kIsInt4 = []() constexpr
        {
            if constexpr ( Mila::Dnn::Quant::Weight::HasInt4Codes<TWeightQuantization> )
            {
                return TWeightQuantization::kQuantizationGroupSize == 32;
            }
            else
            {
                return false;
            }
        }();

        static constexpr bool kIsPacked = kIsFp4 || kIsInt4;

        using ExpertStagingType = CudaExpertStaging;

        CudaMoeOp( IExecutionContext* context, const MixtureOfExpertsConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaMoeOp" ) ),
              config_( config )
        {
            config_.validate();

            if ( TWeightQuantization::kIsQuantized && !kIsPacked )
            {
                throw std::invalid_argument(
                    "CudaMoeOp: an expert bank stores unquantized, per-group FP4 or Q4_0 weights; this policy is not implemented" );
            }

            if ( kIsPacked && TPrecision != TensorDataType::BF16 )
            {
                throw std::invalid_argument( "CudaMoeOp: packed expert weights require BF16 compute precision" );
            }
        }

        /**
         * @brief Bind the stacked expert projections: gate_up [E, 2I, H] and down [E, H, I], packed two codes a byte
         *        under a per-group policy.
         */
        void setParameters( ITensor* gate_up_projection, ITensor* down_projection ) override
        {
            gate_up_projection_ = gate_up_projection;
            down_projection_ = down_projection;
        }

        /**
         * @brief Bind the per-group scales, of the policy's scale type: gate_up [E, 2I, H/g] and down [E, H, I/g].
         */
        void setWeightScales( ITensor* gate_up_scales, ITensor* down_scales )
        {
            gate_up_scales_ = gate_up_scales;
            down_scales_ = down_scales;
        }

        /**
         * @brief Hold some experts in a second stack the device reads in place, pinned host memory, each expert in one
         *        of the two (Models/Qwen4-MoE.md 8, phase F step 1). Q4_0 only; before build().
         *
         * The stacks bound by setParameters and setWeightScales then hold the other experts, and are absent when this
         * one holds them all. Every stack is [experts it holds, rows, ...], as the whole bank's would be.
         *
         * @param slots One per expert: its row in the device stack, or the device stack's expert count plus its row
         *              in this one. Every slot appears once.
         */
        void setHostExperts( ITensor* gate_up_projection, ITensor* down_projection, ITensor* gate_up_scales,
            ITensor* down_scales, std::vector<dim_t> slots ) requires kIsInt4
        {
            host_gate_up_projection_ = gate_up_projection;
            host_down_projection_ = down_projection;
            host_gate_up_scales_ = gate_up_scales;
            host_down_scales_ = down_scales;
            slots_ = std::move( slots );
        }

        /**
         * @brief Read the host experts of a prefill long enough to stream from @p staging's slot for bank @p bank, the
         *        position of this bank in the order a prefill runs them (Models/Qwen4-MoE.md 6). Q4_0 only; before
         *        build(), which registers the host stacks. The kernels and their arithmetic are the in-place read's.
         */
        void setExpertStaging( std::shared_ptr<ExpertStagingType> staging, std::size_t bank ) requires kIsInt4
        {
            staging_ = std::move( staging );
            staging_bank_ = bank;
        }

        /// The device bytes refreshPlacement() needs to exchange one expert: its codes and scales, both projections.
        std::size_t exchangeBytes() const noexcept requires kIsInt4
        {
            std::size_t bytes = 0;

            for ( const ExpertRegion& region : expertRegions() )
                bytes += region.expert_bytes;

            return bytes;
        }

        /**
         * @brief Move the experts decode has used most into device memory, each in exchange for one used less
         *        (Models/Qwen4-MoE.md 6, *The resident set*). Between decode steps, never while one is recorded.
         *
         * Each decode step counts the experts it chose. A refresh decays the earlier counts, adds the new ones, and
         * exchanges a host expert with a device expert while the first's count passes the second's by kRefreshMargin,
         * at most kMaximumExchanges of them. An exchange moves bytes, never changes them, so no result changes. The
         * stream is synchronized, and the expert table rewritten in place, so a recorded decode step still reads it.
         *
         * @param exchange Device memory of at least exchangeBytes(), free for the call; a staged prefill's slots between
         *                 prefills, say. As many experts change places together as it holds.
         * @return The experts moved into device memory; 0 for a bank all in one place.
         * @throws std::invalid_argument when @p exchange is smaller than one expert.
         */
        dim_t refreshPlacement( std::span<std::byte> exchange ) requires kIsInt4
        {
            const dim_t experts = config_.getNumExperts();
            const dim_t device_experts = experts - hostExperts();

            if ( slots_.empty() || device_experts == 0 || device_experts == experts )
            {
                return 0;
            }

            if ( exchange.size() < exchangeBytes() )
            {
                throw std::invalid_argument( std::format( "CudaMoeOp::refreshPlacement: {} bytes to exchange an expert "
                    "through; it takes {}", exchange.size(), exchangeBytes() ) );
            }

            const cudaStream_t stream = context_->getStream();
            std::vector<std::int32_t> counted( static_cast<std::size_t>( experts ) );

            cudaCheckStatus( cudaMemcpyAsync( counted.data(), expertUses(), counted.size() * sizeof( std::int32_t ),
                cudaMemcpyDeviceToHost, stream ) );
            cudaCheckStatus( cudaMemsetAsync( expertUses(), 0, counted.size() * sizeof( std::int32_t ), stream ) );
            cudaCheckStatus( cudaStreamSynchronize( stream ) );

            use_scores_.resize( static_cast<std::size_t>( experts ), 0.0f );

            std::vector<dim_t> on_device;
            std::vector<dim_t> in_host;

            for ( dim_t expert = 0; expert < experts; ++expert )
            {
                float& score = use_scores_[ static_cast<std::size_t>( expert ) ];
                score = score * kRefreshDecay + static_cast<float>( counted[ static_cast<std::size_t>( expert ) ] );

                ( slots_[ static_cast<std::size_t>( expert ) ] < device_experts ? on_device : in_host ).push_back( expert );
            }

            const auto score = [&]( dim_t expert ) { return use_scores_[ static_cast<std::size_t>( expert ) ]; };

            // The most used in host memory against the least used on the device; equal scores keep their order.
            std::ranges::stable_sort( in_host, std::ranges::greater{}, score );
            std::ranges::stable_sort( on_device, std::ranges::less{}, score );

            const std::size_t pairs = std::min( { in_host.size(), on_device.size(), static_cast<std::size_t>( kMaximumExchanges ) } );
            std::vector<RowExchange> exchanges;
            dim_t exchanged = 0;

            while ( static_cast<std::size_t>( exchanged ) < pairs
                    && score( in_host[ static_cast<std::size_t>( exchanged ) ] ) > score( on_device[ static_cast<std::size_t>( exchanged ) ] ) + kRefreshMargin )
            {
                const dim_t promoted = in_host[ static_cast<std::size_t>( exchanged ) ];
                const dim_t demoted = on_device[ static_cast<std::size_t>( exchanged ) ];
                dim_t& device_slot = slots_[ static_cast<std::size_t>( demoted ) ];
                dim_t& host_slot = slots_[ static_cast<std::size_t>( promoted ) ];

                exchanges.push_back( { device_slot, host_slot - device_experts } );
                std::swap( device_slot, host_slot );
                ++exchanged;
            }

            if ( exchanged > 0 )
            {
                const std::size_t held = exchange.size() / exchangeBytes();

                for ( std::size_t first = 0; first < exchanges.size(); first += held )
                {
                    const std::size_t count = std::min( held, exchanges.size() - first );
                    exchangeExperts( std::span( exchanges ).subspan( first, count ), exchange.data(), stream );
                }

                cudaCheckStatus( cudaStreamSynchronize( stream ) );
                writeExpertTable();
            }

            return exchanged;
        }

        /// Each expert's slot, as setHostExperts took them and refreshPlacement() has moved them since.
        const std::vector<dim_t>& expertSlots() const noexcept
        {
            return slots_;
        }

        /**
         * @brief Check the expert widths against the quantization group and record the built token count, which
         *        sizes a Q4_0 bank's prefill scratch. A Q4_0 bank also writes the table its kernels find each expert
         *        by, the one allocation the op makes.
         */
        void build( const BuildContext& build_context ) override
        {
            if constexpr ( kIsPacked )
            {
                const dim_t group = TWeightQuantization::kQuantizationGroupSize;

                for ( const dim_t columns : { config_.getHiddenSize(), config_.getExpertIntermediateSize() } )
                {
                    if ( columns % group != 0 )
                    {
                        throw std::invalid_argument( std::format(
                            "CudaMoeOp::build - expert projection input width ({}) must be a multiple of the group size ({})",
                            columns, group ) );
                    }
                }
            }

            if constexpr ( kIsInt4 )
            {
                if ( config_.getNumExperts() > kGroupedMaximumExperts
                     || config_.getHiddenSize() % 64 != 0 || config_.getExpertIntermediateSize() % 64 != 0 )
                {
                    throw std::invalid_argument( std::format(
                        "CudaMoeOp::build - a Q4_0 bank prefills at most {} experts with widths that are multiples of 64; "
                        "got {} experts, hidden {}, expert intermediate {}",
                        kGroupedMaximumExperts, config_.getNumExperts(), config_.getHiddenSize(),
                        config_.getExpertIntermediateSize() ) );
                }

                writeExpertTable();
            }

            built_tokens_ = tokensIn( build_context.inputShape() );

            OperationBaseType::build( build_context );
        }

        /// A Q4_0 bank's grouped prefill: routing, tile table and INT8 activations for the built token count.
        std::size_t getScratchBytes() const override
        {
            return scratchBytesFor( built_tokens_ );
        }

        std::size_t getRequiredScratchBytes( const BuildContext& build_context ) const override
        {
            return scratchBytesFor( tokensIn( build_context.inputShape() ) );
        }

        /// A Q4_0 bank's expert tables, in place and staged, four entries an expert, and its count of each expert's uses.
        std::size_t getStateMemorySize() const override
        {
            return expertTableBytes();
        }

        std::size_t getRequiredStateMemorySize( const BuildContext& /*build_context*/ ) const override
        {
            return expertTableBytes();
        }

        /**
         * @brief Quantize a BF16 stacked projection into packed codes and their per-group scales.
         *
         * Every expert row is a Linear weight row of the same policy, so the stack is `rows` output channels of
         * Linear's per-group quantizer for that policy.
         *
         * @param rows    Rows across the whole stack: experts x rows per expert.
         * @param columns Input width of every row.
         */
        void quantize( const Serialization::ITensorBlob& blob, ITensor& packed_out, ITensor& scales_out,
            dim_t rows, dim_t columns ) requires kIsPacked
        {
            const auto& metadata = blob.getMetadata();
            const std::size_t source_bytes = static_cast<std::size_t>( rows * columns ) * sizeof( __nv_bfloat16 );

            if ( metadata.dtype != TensorDataType::BF16 || blob.sizeBytes() != source_bytes )
            {
                throw std::invalid_argument( std::format(
                    "CudaMoeOp::quantize: expected {} bytes of BF16 for {} x {}, got {} bytes of {}",
                    source_bytes, rows, columns, blob.sizeBytes(), tensorDataTypeToString( metadata.dtype ) ) );
            }

            quantizeRows( blob.data(), packed_out.rawData(), scales_out.rawData(), rows, columns );
        }

        /**
         * @brief Quantize @p rows BF16 rows at @p source into packed codes and scales at the two addresses, which may
         *        be device memory or pinned host memory: a run of a split bank's experts.
         */
        void quantizeRows( const void* source, void* packed_out, void* scales_out, dim_t rows, dim_t columns )
            requires kIsPacked
        {
            const std::size_t source_bytes = static_cast<std::size_t>( rows * columns ) * sizeof( __nv_bfloat16 );
            const std::size_t staging_bytes = std::min( source_bytes, context_->getLoadStagingLimitBytes() );
            void* staging = context_->getLoadStagingBuffer( staging_bytes );

            if constexpr ( kIsFp4 )
            {
                Linear::cuda_quantize_fp4_per_group(
                    source, packed_out, static_cast<float*>( scales_out ),
                    static_cast<std::int64_t>( rows ), static_cast<std::int64_t>( columns ),
                    TWeightQuantization::kQuantizationGroupSize, staging, staging_bytes, context_->getStream() );
            }
            else
            {
                Linear::cuda_quantize_int4_per_group(
                    source, packed_out, scales_out,
                    static_cast<std::int64_t>( rows ), static_cast<std::int64_t>( columns ),
                    TWeightQuantization::kQuantizationGroupSize, staging, staging_bytes, context_->getStream() );
            }
        }

        /**
         * @brief Copy bytes already in the bank's format from the host into a stack, in device memory or pinned host
         *        memory: a run of a split bank's experts.
         */
        void copyRows( const void* source, void* destination, std::size_t bytes ) requires kIsPacked
        {
            const cudaError_t status = cudaMemcpyAsync( destination, source, bytes, cudaMemcpyDefault, context_->getStream() );

            if ( status != cudaSuccess )
            {
                cudaDiscardLastError();

                throw std::runtime_error( std::format( "CudaMoeOp::copyRows: {} bytes: {}", bytes, cudaGetErrorString( status ) ) );
            }
        }

        /**
         * @brief Route every token of @p input through its experts into @p output.
         *
         * @param input    [..., H] at the op's precision.
         * @param weights  [..., top_k] combine weights at the op's precision.
         * @param indices  INT32 [..., top_k] expert indices. An out-of-range index yields NaN.
         * @param gated    FP32 scratch of at least tokens x top_k x intermediate elements, overwritten -- all of it
         *                 by a Q4_0 prefill, whose combine rows it then holds.
         * @param output   [..., H] at the op's precision, overwritten.
         */
        void forward( const ITensor& input, const ITensor& weights, const ITensor& indices, ITensor& gated,
            ITensor& output ) const
        {
            const dim_t tokens = checkedTokens( "forward", input, weights, indices, gated, output );
            const dim_t hidden = config_.getHiddenSize();
            const dim_t intermediate = config_.getExpertIntermediateSize();
            const dim_t experts = config_.getNumExperts();
            const dim_t top_k = config_.getTopK();

            const cudaStream_t stream = context_->getStream();
            auto* gated_data = static_cast<float*>( gated.rawData() );
            const auto* index_data = static_cast<const std::int32_t*>( indices.rawData() );

            if constexpr ( kIsFp4 )
            {
                const int group = TWeightQuantization::kQuantizationGroupSize;

                launch_moe_gated_forward_fp4<TFunctor>(
                    static_cast<const __nv_bfloat16*>( input.rawData() ),
                    static_cast<const std::uint8_t*>( gate_up_projection_->rawData() ),
                    static_cast<const float*>( gate_up_scales_->rawData() ),
                    index_data, gated_data,
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ), group,
                    functor_, stream );

                launch_moe_combine_forward_fp4(
                    gated_data,
                    static_cast<const std::uint8_t*>( down_projection_->rawData() ),
                    static_cast<const float*>( down_scales_->rawData() ),
                    static_cast<const __nv_bfloat16*>( weights.rawData() ),
                    index_data,
                    static_cast<__nv_bfloat16*>( output.rawData() ),
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ), group,
                    stream );
            }
            else if constexpr ( kIsInt4 )
            {
                // One token is the decode step: a gather-matvec over the selected rows (MixtureOfExperts.md
                // section 6). Every other count still runs the two-pass kernel.
                if ( tokens == 1 )
                {
                    gatherInt4( input, weights, indices, gated, output, tokens, false );

                    return;
                }

                // More than one token is a prefill: two grouped INT8 GEMMs over the expert segments. The scratch is
                // fetched on every forward, since the context reallocates it on grow.
                void* scratch = context_->getDeviceScratchBuffer( moe_grouped_scratch_bytes(
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ), static_cast<std::int64_t>( gated.size() ) ) );

                // A prefill reads the host experts from a copy in the staging slot, since the grouped kernel reads them
                // in place several times over, slower than the link. A long one has the copy engine move the whole
                // stack, overlapping the layer before; a short one copies only the experts it is routed to, which are
                // few when the device holds the most used.
                const bool staged = staged_;
                const bool whole = staged && staging_->streams( tokens );

                if ( whole )
                {
                    staging_->acquire( staging_bank_, stream );
                }
                else if ( staged )
                {
                    staging_->lendSlot( staging_bank_, stream );
                    launch_moe_stage_routed_int4( index_data, narrowToKernelIndex( tokens * top_k ), hostRowsTable(),
                        routedCopyRegions(), narrowToKernelIndex( experts ), stream );
                }

                launch_moe_grouped_prefill_int4<TFunctor>(
                    static_cast<const __nv_bfloat16*>( input.rawData() ),
                    staged ? stagedGateUpTable() : gateUpTable(), staged ? stagedDownTable() : downTable(),
                    static_cast<const __nv_bfloat16*>( weights.rawData() ),
                    index_data, gated_data, static_cast<std::int64_t>( gated.size() ),
                    static_cast<__nv_bfloat16*>( output.rawData() ), scratch,
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ),
                    functor_, stream );

                if ( whole )
                    staging_->release( staging_bank_, stream );
                else if ( staged )
                    staging_->returnSlot( staging_bank_, stream );
            }
            else
            {
                launch_moe_gated_forward<NativeType, TFunctor>(
                    static_cast<const NativeType*>( input.rawData() ),
                    static_cast<const NativeType*>( gate_up_projection_->rawData() ),
                    index_data, gated_data,
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ),
                    functor_, stream );

                launch_moe_combine_forward<NativeType>(
                    gated_data,
                    static_cast<const NativeType*>( down_projection_->rawData() ),
                    static_cast<const NativeType*>( weights.rawData() ),
                    index_data,
                    static_cast<NativeType*>( output.rawData() ),
                    narrowToKernelIndex( tokens ), narrowToKernelIndex( hidden ), narrowToKernelIndex( intermediate ),
                    narrowToKernelIndex( experts ), narrowToKernelIndex( top_k ),
                    stream );
            }
        }

        /// Most tokens decode() takes in one call: a speculative verify's draft and the token before it.
        static constexpr dim_t kMaximumDecodeTokens = 8;

        /**
         * @brief Route each of up to 8 tokens through its experts at a one-token forward's arithmetic, bit for bit.
         *
         * A multi-token decode (Gemma4Mtp.md 4.7). A Q4_0 bank runs its gather kernels over every token, where forward()
         * would run the prefill's grouped GEMMs, and reads each chosen expert from memory once for all the tokens that
         * chose it: one on the device through the cache, and one in host memory, which the cache does not serve, from
         * a copy this makes in the bank's staging slot, where it has one. An FP4 or unquantized bank's forward() already
         * computes each token as it computes one. Arguments as forward().
         *
         * @throws std::invalid_argument for more than kMaximumDecodeTokens tokens.
         */
        void decode( const ITensor& input, const ITensor& weights, const ITensor& indices, ITensor& gated,
            ITensor& output ) const
        {
            const dim_t tokens = checkedTokens( "decode", input, weights, indices, gated, output );

            if ( tokens > kMaximumDecodeTokens )
            {
                throw std::invalid_argument( std::format(
                    "CudaMoeOp::decode: {} tokens; a multi-token decode takes at most {}", tokens, kMaximumDecodeTokens ) );
            }

            if constexpr ( kIsInt4 )
            {
                const bool staged = staged_ && tokens > 1;

                if ( staged )
                {
                    prepareDecodeTokens();
                    launch_moe_stage_routed_int4( static_cast<const std::int32_t*>( indices.rawData() ),
                        narrowToKernelIndex( tokens * config_.getTopK() ), hostRowsTable(), routedCopyRegions(),
                        narrowToKernelIndex( config_.getNumExperts() ), context_->getStream() );
                }

                gatherInt4( input, weights, indices, gated, output, tokens, staged );
            }
            else
            {
                forward( input, weights, indices, gated, output );
            }
        }

        /**
         * @brief Take the staging slots a multi-token decode() copies host experts into; nothing for a bank without them.
         *
         * decode() does this itself. Call it before a decode() that is recorded or replayed, outside the recording: it
         * orders the pass after a prefill's copies, which a recording cannot hold (DecodeGraph.md). It serves every
         * bank of the same staging.
         */
        void prepareDecodeTokens() const
        {
            if ( staged_ )
                staging_->lendSlots( context_->getStream() );
        }

        OperationType getOperationType() const override
        {
            return OperationType::MoeOp;
        }

        std::string getName() const override
        {
            return "Cuda::MoeOp";
        }

    private:
        CudaExecutionContext* context_{ nullptr };
        MixtureOfExpertsConfig config_;
        TFunctor functor_{};
        dim_t built_tokens_{ 0 };

        // The bound projections and the call's tensors against the configured geometry; the call's token count.
        dim_t checkedTokens( const char* caller, const ITensor& input, const ITensor& weights, const ITensor& indices,
            const ITensor& gated, const ITensor& output ) const
        {
            const dim_t hidden = config_.getHiddenSize();
            const dim_t intermediate = config_.getExpertIntermediateSize();
            const dim_t experts = config_.getNumExperts();
            const dim_t top_k = config_.getTopK();

            if constexpr ( kIsInt4 )
            {
                // build() checked every stack against the geometry as it wrote the table.
                if ( !expert_table_ )
                {
                    throw std::logic_error( std::format( "CudaMoeOp::{}: the expert table was never built", caller ) );
                }
            }
            else if ( gate_up_projection_ == nullptr || down_projection_ == nullptr )
            {
                throw std::logic_error( std::format( "CudaMoeOp::{}: expert projections were never bound", caller ) );
            }

            if constexpr ( kIsFp4 )
            {
                const dim_t group = TWeightQuantization::kQuantizationGroupSize;

                if ( gate_up_scales_ == nullptr || down_scales_ == nullptr
                     || gate_up_scales_->getDataType() != TWeightQuantization::kScaleDtype
                     || down_scales_->getDataType() != TWeightQuantization::kScaleDtype
                     || gate_up_projection_->size() != experts * 2 * intermediate * ( hidden / 2 )
                     || down_projection_->size() != experts * hidden * ( intermediate / 2 )
                     || gate_up_scales_->size() != experts * 2 * intermediate * ( hidden / group )
                     || down_scales_->size() != experts * hidden * ( intermediate / group ) )
                {
                    throw std::invalid_argument( std::format( "CudaMoeOp::{}: packed expert projections or their scales "
                        "do not match the configured geometry", caller ) );
                }
            }
            else if constexpr ( !kIsInt4 )
            {
                if ( gate_up_projection_->size() != experts * 2 * intermediate * hidden
                     || down_projection_->size() != experts * hidden * intermediate )
                {
                    throw std::invalid_argument( std::format(
                        "CudaMoeOp::{}: expert projections do not match the configured geometry", caller ) );
                }
            }

            if ( input.size() % hidden != 0 )
            {
                throw std::invalid_argument( std::format(
                    "CudaMoeOp::{}: {} inputs is not a whole number of {}-wide tokens", caller, input.size(), hidden ) );
            }

            const dim_t tokens = input.size() / hidden;

            if ( output.size() != input.size() || weights.size() != tokens * top_k || indices.size() != tokens * top_k )
            {
                throw std::invalid_argument( std::format(
                    "CudaMoeOp::{}: {} tokens need an output of {} and routing of {} elements; got {}, {} weights, {} indices",
                    caller, tokens, input.size(), tokens * top_k, output.size(), weights.size(), indices.size() ) );
            }

            if ( gated.getDataType() != TensorDataType::FP32 || gated.size() < tokens * top_k * intermediate )
            {
                throw std::invalid_argument( std::format(
                    "CudaMoeOp::{}: {} tokens need {} FP32 gated elements; got {} of {}",
                    caller, tokens, tokens * top_k * intermediate, gated.size(), tensorDataTypeToString( gated.getDataType() ) ) );
            }

            return tokens;
        }

        // The gather kernels over every token: one token is the decode step, several a multi-token decode. staged: the
        // host experts are read from their copies in the staging slot.
        void gatherInt4( const ITensor& input, const ITensor& weights, const ITensor& indices, ITensor& gated,
            ITensor& output, dim_t tokens, bool staged ) const requires kIsInt4
        {
            const cudaStream_t stream = context_->getStream();
            auto* gated_data = static_cast<float*>( gated.rawData() );
            const auto* index_data = static_cast<const std::int32_t*>( indices.rawData() );

            launch_moe_gated_gather_int4<TFunctor>(
                static_cast<const __nv_bfloat16*>( input.rawData() ),
                staged ? stagedGateUpTable() : gateUpTable(),
                index_data, gated_data,
                narrowToKernelIndex( tokens ), narrowToKernelIndex( config_.getHiddenSize() ),
                narrowToKernelIndex( config_.getExpertIntermediateSize() ),
                narrowToKernelIndex( config_.getNumExperts() ), narrowToKernelIndex( config_.getTopK() ),
                functor_, stream, slots_.empty() ? nullptr : expertUses() );

            launch_moe_combine_gather_int4(
                gated_data,
                staged ? stagedDownTable() : downTable(),
                static_cast<const __nv_bfloat16*>( weights.rawData() ),
                index_data,
                static_cast<__nv_bfloat16*>( output.rawData() ),
                narrowToKernelIndex( tokens ), narrowToKernelIndex( config_.getHiddenSize() ),
                narrowToKernelIndex( config_.getExpertIntermediateSize() ),
                narrowToKernelIndex( config_.getNumExperts() ), narrowToKernelIndex( config_.getTopK() ),
                stream );
        }

        dim_t tokensIn( const shape_t& input_shape ) const
        {
            return input_shape.empty() ? 0 : elementCount( input_shape ) / config_.getHiddenSize();
        }

        // Against the gated scratch the component sizes for the same tokens.
        std::size_t scratchBytesFor( dim_t tokens ) const
        {
            if constexpr ( kIsInt4 )
            {
                if ( tokens > 1 )
                {
                    const dim_t intermediate = config_.getExpertIntermediateSize();

                    return moe_grouped_scratch_bytes( narrowToKernelIndex( tokens ),
                        narrowToKernelIndex( config_.getHiddenSize() ), narrowToKernelIndex( intermediate ),
                        narrowToKernelIndex( config_.getNumExperts() ), narrowToKernelIndex( config_.getTopK() ),
                        static_cast<std::int64_t>( tokens * config_.getTopK() * intermediate ) );
                }
            }

            return 0;
        }

        ITensor* gate_up_projection_{ nullptr };
        ITensor* down_projection_{ nullptr };
        ITensor* gate_up_scales_{ nullptr };
        ITensor* down_scales_{ nullptr };

        // A split Q4_0 bank's experts in pinned host memory, and every expert's slot (setHostExperts).
        ITensor* host_gate_up_projection_{ nullptr };
        ITensor* host_down_projection_{ nullptr };
        ITensor* host_gate_up_scales_{ nullptr };
        ITensor* host_down_scales_{ nullptr };
        std::vector<dim_t> slots_;

        // Each expert's decayed count of decode uses at the last refreshPlacement().
        std::vector<float> use_scores_;

        // Chosen by replaying recorded routing through this rule (Models/Qwen4-MoE.md 6), not by measured speed: a count
        // a refresh keeps, the uses a host expert must lead by, and the exchanges a refresh makes.
        static constexpr float kRefreshDecay = 0.8f;
        static constexpr float kRefreshMargin = 2.0f;
        static constexpr dim_t kMaximumExchanges = 8;

        // Where a streamed prefill reads the host experts (setExpertStaging); staged_ once build() registered them.
        std::shared_ptr<ExpertStagingType> staging_;
        std::size_t staging_bank_{ 0 };
        bool staged_{ false };

        struct DeviceFree
        {
            void operator()( void* pointer ) const noexcept
            {
                cudaFree( pointer );
            }
        };

        // A Q4_0 bank's Int4ExpertRows: every expert's gate_up rows, then every expert's down rows, as read in place;
        // then the same with the host experts in the staging slot, the in-place table again when nothing is staged.
        // After the table, a count of decode uses per expert, which a split bank's decode adds to; then each expert's
        // row in the host stack, -1 for one on the device, which a short prefill's routed copy reads.
        std::unique_ptr<void, DeviceFree> expert_table_;

        // Where each host stack lands in the staging slot, in the order the stacks are listed; null when not staged.
        std::array<const void*, 4> staged_stacks_{};

        std::size_t rowsTableBytes() const noexcept
        {
            return 4 * static_cast<std::size_t>( config_.getNumExperts() ) * sizeof( Int4ExpertRows );
        }

        std::size_t expertTableBytes() const noexcept
        {
            if constexpr ( kIsInt4 )
            {
                return rowsTableBytes() + 2 * static_cast<std::size_t>( config_.getNumExperts() ) * sizeof( std::int32_t );
            }
            else
            {
                return 0;
            }
        }

        std::int32_t* expertUses() const noexcept
        {
            return reinterpret_cast<std::int32_t*>( static_cast<std::byte*>( expert_table_.get() ) + rowsTableBytes() );
        }

        std::int32_t* hostRowsTable() const noexcept
        {
            return expertUses() + config_.getNumExperts();
        }

        // From each host stack's rows to the same rows of its copy in the staging slot.
        ExpertCopyRegions routedCopyRegions() const requires kIsInt4
        {
            const auto regions = expertRegions();
            ExpertCopyRegions copy{};

            for ( std::size_t region = 0; region < regions.size(); ++region )
            {
                copy.region[ region ] = {
                    static_cast<const std::uint8_t*>( regions[ region ].host_stack->rawData() ),
                    static_cast<std::uint8_t*>( const_cast<void*>( staged_stacks_[ region ] ) ),
                    static_cast<std::int64_t>( regions[ region ].expert_bytes ) };
            }

            return copy;
        }

        // One projection's codes or scales: where the device and host stacks start, and the bytes an expert takes.
        struct ExpertRegion
        {
            ITensor* device_stack;
            ITensor* host_stack;
            std::size_t expert_bytes;
        };

        std::array<ExpertRegion, 4> expertRegions() const noexcept requires kIsInt4
        {
            const auto hidden = static_cast<std::size_t>( config_.getHiddenSize() );
            const auto intermediate = static_cast<std::size_t>( config_.getExpertIntermediateSize() );
            const auto group = static_cast<std::size_t>( TWeightQuantization::kQuantizationGroupSize );

            // Codes are half a byte a weight; scales one __half a group.
            return { {
                { gate_up_projection_, host_gate_up_projection_, 2 * intermediate * hidden / 2 },
                { gate_up_scales_, host_gate_up_scales_, 2 * intermediate * ( hidden / group ) * sizeof( __half ) },
                { down_projection_, host_down_projection_, hidden * intermediate / 2 },
                { down_scales_, host_down_scales_, hidden * ( intermediate / group ) * sizeof( __half ) } } };
        }

        dim_t hostExperts() const noexcept requires kIsInt4
        {
            const dim_t gate_up_codes = 2 * config_.getExpertIntermediateSize() * ( config_.getHiddenSize() / 2 );

            return host_gate_up_projection_ ? host_gate_up_projection_->size() / gate_up_codes : 0;
        }

        // A device row and a host row that change places.
        struct RowExchange
        {
            dim_t device_row;
            dim_t host_row;
        };

        // Swap the bytes of every pair of rows in every region, through @p exchange, in stream order. All the copies one
        // way go before any the other: a stream waits some 18 us where its copies change direction, longer than a
        // region takes to cross the link. No row is in two pairs.
        void exchangeExperts( std::span<const RowExchange> exchanges, std::byte* exchange, cudaStream_t stream ) requires kIsInt4
        {
            const auto regions = expertRegions();

            const auto copyEach = [&]( const auto& copyOne )
            {
                std::size_t offset = 0;

                for ( const RowExchange& pair : exchanges )
                {
                    for ( const ExpertRegion& region : regions )
                    {
                        std::byte* on_device = static_cast<std::byte*>( region.device_stack->rawData() ) + static_cast<std::size_t>( pair.device_row ) * region.expert_bytes;
                        std::byte* in_host = static_cast<std::byte*>( region.host_stack->rawData() ) + static_cast<std::size_t>( pair.host_row ) * region.expert_bytes;

                        copyOne( on_device, in_host, exchange + offset, region.expert_bytes );
                        offset += region.expert_bytes;
                    }
                }
            };

            copyEach( [&]( std::byte* on_device, std::byte*, std::byte* held, std::size_t bytes )
                { cudaCheckStatus( cudaMemcpyAsync( held, on_device, bytes, cudaMemcpyDeviceToDevice, stream ) ); } );
            copyEach( [&]( std::byte* on_device, std::byte* in_host, std::byte*, std::size_t bytes )
                { cudaCheckStatus( cudaMemcpyAsync( on_device, in_host, bytes, cudaMemcpyHostToDevice, stream ) ); } );
            copyEach( [&]( std::byte*, std::byte* in_host, std::byte* held, std::size_t bytes )
                { cudaCheckStatus( cudaMemcpyAsync( in_host, held, bytes, cudaMemcpyDeviceToHost, stream ) ); } );
        }

        const Int4ExpertRows* gateUpTable() const noexcept
        {
            return static_cast<const Int4ExpertRows*>( expert_table_.get() );
        }

        const Int4ExpertRows* downTable() const noexcept
        {
            return gateUpTable() + config_.getNumExperts();
        }

        const Int4ExpertRows* stagedGateUpTable() const noexcept
        {
            return gateUpTable() + 2 * config_.getNumExperts();
        }

        const Int4ExpertRows* stagedDownTable() const noexcept
        {
            return gateUpTable() + 3 * config_.getNumExperts();
        }

        /**
         * Each expert's place in whichever stack holds it, checked against the geometry, and copied to the device. A
         * bank all on the device gets each expert's place in its stack, the addresses its kernels computed before the
         * table, so its arithmetic is unchanged.
         */
        void writeExpertTable() requires kIsInt4
        {
            const dim_t experts = config_.getNumExperts();
            const dim_t hidden = config_.getHiddenSize();
            const dim_t intermediate = config_.getExpertIntermediateSize();
            const dim_t group = TWeightQuantization::kQuantizationGroupSize;

            // Codes are half a byte a weight; scales one __half a group.
            const dim_t gate_up_codes = 2 * intermediate * ( hidden / 2 );
            const dim_t gate_up_groups = 2 * intermediate * ( hidden / group );
            const dim_t down_codes = hidden * ( intermediate / 2 );
            const dim_t down_groups = hidden * ( intermediate / group );

            const dim_t host_experts = host_gate_up_projection_ ? host_gate_up_projection_->size() / gate_up_codes : 0;
            const dim_t device_experts = experts - host_experts;

            const auto stackHolds = [&]( const ITensor* gate_up, const ITensor* down, const ITensor* gate_up_scales,
                const ITensor* down_scales, dim_t held )
            {
                if ( held == 0 )
                {
                    return gate_up == nullptr || gate_up->size() == 0;
                }

                return gate_up && down && gate_up_scales && down_scales
                    && gate_up_scales->getDataType() == TWeightQuantization::kScaleDtype
                    && down_scales->getDataType() == TWeightQuantization::kScaleDtype
                    && gate_up->size() == held * gate_up_codes && down->size() == held * down_codes
                    && gate_up_scales->size() == held * gate_up_groups && down_scales->size() == held * down_groups;
            };

            std::vector<bool> slot_taken( static_cast<std::size_t>( experts ), false );
            bool slots_valid = slots_.empty() ? host_experts == 0 : std::ssize( slots_ ) == experts;

            for ( const dim_t slot : slots_ )
            {
                slots_valid = slots_valid && slot >= 0 && slot < experts && !slot_taken[ static_cast<std::size_t>( slot ) ];

                if ( slots_valid )
                {
                    slot_taken[ static_cast<std::size_t>( slot ) ] = true;
                }
            }

            if ( host_experts < 0 || host_experts > experts || !slots_valid
                 || !stackHolds( gate_up_projection_, down_projection_, gate_up_scales_, down_scales_, device_experts )
                 || ( host_experts > 0 && !stackHolds( host_gate_up_projection_, host_down_projection_,
                     host_gate_up_scales_, host_down_scales_, host_experts ) ) )
            {
                throw std::invalid_argument( std::format( "CudaMoeOp::build: the expert stacks ({} on the device, {} in "
                    "host memory) or their slots do not hold the configured {} experts", device_experts, host_experts, experts ) );
            }

            // The host stacks' copies in the staging slot, in the order the stacks are listed: gate_up codes, gate_up
            // scales, down codes, down scales. Empty when nothing is staged, and the staged table is the in-place one.
            std::vector<const void*> staged_stacks;
            staged_ = false;

            if ( staging_ && host_experts > 0 )
            {
                const std::array<CudaExpertStaging::Region, 4> regions{ {
                    { host_gate_up_projection_->rawData(), static_cast<std::size_t>( host_experts * gate_up_codes ) },
                    { host_gate_up_scales_->rawData(), static_cast<std::size_t>( host_experts * gate_up_groups ) * sizeof( __half ) },
                    { host_down_projection_->rawData(), static_cast<std::size_t>( host_experts * down_codes ) },
                    { host_down_scales_->rawData(), static_cast<std::size_t>( host_experts * down_groups ) * sizeof( __half ) } } };

                staged_stacks = staging_->addBank( staging_bank_, regions );
                std::ranges::copy( staged_stacks, staged_stacks_.begin() );
                staged_ = true;
            }

            std::vector<Int4ExpertRows> table( 4 * static_cast<std::size_t>( experts ) );

            for ( dim_t expert = 0; expert < experts; ++expert )
            {
                const dim_t slot = slots_.empty() ? expert : slots_[ static_cast<std::size_t>( expert ) ];
                const bool on_device = slot < device_experts;
                const dim_t row = on_device ? slot : slot - device_experts;

                ITensor* gate_up = on_device ? gate_up_projection_ : host_gate_up_projection_;
                ITensor* down = on_device ? down_projection_ : host_down_projection_;
                ITensor* gate_up_scales = on_device ? gate_up_scales_ : host_gate_up_scales_;
                ITensor* down_scales = on_device ? down_scales_ : host_down_scales_;

                const Int4ExpertRows gate_up_rows{
                    static_cast<const std::uint8_t*>( gate_up->rawData() ) + row * gate_up_codes,
                    static_cast<const __half*>( gate_up_scales->rawData() ) + row * gate_up_groups };
                const Int4ExpertRows down_rows{
                    static_cast<const std::uint8_t*>( down->rawData() ) + row * down_codes,
                    static_cast<const __half*>( down_scales->rawData() ) + row * down_groups };

                table[ static_cast<std::size_t>( expert ) ] = gate_up_rows;
                table[ static_cast<std::size_t>( experts + expert ) ] = down_rows;

                const bool in_slot = !on_device && staged_;

                table[ static_cast<std::size_t>( 2 * experts + expert ) ] = in_slot
                    ? Int4ExpertRows{
                        static_cast<const std::uint8_t*>( staged_stacks[ 0 ] ) + row * gate_up_codes,
                        static_cast<const __half*>( staged_stacks[ 1 ] ) + row * gate_up_groups }
                    : gate_up_rows;
                table[ static_cast<std::size_t>( 3 * experts + expert ) ] = in_slot
                    ? Int4ExpertRows{
                        static_cast<const std::uint8_t*>( staged_stacks[ 2 ] ) + row * down_codes,
                        static_cast<const __half*>( staged_stacks[ 3 ] ) + row * down_groups }
                    : down_rows;
            }

            if ( !expert_table_ )
            {
                void* table_memory = nullptr;
                const cudaError_t status = cudaMalloc( &table_memory, expertTableBytes() );

                if ( status != cudaSuccess )
                {
                    cudaDiscardLastError();

                    throw std::runtime_error( std::format(
                        "CudaMoeOp::build: the expert table's {} bytes: {}", expertTableBytes(), cudaGetErrorString( status ) ) );
                }

                expert_table_.reset( table_memory );

                if ( cudaMemset( expertUses(), 0, static_cast<std::size_t>( experts ) * sizeof( std::int32_t ) ) != cudaSuccess )
                {
                    cudaDiscardLastError();

                    throw std::runtime_error( "CudaMoeOp::build: clearing the expert use counts" );
                }
            }

            std::vector<std::int32_t> host_rows( static_cast<std::size_t>( experts ), -1 );

            for ( dim_t expert = 0; expert < experts && !slots_.empty(); ++expert )
            {
                const dim_t slot = slots_[ static_cast<std::size_t>( expert ) ];

                if ( slot >= device_experts )
                    host_rows[ static_cast<std::size_t>( expert ) ] = static_cast<std::int32_t>( slot - device_experts );
            }

            cudaError_t status = cudaMemcpy( expert_table_.get(), table.data(), rowsTableBytes(), cudaMemcpyHostToDevice );

            if ( status == cudaSuccess )
                status = cudaMemcpy( hostRowsTable(), host_rows.data(), host_rows.size() * sizeof( std::int32_t ), cudaMemcpyHostToDevice );

            if ( status != cudaSuccess )
            {
                cudaDiscardLastError();

                throw std::runtime_error( std::format( "CudaMoeOp::build: writing the expert table: {}", cudaGetErrorString( status ) ) );
            }
        }
    };
}
