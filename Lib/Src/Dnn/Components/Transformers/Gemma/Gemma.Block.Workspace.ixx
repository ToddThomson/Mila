/**
 * @file Gemma.Block.Workspace.ixx
 * @brief Transformer-owned shared activation slots for GemmaBlock and its feed-forward sublayer (pooling).
 *
 * One slot set serves every layer; the transformer owns it and accounts for it. A module of its own rather than
 * a partition of the block's, because the feed-forward sublayers take their slots from it too.
 */

export module Dnn.Components.GemmaBlockWorkspace;

import std;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.Components.GemmaConfig;
import Compute.DeviceAllocation;
import Compute.DeviceArena;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    // The element type of a slot's tensor, which prices it. Only a Tensor has one.
    template<typename TTensor>
    struct SlotDataType;

    template<TensorDataType TDataType, typename TMemoryResource>
    struct SlotDataType<Tensor<TDataType, TMemoryResource>>
    {
        static constexpr TensorDataType value = TDataType;
    };

    /**
     * @brief The geometry a slot is as wide as, taken at the wider of the two layer kinds.
     */
    enum class GemmaSlotWidth
    {
        Model,
        Hidden,
        GateUp,
        Query,
        KeyValue,
        PackedQkv,
        Experts,
        TopKExperts,
        ExpertGated
    };

    dim_t gemmaSlotWidth( GemmaSlotWidth width, const GemmaConfig& config )
    {
        const dim_t NH = config.getNumHeads();

        switch ( width )
        {
            case GemmaSlotWidth::Experts:
                return config.getNumExperts();

            case GemmaSlotWidth::TopKExperts:
                return config.getTopKExperts();

            // Each selected expert's gated activations, FP32.
            case GemmaSlotWidth::ExpertGated:
                return config.getTopKExperts() * config.getExpertHiddenDimension();

            case GemmaSlotWidth::Hidden:
                return config.getHiddenDimension();

            case GemmaSlotWidth::GateUp:
                return 2 * config.getHiddenDimension();

            case GemmaSlotWidth::Query:
                return NH * std::max( config.getHeadDim(), config.getGlobalHeadDim() );

            case GemmaSlotWidth::KeyValue:
                return std::max(
                    config.getNumKVHeads() * config.getHeadDim(),
                    config.getNumGlobalKVHeads() * config.getGlobalHeadDim() );

            case GemmaSlotWidth::PackedQkv:
            {
                // Global K=V layers drop the V section.
                const dim_t packed_local = ( NH + 2 * config.getNumKVHeads() ) * config.getHeadDim();
                const dim_t packed_global =
                    ( NH + ( config.keyEqualsValue() ? 1 : 2 ) * config.getNumGlobalKVHeads() ) * config.getGlobalHeadDim();

                return std::max( packed_local, packed_global );
            }

            case GemmaSlotWidth::Model:
            default:
                return config.getModelDim();
        }
    }

    /**
     * @brief Transformer-owned shared activation workspace for GemmaBlock (pooling).
     *
     * One slot per block-graph position, shared by every layer: the inference path
     * is strictly sequential, so exactly one block is live at a time and 47/48 of
     * per-layer retained activations are never read again. Slots are sized
     * [B, chunk, max(local, global) width]; components view prefixes (the GQA
     * workspace max-geometry convention). The single stream slot is alias-safe:
     * a block's input is last read at res_1 (mid-block) and only overwritten by
     * its own res_2 at block end.
     *
     * Every slot is in one block of memory. Attention's slots and the feed-forward's are never live together, so they
     * lie over one another after the two that both read: res_1's output, which the feed-forward and res_2 take, and
     * the stream.
     *
     * No slot holds anything between two passes, so the block is something else's to compute in there: a vision
     * tower's, before the blocks read the chunk that takes its image (GemmaTransformer).
     *
     * slots() is the one list of slots. The allocation, the bytes a built workspace holds and the bytes one
     * would take are all read from it, so a slot cannot be allocated without being priced.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    struct GemmaBlockWorkspace
    {
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;
        using ScratchTensorType = Tensor<TensorDataType::FP32, MR>;

        // Block-owned split scratch (written by split, read by the QK/V norms,
        // RoPE, and -- on global K=V layers -- v_norm reading the raw k projection).
        std::shared_ptr<TensorType> q;
        std::shared_ptr<TensorType> k;
        std::shared_ptr<TensorType> v;

        // Component output slots, one per graph position (prefill order).
        std::shared_ptr<TensorType> normed;      // input_norm out       [B, chunk, model_dim]
        std::shared_ptr<TensorType> qkv;         // qkv_proj out         [B, chunk, max packed QKV width]
        std::shared_ptr<TensorType> q_normed;    // q_norm out           [B, chunk, NH * max head_dim]
        std::shared_ptr<TensorType> k_normed;    // k_norm out           [B, chunk, max KV width]
        std::shared_ptr<TensorType> v_normed;    // v_norm out           [B, chunk, max KV width]
        std::shared_ptr<TensorType> attn;        // gqa prefill out      [B, chunk, NH * max head_dim]
        std::shared_ptr<TensorType> o;           // o_proj out           [B, chunk, model_dim]
        std::shared_ptr<TensorType> o_normed;    // post_attn_norm out   [B, chunk, model_dim]
        std::shared_ptr<TensorType> res1;        // res_1 out            [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_in;      // ffn.pre_norm out     [B, chunk, model_dim]
        std::shared_ptr<TensorType> gate_up;     // ffn.mlp.fc_gate_up   [B, chunk, 2 * hidden_dim]
        std::shared_ptr<TensorType> ffn_act;     // ffn.mlp.gate out     [B, chunk, hidden_dim]
        std::shared_ptr<TensorType> ffn_down;    // ffn.mlp.fc_down out  [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_normed;  // ffn.post_norm out    [B, chunk, model_dim]
        std::shared_ptr<TensorType> stream;      // res_2 out            [B, chunk, model_dim]

        // Routed feed-forward only; null on a dense model.
        std::shared_ptr<TensorType> ffn_dense_normed;  // ffn.dense_post_norm out    [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_router_normed; // ffn.router.norm out        [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_router_logits; // ffn.router.proj out        [B, chunk, experts]
        std::shared_ptr<TensorType> ffn_routing_weights;      // ffn.router weights  [B, chunk, top_k]
        std::shared_ptr<IndexTensorType> ffn_routing_indices; // ffn.router indices  [B, chunk, top_k]
        std::shared_ptr<TensorType> ffn_expert_in;     // ffn.experts_pre_norm out   [B, chunk, model_dim]
        std::shared_ptr<ScratchTensorType> ffn_expert_gated;  // ffn.experts gated   [B, chunk, top_k * expert_hidden]
        std::shared_ptr<TensorType> ffn_experts;       // ffn.experts out            [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_expert_normed; // ffn.experts_post_norm out  [B, chunk, model_dim]
        std::shared_ptr<TensorType> ffn_sum;           // ffn.sum out                [B, chunk, model_dim]

        std::shared_ptr<DeviceArena> block;            // every slot's memory

        /// Which slots are live together: Shared ones throughout a block, the others while their half of it runs.
        enum class SlotGroup : std::uint8_t { Shared, Attention, FeedForward };

        /**
         * @brief One slot: its geometry, and the member it fills, bound by slot<>().
         *
         * The member is reached through functions rather than held as a pointer to member, because the slots
         * are not all one tensor type and a member pointer's type names the tensor's.
         */
        struct Slot
        {
            GemmaSlotWidth width;
            const char* name;
            SlotGroup group;
            bool routed_only;
            void ( *place )( GemmaBlockWorkspace&, DeviceId, const shape_t&, const std::string&, std::shared_ptr<DeviceArena> );
            std::size_t ( *bytes )( dim_t elements );
        };

        // Allocation order.
        static constexpr std::array<Slot, 28> slots()
        {
            return { {
                slot<&GemmaBlockWorkspace::res1>( GemmaSlotWidth::Model, "res1", SlotGroup::Shared ),
                slot<&GemmaBlockWorkspace::stream>( GemmaSlotWidth::Model, "stream", SlotGroup::Shared ),
                slot<&GemmaBlockWorkspace::q>( GemmaSlotWidth::Query, "q", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::k>( GemmaSlotWidth::KeyValue, "k", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::v>( GemmaSlotWidth::KeyValue, "v", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::normed>( GemmaSlotWidth::Model, "normed", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::qkv>( GemmaSlotWidth::PackedQkv, "qkv", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::q_normed>( GemmaSlotWidth::Query, "q_normed", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::k_normed>( GemmaSlotWidth::KeyValue, "k_normed", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::v_normed>( GemmaSlotWidth::KeyValue, "v_normed", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::attn>( GemmaSlotWidth::Query, "attn", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::o>( GemmaSlotWidth::Model, "o", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::o_normed>( GemmaSlotWidth::Model, "o_normed", SlotGroup::Attention ),
                slot<&GemmaBlockWorkspace::ffn_in>( GemmaSlotWidth::Model, "ffn_in", SlotGroup::FeedForward ),
                slot<&GemmaBlockWorkspace::gate_up>( GemmaSlotWidth::GateUp, "gate_up", SlotGroup::FeedForward ),
                slot<&GemmaBlockWorkspace::ffn_act>( GemmaSlotWidth::Hidden, "ffn_act", SlotGroup::FeedForward ),
                slot<&GemmaBlockWorkspace::ffn_down>( GemmaSlotWidth::Model, "ffn_down", SlotGroup::FeedForward ),
                slot<&GemmaBlockWorkspace::ffn_normed>( GemmaSlotWidth::Model, "ffn_normed", SlotGroup::FeedForward ),
                slot<&GemmaBlockWorkspace::ffn_dense_normed>( GemmaSlotWidth::Model, "ffn_dense_normed", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_router_normed>( GemmaSlotWidth::Model, "ffn_router_normed", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_router_logits>( GemmaSlotWidth::Experts, "ffn_router_logits", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_routing_weights>( GemmaSlotWidth::TopKExperts, "ffn_routing_weights", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_routing_indices>( GemmaSlotWidth::TopKExperts, "ffn_routing_indices", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_expert_in>( GemmaSlotWidth::Model, "ffn_expert_in", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_expert_gated>( GemmaSlotWidth::ExpertGated, "ffn_expert_gated", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_experts>( GemmaSlotWidth::Model, "ffn_experts", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_expert_normed>( GemmaSlotWidth::Model, "ffn_expert_normed", SlotGroup::FeedForward, true ),
                slot<&GemmaBlockWorkspace::ffn_sum>( GemmaSlotWidth::Model, "ffn_sum", SlotGroup::FeedForward, true ),
            } };
        }

        static bool allocates( const Slot& slot, const GemmaConfig& config ) noexcept
        {
            return !slot.routed_only || config.hasMixtureOfExperts();
        }

        /// The bytes one group's slots take, placed one after another.
        static std::size_t groupBytes( SlotGroup group, const GemmaConfig& config, dim_t B, dim_t prefill_chunk )
        {
            std::size_t bytes = 0;

            for ( const Slot& slot : slots() )
            {
                if ( slot.group == group && allocates( slot, config ) )
                    bytes += arenaPlacedBytes( slot.bytes( B * prefill_chunk * gemmaSlotWidth( slot.width, config ) ) );
            }

            return bytes;
        }

        /// The bytes of the block: the shared slots', and the larger half's after them.
        static std::size_t blockBytes( const GemmaConfig& config, dim_t B, dim_t prefill_chunk )
        {
            return groupBytes( SlotGroup::Shared, config, B, prefill_chunk )
                + std::max( groupBytes( SlotGroup::Attention, config, B, prefill_chunk ),
                    groupBytes( SlotGroup::FeedForward, config, B, prefill_chunk ) );
        }

        /**
         * @brief Bytes the workspace for this config would occupy, allocating nothing: of a block of at least @p least,
         *        for what else computes in it.
         */
        static std::size_t requiredBytes( const GemmaConfig& config, dim_t B, dim_t prefill_chunk, std::size_t granularity,
            std::size_t least = 0 )
        {
            return occupiedDeviceBytes( std::max( blockBytes( config, B, prefill_chunk ), least ), granularity );
        }

        std::size_t deviceStorageBytes() const
        {
            return block ? occupiedDeviceBytes( block->capacity(), allocationGranularity( stream->getDeviceId() ) ) : 0;
        }

    private:

        template<auto TMember>
        static constexpr Slot slot( GemmaSlotWidth width, const char* name, SlotGroup group, bool routed_only = false )
        {
            using SlotTensorType =
                typename std::remove_cvref_t<decltype( std::declval<GemmaBlockWorkspace&>().*TMember )>::element_type;

            return {
                width, name, group, routed_only,
                []( GemmaBlockWorkspace& workspace, DeviceId device, const shape_t& shape, const std::string& tensor_name,
                    std::shared_ptr<DeviceArena> arena )
                {
                    workspace.*TMember = std::make_shared<SlotTensorType>( device, shape, tensor_name, std::move( arena ) );
                },
                []( dim_t elements )
                {
                    return storageBytes<SlotDataType<SlotTensorType>::value>( elements );
                } };
        }
    };

    /**
     * @brief Allocate the shared block workspace: one block, the Shared slots at its front and the two halves' over one
     *        another after them.
     *
     * Lives beside the struct because the transformer is not the only caller: a layer-streamed parity
     * harness holds one block at a time and must measure the geometry the model builds, not a copy of it.
     * The block has at least @p least bytes, for what else computes in it.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    GemmaBlockWorkspace<TDeviceType, TPrecision> makeGemmaBlockWorkspace(
        const GemmaConfig& config, DeviceId device, dim_t B, dim_t prefill_chunk, const std::string& name_prefix,
        std::size_t least = 0 )
    {
        using Workspace = GemmaBlockWorkspace<TDeviceType, TPrecision>;
        using Group = typename Workspace::SlotGroup;

        Workspace workspace;
        workspace.block = std::make_shared<DeviceArena>( std::make_unique<typename Workspace::MR>( device.index ),
            std::max( Workspace::blockBytes( config, B, prefill_chunk ), least ), name_prefix + "block" );

        const auto placeGroup = [&]( Group group )
        {
            for ( const auto& slot : Workspace::slots() )
            {
                if ( slot.group == group && Workspace::allocates( slot, config ) )
                {
                    slot.place( workspace, device, shape_t{ B, prefill_chunk, gemmaSlotWidth( slot.width, config ) },
                        name_prefix + slot.name, workspace.block );
                }
            }
        };

        placeGroup( Group::Shared );
        const std::size_t after_shared = workspace.block->usedBytes();
        placeGroup( Group::Attention );

        workspace.block->restart( after_shared );
        placeGroup( Group::FeedForward );

        return workspace;
    }
}
