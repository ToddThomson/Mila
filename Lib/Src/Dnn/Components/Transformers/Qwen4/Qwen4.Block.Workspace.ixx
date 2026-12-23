/**
 * @file Qwen4.Block.Workspace.ixx
 * @brief Transformer-owned shared activation slots for both Qwen 4 block kinds and their feed-forward (pooling).
 *
 * A module of its own: the two blocks, the feed-forward and the transformer all name it.
 */

export module Dnn.Components.Qwen4BlockWorkspace;

import std;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.Component;
import Dnn.Components.Qwen4Config;
import Compute.DeviceAllocation;
import Compute.DeviceArena;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    // The element type of a slot's tensor, which prices it.
    template<typename TTensor>
    struct Qwen4SlotDataType;

    template<TensorDataType TDataType, typename TMemoryResource>
    struct Qwen4SlotDataType<Tensor<TDataType, TMemoryResource>>
    {
        static constexpr TensorDataType value = TDataType;
    };

    /**
     * @brief Transformer-owned shared activation workspace for Qwen4AttentionBlock and Qwen4DeltaNetBlock (pooling).
     *
     * One slot per graph position, shared by every layer of both kinds: inference is strictly sequential, so one block
     * is live at a time and no layer's activations are read after its block returns. Slots are [B, chunk, width] and a
     * component views a prefix. The two gated residuals of a block share every slot but their outputs: the first's
     * write gates are spent by its inject() before the second's read() overwrites them. `stream`, a block's output, is
     * the next block's input and is alias-safe for the same reason as Qwen 3.8's: a block last reads its input at the
     * first residual's inject(), and only the second's inject() at block end writes `stream`.
     *
     * Four groups of slots are never live together and lie over one another in one arena, as large as the largest: the
     * attention mixer's with its indexer, the DeltaNet mixer's, the feed-forward's, and the per-layer embedding's, which
     * runs before its block. What passes between them -- the residuals', and the mixer's output -- is in none of them,
     * nor is the embedding's output, which is its own.
     *
     * slots() is the one list of slots. The allocation, the bytes a built workspace holds and the bytes one would take
     * are all read from it, so a slot cannot be allocated without being priced. A slot the config has no use for, an
     * indexer's or an embedding's, is null.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    struct Qwen4BlockWorkspace
    {
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using IndexTensorType = Tensor<TensorDataType::INT32, MR>;
        using ScratchTensorType = Tensor<TensorDataType::FP32, MR>;

        // Both gated residuals: their children's outputs and owned buffers, then each one's output.
        std::shared_ptr<TensorType> residual_normed;       // norm out             [B, chunk, n * H]
        std::shared_ptr<TensorType> residual_down;         // fc_down out          [B, chunk, rank]
        std::shared_ptr<TensorType> residual_activated;    // activated down       [B, chunk, rank]
        std::shared_ptr<TensorType> residual_up;           // fc_up out            [B, chunk, n * H]
        std::shared_ptr<TensorType> sublayer_input;        // read() out           [B, chunk, H]
        std::shared_ptr<TensorType> residual_raw_weights;  // fc_inject out        [B, chunk, n]
        std::shared_ptr<TensorType> residual_weights;      // write gates          [B, chunk, n]
        std::shared_ptr<TensorType> after_mixer;           // attn_residual out    [B, chunk, n * H]
        std::shared_ptr<TensorType> stream;                // mlp_residual out     [B, chunk, n * H]

        // The mixer's output projection, either kind.
        std::shared_ptr<TensorType> mixer_output;          // fc_o_proj / fc_out_proj out [B, chunk, H]

        // Attention mixer.
        std::shared_ptr<TensorType> qkv;                   // fc_qkv_proj out      [B, chunk, packed QKV + gate]
        std::shared_ptr<TensorType> query_gate;            // split               [B, chunk, 2 * q width]
        std::shared_ptr<TensorType> query;                 // split               [B, chunk, q width]
        std::shared_ptr<TensorType> gate;                  // split               [B, chunk, q width]
        std::shared_ptr<TensorType> key;                   // split               [B, chunk, kv width]
        std::shared_ptr<TensorType> value;                 // split               [B, chunk, kv width]
        std::shared_ptr<TensorType> query_normed;          // q_norm out           [B, chunk, q width]
        std::shared_ptr<TensorType> key_normed;            // k_norm out           [B, chunk, kv width]
        std::shared_ptr<TensorType> attended;              // gqa prefill out      [B, chunk, q width]
        std::shared_ptr<TensorType> attention_gated;       // output_gate out      [B, chunk, q width]
        std::shared_ptr<TensorType> indexer_projected;     // indexer.fc_qk_proj   [B, chunk, (heads + 1) * dim]
        std::shared_ptr<TensorType> indexer_query_normed;  // indexer.q_norm out   [B, chunk, heads * dim]
        std::shared_ptr<TensorType> indexer_query;         // split                [B, chunk, heads * dim]
        std::shared_ptr<TensorType> indexer_keys;          // split                [B, chunk, dim]
        std::shared_ptr<ScratchTensorType> indexer_scores; // a pass of scores     [QsaIndexerConfig::getScoreElements]
        std::shared_ptr<IndexTensorType> indexer_selected; // indexer out          [B, chunk, selection width]

        // Gated DeltaNet mixer.
        std::shared_ptr<TensorType> deltanet_query_key;    // fc_in_proj_qk out    [B, chunk, 2 * key width]
        std::shared_ptr<TensorType> deltanet_value;        // fc_in_proj_v out     [B, chunk, value width]
        std::shared_ptr<TensorType> deltanet_z;            // fc_in_proj_z out     [B, chunk, value width]
        std::shared_ptr<TensorType> deltanet_a;            // fc_in_proj_a out     [B, chunk, value heads]
        std::shared_ptr<TensorType> deltanet_b;            // fc_in_proj_b out     [B, chunk, value heads]
        std::shared_ptr<TensorType> convolved_query_key;   // conv_qk out          [B, chunk, 2 * key width]
        std::shared_ptr<TensorType> convolved_value;       // conv_v out           [B, chunk, value width]
        std::shared_ptr<TensorType> activated_query_key;   // conv_act_qk out      [B, chunk, 2 * key width]
        std::shared_ptr<TensorType> activated_value;       // conv_act_v out       [B, chunk, value width]
        std::shared_ptr<TensorType> deltanet_query;        // split               [B, chunk, key width]
        std::shared_ptr<TensorType> deltanet_key;          // split               [B, chunk, key width]
        std::shared_ptr<TensorType> core;                  // delta_rule out       [B, chunk, value width]
        std::shared_ptr<TensorType> core_normed;           // norm_gate out        [B, chunk, value width]
        std::shared_ptr<TensorType> deltanet_gated;        // output_gate out      [B, chunk, value width]

        // The feed-forward.
        std::shared_ptr<TensorType> router_logits;         // router.proj out      [B, chunk, experts]
        std::shared_ptr<TensorType> routing_weights;       // router weights       [B, chunk, top_k]
        std::shared_ptr<IndexTensorType> routing_indices;  // router indices       [B, chunk, top_k]
        std::shared_ptr<TensorType> experts_output;        // experts out          [B, chunk, H]
        std::shared_ptr<ScratchTensorType> expert_gated;   // experts gated, FP32  [B, chunk, top_k * expert hidden]
        std::shared_ptr<TensorType> shared_gate_up;        // shared.fc_gate_up    [B, chunk, 2 * shared hidden]
        std::shared_ptr<TensorType> shared_activated;      // shared gate out      [B, chunk, shared hidden]
        std::shared_ptr<TensorType> shared_down;           // shared.fc_down out   [B, chunk, H]
        std::shared_ptr<TensorType> ffn_output;            // shared_gate out      [B, chunk, H]

        // The per-layer embedding.
        std::shared_ptr<TensorType> embedding_key;          // ple.fc_key_proj out   [B, chunk, n * H]
        std::shared_ptr<TensorType> embedding_value;        // ple.fc_value_proj out [B, chunk, H]
        std::shared_ptr<TensorType> embedding_key_normed;   // ple.norm_key out      [B, chunk, n * H]
        std::shared_ptr<TensorType> embedding_query_normed; // ple.norm_query out    [B, chunk, n * H]
        std::shared_ptr<TensorType> embedding_gated;        // ple gate              [B, chunk, n * H]
        std::shared_ptr<TensorType> embedding_gated_normed; // ple.norm_conv out     [B, chunk, n * H]
        std::shared_ptr<TensorType> embedding_convolved;    // ple.conv out          [B, chunk, n * H]

        std::shared_ptr<DeviceArena> overlay;               // the four groups' memory

        /// Which slots are live together: Shared ones throughout a block, the others while their part of it runs.
        enum class SlotGroup : std::uint8_t { Shared, Attention, DeltaNet, FeedForward, Embedding };

        /**
         * @brief One slot: its width, and the member it fills, bound by slot<>().
         *
         * The member is reached through functions rather than held as a pointer to member, because the slots are not
         * all one tensor type and a member pointer's type names the tensor's.
         */
        struct Slot
        {
            dim_t ( *width )( const Qwen4Config& );
            const char* name;
            void ( *allocate )( Qwen4BlockWorkspace&, DeviceId, const shape_t&, const std::string&, std::shared_ptr<DeviceArena> );
            const ITensor* ( *tensor )( const Qwen4BlockWorkspace& );
            std::size_t ( *bytes )( dim_t elements );
            SlotGroup group;
            dim_t ( *elements )( const Qwen4Config&, dim_t B, dim_t chunk );    // in place of a width, or null

            /// [B, chunk, width], or one axis of elements(); no elements where the config does not use the slot.
            shape_t shape( const Qwen4Config& config, dim_t B, dim_t chunk ) const
            {
                return elements ? shape_t{ elements( config, B, chunk ) } : shape_t{ B, chunk, width( config ) };
            }

            std::size_t storageBytes( const Qwen4Config& config, dim_t B, dim_t chunk ) const
            {
                return bytes( elementCount( shape( config, B, chunk ) ) );
            }
        };

        // Allocation order.
        static constexpr std::array<Slot, 56> slots()
        {
            using C = const Qwen4Config&;

            return { {
                slot<&Qwen4BlockWorkspace::residual_normed>( []( C c ) { return c.getStreamWidth(); }, "residual_normed" ),
                slot<&Qwen4BlockWorkspace::residual_down>( []( C c ) { return c.getStreamRank(); }, "residual_down" ),
                slot<&Qwen4BlockWorkspace::residual_activated>( []( C c ) { return c.getStreamRank(); }, "residual_activated" ),
                slot<&Qwen4BlockWorkspace::residual_up>( []( C c ) { return c.getStreamWidth(); }, "residual_up" ),
                slot<&Qwen4BlockWorkspace::sublayer_input>( []( C c ) { return c.getModelDim(); }, "sublayer_input" ),
                slot<&Qwen4BlockWorkspace::residual_raw_weights>( []( C c ) { return c.getStreams(); }, "residual_raw_weights" ),
                slot<&Qwen4BlockWorkspace::residual_weights>( []( C c ) { return c.getStreams(); }, "residual_weights" ),
                slot<&Qwen4BlockWorkspace::after_mixer>( []( C c ) { return c.getStreamWidth(); }, "after_mixer" ),
                slot<&Qwen4BlockWorkspace::stream>( []( C c ) { return c.getStreamWidth(); }, "stream" ),
                slot<&Qwen4BlockWorkspace::mixer_output>( []( C c ) { return c.getModelDim(); }, "mixer_output" ),
                slot<&Qwen4BlockWorkspace::qkv>( []( C c ) { return c.getPackedQKVWidth(); }, "qkv", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::query_gate>( []( C c ) { return 2 * c.getQProjectionWidth(); }, "query_gate", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::query>( []( C c ) { return c.getQProjectionWidth(); }, "query", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::gate>( []( C c ) { return c.getQProjectionWidth(); }, "gate", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::key>( []( C c ) { return c.getKVProjectionWidth(); }, "key", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::value>( []( C c ) { return c.getKVProjectionWidth(); }, "value", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::query_normed>( []( C c ) { return c.getQProjectionWidth(); }, "query_normed", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::key_normed>( []( C c ) { return c.getKVProjectionWidth(); }, "key_normed", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::attended>( []( C c ) { return c.getQProjectionWidth(); }, "attended", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::attention_gated>( []( C c ) { return c.getQProjectionWidth(); }, "attention_gated", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_projected>(
                    []( C c ) -> dim_t { return c.hasIndexer() ? ( c.getIndexerConfig().getNumHeads() + 1 ) * c.getIndexerConfig().getHeadDim() : 0; }, "indexer_projected", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_query_normed>(
                    []( C c ) -> dim_t { return c.hasIndexer() ? c.getIndexerConfig().getNumHeads() * c.getIndexerConfig().getHeadDim() : 0; }, "indexer_query_normed", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_query>(
                    []( C c ) -> dim_t { return c.hasIndexer() ? c.getIndexerConfig().getNumHeads() * c.getIndexerConfig().getHeadDim() : 0; }, "indexer_query", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_keys>(
                    []( C c ) -> dim_t { return c.hasIndexer() ? c.getIndexerConfig().getHeadDim() : 0; }, "indexer_keys", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_selected>(
                    []( C c ) -> dim_t { return c.getSelectedKeys(); }, "indexer_selected", SlotGroup::Attention ),
                slot<&Qwen4BlockWorkspace::indexer_scores>( nullptr, "indexer_scores", SlotGroup::Attention,
                    []( C c, dim_t B, dim_t chunk ) -> dim_t { return c.hasIndexer() ? c.getIndexerConfig().getScoreElements( B, chunk ) : 0; } ),
                slot<&Qwen4BlockWorkspace::deltanet_query_key>( []( C c ) { return 2 * c.getDeltaNetKeyWidth(); }, "deltanet_query_key", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_value>( []( C c ) { return c.getDeltaNetValueWidth(); }, "deltanet_value", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_z>( []( C c ) { return c.getDeltaNetValueWidth(); }, "deltanet_z", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_a>( []( C c ) { return c.getLinearNumValueHeads(); }, "deltanet_a", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_b>( []( C c ) { return c.getLinearNumValueHeads(); }, "deltanet_b", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::convolved_query_key>( []( C c ) { return 2 * c.getDeltaNetKeyWidth(); }, "convolved_query_key", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::convolved_value>( []( C c ) { return c.getDeltaNetValueWidth(); }, "convolved_value", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::activated_query_key>( []( C c ) { return 2 * c.getDeltaNetKeyWidth(); }, "activated_query_key", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::activated_value>( []( C c ) { return c.getDeltaNetValueWidth(); }, "activated_value", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_query>( []( C c ) { return c.getDeltaNetKeyWidth(); }, "deltanet_query", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_key>( []( C c ) { return c.getDeltaNetKeyWidth(); }, "deltanet_key", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::core>( []( C c ) { return c.getDeltaNetValueWidth(); }, "core", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::core_normed>( []( C c ) { return c.getDeltaNetValueWidth(); }, "core_normed", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::deltanet_gated>( []( C c ) { return c.getDeltaNetValueWidth(); }, "deltanet_gated", SlotGroup::DeltaNet ),
                slot<&Qwen4BlockWorkspace::router_logits>( []( C c ) { return c.getNumExperts(); }, "router_logits", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::routing_weights>( []( C c ) { return c.getTopKExperts(); }, "routing_weights", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::routing_indices>( []( C c ) { return c.getTopKExperts(); }, "routing_indices", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::experts_output>( []( C c ) { return c.getModelDim(); }, "experts_output", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::expert_gated>(
                    []( C c ) { return c.getTopKExperts() * c.getExpertHiddenDimension(); }, "expert_gated", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::shared_gate_up>( []( C c ) { return 2 * c.getSharedExpertHiddenDimension(); }, "shared_gate_up", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::shared_activated>( []( C c ) { return c.getSharedExpertHiddenDimension(); }, "shared_activated", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::shared_down>( []( C c ) { return c.getModelDim(); }, "shared_down", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::ffn_output>( []( C c ) { return c.getModelDim(); }, "ffn_output", SlotGroup::FeedForward ),
                slot<&Qwen4BlockWorkspace::embedding_key>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_key", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_value>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getModelDim() : 0; }, "embedding_value", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_key_normed>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_key_normed", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_query_normed>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_query_normed", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_gated>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_gated", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_gated_normed>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_gated_normed", SlotGroup::Embedding ),
                slot<&Qwen4BlockWorkspace::embedding_convolved>(
                    []( C c ) -> dim_t { return embeds( c ) ? c.getStreamWidth() : 0; }, "embedding_convolved", SlotGroup::Embedding ),
            } };
        }

        /// The bytes of the arena the groups lie over one another in: the largest group's.
        static std::size_t overlayBytes( const Qwen4Config& config, dim_t B, dim_t prefill_chunk )
        {
            std::size_t largest = 0;

            for ( const SlotGroup group : kOverlaidGroups )
            {
                std::size_t bytes = 0;

                for ( const Slot& slot : slots() )
                {
                    if ( slot.group == group )
                        bytes += arenaPlacedBytes( slot.storageBytes( config, B, prefill_chunk ) );
                }

                largest = std::max( largest, bytes );
            }

            return largest;
        }

        /**
         * @brief Bytes the workspace for this config would occupy, allocating nothing.
         */
        static std::size_t requiredBytes( const Qwen4Config& config, dim_t B, dim_t prefill_chunk, std::size_t granularity )
        {
            std::size_t bytes = occupiedDeviceBytes( overlayBytes( config, B, prefill_chunk ), granularity );

            for ( const Slot& slot : slots() )
            {
                if ( slot.group == SlotGroup::Shared )
                    bytes += occupiedDeviceBytes( slot.storageBytes( config, B, prefill_chunk ), granularity );
            }

            return bytes;
        }

        std::size_t deviceStorageBytes() const
        {
            if ( !residual_normed )
                return 0;

            std::size_t total = overlay ? occupiedDeviceBytes( overlay->capacity(), allocationGranularity( residual_normed->getDeviceId() ) ) : 0;

            for ( const Slot& slot : slots() )
            {
                if ( const ITensor* tensor = slot.tensor( *this ); tensor && slot.group == SlotGroup::Shared )
                    total += occupiedTensorBytes( *tensor );
            }

            return total;
        }

        static constexpr std::array kOverlaidGroups{ SlotGroup::Attention, SlotGroup::DeltaNet, SlotGroup::FeedForward, SlotGroup::Embedding };

    private:

        template<auto TMember>
        static constexpr Slot slot( dim_t ( *width )( const Qwen4Config& ), const char* name, SlotGroup group = SlotGroup::Shared,
            dim_t ( *elements )( const Qwen4Config&, dim_t, dim_t ) = nullptr )
        {
            using SlotTensorType =
                typename std::remove_cvref_t<decltype( std::declval<Qwen4BlockWorkspace&>().*TMember )>::element_type;

            return {
                width, name,
                []( Qwen4BlockWorkspace& workspace, DeviceId device, const shape_t& shape, const std::string& tensor_name,
                    std::shared_ptr<DeviceArena> arena )
                {
                    workspace.*TMember = std::make_shared<SlotTensorType>( device, shape, tensor_name, std::move( arena ) );
                },
                []( const Qwen4BlockWorkspace& workspace ) -> const ITensor*
                {
                    return ( workspace.*TMember ).get();
                },
                []( dim_t count )
                {
                    return Mila::Dnn::storageBytes<Qwen4SlotDataType<SlotTensorType>::value>( count );
                },
                group, elements };
        }

        static dim_t elementCount( const shape_t& shape )
        {
            dim_t count = 1;

            for ( const dim_t extent : shape )
                count *= extent;

            return count;
        }

        static bool embeds( const Qwen4Config& config )
        {
            return !config.getPerLayerEmbeddingLayers().empty();
        }
    };

    /**
     * @brief Allocate the shared block workspace: a tensor for each Shared slot, and one arena the groups are placed over
     *        one another in.
     *
     * Beside the struct because the transformer is not the only caller: a harness that builds blocks itself measures
     * the geometry the model builds, not a copy of it.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    Qwen4BlockWorkspace<TDeviceType, TPrecision> makeQwen4BlockWorkspace(
        const Qwen4Config& config, DeviceId device, dim_t B, dim_t prefill_chunk, const std::string& name_prefix )
    {
        using Workspace = Qwen4BlockWorkspace<TDeviceType, TPrecision>;

        Workspace workspace;

        using Group = typename Workspace::SlotGroup;

        auto allocateGroup = [&]( Group group, const std::shared_ptr<DeviceArena>& arena )
        {
            for ( const auto& slot : Workspace::slots() )
            {
                if ( slot.group == group && slot.storageBytes( config, B, prefill_chunk ) > 0 )
                    slot.allocate( workspace, device, slot.shape( config, B, prefill_chunk ), name_prefix + slot.name, arena );
            }
        };

        allocateGroup( Group::Shared, nullptr );

        workspace.overlay = std::make_shared<DeviceArena>( std::make_unique<typename Workspace::MR>( device.index ),
            Workspace::overlayBytes( config, B, prefill_chunk ), name_prefix + "overlay" );

        for ( const Group group : Workspace::kOverlaidGroups )
        {
            workspace.overlay->restart();
            allocateGroup( group, workspace.overlay );
        }

        return workspace;
    }
}
