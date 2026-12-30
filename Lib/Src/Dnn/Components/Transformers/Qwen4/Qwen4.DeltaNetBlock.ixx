/**
 * @file Qwen4.DeltaNetBlock.ixx
 * @brief Qwen 4 Gated DeltaNet decoder block over the n-stream residual state (inference: prefill + decode).
 */

export module Dnn.Components.Qwen4DeltaNetBlock;

import std;
export import Dnn.Components.Qwen4Config;
export import Dnn.Components.ITransformerBlock;

import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.ActivationType;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.GqaState;
import Compute.Observation;
import Dnn.Components.RmsNorm;
import Dnn.Components.Linear;
import Dnn.Components.Activation;
import Dnn.Components.AttentionOutputGate;
import Dnn.Components.CausalConv1d;
import Dnn.Components.GatedDeltaRule;
import Dnn.Components.GatedResidual;
import Dnn.Components.PerLayerEmbedding;
import Dnn.Components.EmbeddingTableResidency;
import Dnn.Components.MixtureOfExperts;
import Dnn.Components.Qwen4FeedForward;
import Dnn.Components.Qwen4BlockWorkspace;
import Dnn.Quantization.Weight.Policies;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Quant::Weight;

    /**
     * @brief One Qwen 4 Gated DeltaNet layer: two gated residuals around the DeltaNet mixer and the MoE feed-forward.
     *
     *   x = attn_residual.read( S );  S = attn_residual.inject( S, out_proj( gated_norm( delta_rule( ... ), z ) ) )
     *   x = mlp_residual.read( S );   S = mlp_residual.inject( S, ffn( x ) )
     *
     * The mixer is Qwen 3.8's (`QwenDeltaNetBlock`): q and k, v, z, a and b projected from x, the depthwise causal
     * convolutions with SiLU, the delta rule, the gated norm per value head with its raw weight, and out_proj. Qwen 4
     * reads the gated norm's activation from `output_gate_type` (Specifications/Dnn/Models/Qwen4/Qwen4.md 3.2); every Qwen 4 read sets
     * sigmoid. The gated residual's norm is the input norm, so the mixer has none of its own.
     *
     * Children carry the converter's names: fc_in_proj_qk, fc_in_proj_v, fc_in_proj_z, fc_in_proj_a, fc_in_proj_b,
     * conv_qk, conv_v, delta_rule, norm_gate, fc_out_proj, attn_residual, mlp_residual, ffn, and ple on a layer with a
     * per-layer embedding. The block builds and counts its per-layer embedding but does not run it: the embedding reads
     * the token ids, which the network holds, so the network runs it before the block's step.
     *
     * @tparam TExpertQuantization The routed bank's weight policy.
     * @tparam TGateActivation     The gated norm's activation on z.
     * @tparam TTableResidency     Where the per-layer embedding's n-gram table is held (NgramEmbedding).
     * @tparam TDenseQuantization  The weight policy of the layer's other projections; the gated residuals, the router, the
     *         indexer and the gates hold the activation precision (Dnn/Models/Qwen4/Qwen4-MoE.md 9, decision 2).
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision, WeightQuantPolicy TExpertQuantization = NoWeightQuant,
        ActivationType TGateActivation = ActivationType::Sigmoid,
        EmbeddingTableResidency TTableResidency = EmbeddingTableResidency::Device,
        WeightQuantPolicy TDenseQuantization = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType> && expertBankImplements<TExpertQuantization>
    class Qwen4DeltaNetBlock : public CompositeComponent<TDeviceType, TPrecision>, public ITransformerBlock<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;

        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision, TDenseQuantization>;
        using ConvType = CausalConv1d<TDeviceType, TPrecision>;
        using ConvActivationType = Activation<TDeviceType, TPrecision, ActivationType::Silu>;
        using DeltaRuleType = GatedDeltaRule<TDeviceType, TPrecision>;
        using OutputGateType = AttentionOutputGate<TDeviceType, TPrecision, TGateActivation>;
        using ResidualType = GatedResidual<TDeviceType, TPrecision>;
        using FeedForwardType = Qwen4FeedForward<TDeviceType, TPrecision, TExpertQuantization, TDenseQuantization>;
        using PerLayerEmbeddingType = PerLayerEmbedding<TDeviceType, TPrecision, TTableResidency>;

        /**
         * @param name The block's name; its children are named under it as the converter names them.
         * @param config The network's geometry.
         * @param layer The block's index in the network, which decides whether it holds a per-layer embedding.
         * @param device_id The device to build on, or none to take the parent's.
         */
        explicit Qwen4DeltaNetBlock( const std::string& name, const Qwen4Config& config, dim_t layer,
            std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config ), layer_( layer )
        {
            config_.validate();

            this->placeParametersInOneAllocation();

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "Qwen4DeltaNetBlock: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~Qwen4DeltaNetBlock() override = default;

        // ====================================================================
        // ITransformerBlock -- inference path
        // ====================================================================

        /// @param input [B, T, n * H], the residual state.
        /// @param position_offset Position of the first row; the rows before it are in the carried state.
        TensorType& prefill( const TensorType& input, dim_t position_offset ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4DeltaNetBlock::prefill: must be built before prefill()." );

            auto& output = run( input, input.shape()[ 0 ], input.shape()[ 1 ], position_offset, false );

            this->publish( ComputePass::Prefill, "output", output );

            return output;
        }

        TensorType& decode( const TensorType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4DeltaNetBlock::decode: must be built before decode()." );

            auto& output = run( input, input.shape()[ 0 ], 1, position, true );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /**
         * @brief decode() for T tokens in a row from @p position (Gemma4Mtp.md 4.7), T up to 8: every projection through
         *        Linear::decode, the convolutions and the recurrence over the tokens in order.
         *
         * More than one may yet be rejected, so they leave the convolutions' rows and the recurrent state as they were,
         * and advanceState() takes in the ones that stay. One token advances them as decode() does.
         */
        TensorType& decodeTokens( const TensorType& input, dim_t position ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error( "Qwen4DeltaNetBlock::decodeTokens: must be built before decodeTokens()." );

            const dim_t tokens = input.shape()[ 1 ];
            auto& output = run( input, input.shape()[ 0 ], tokens, position, true, tokens == 1 );

            this->publish( ComputePass::Decode, "output", output );

            return output;
        }

        /// Advance the convolutions' rows and the recurrent state over the first @p tokens of the last decodeTokens()
        /// of several. The per-layer embedding's state is the network's to advance, as the embedding is its to run.
        void advanceState( dim_t tokens )
        {
            requireStatefulChildren( "advanceState" );

            conv_qk_->advanceState( tokens );
            conv_v_->advanceState( tokens );
            delta_rule_->advanceState( tokens );
        }

        /// No-op: the block has no grouped-query attention.
        void setState( const GqaState& ) override
        {
        }

        /// False: the mixer's memory is a recurrent state, not a key/value cache.
        bool supportsKvCache() const noexcept override
        {
            return false;
        }

        /// Start a new generation session: drop the recurrent state and both convolution windows.
        void resetKvCache() override
        {
            if ( delta_rule_ )
                delta_rule_->resetState();

            if ( conv_qk_ )
                conv_qk_->resetState();

            if ( conv_v_ )
                conv_v_->resetState();
        }

        /// Always false: a recurrent state is a summary of every position, so a suffix cannot be dropped from it.
        bool rewindKvCache( dim_t, dim_t ) override
        {
            return false;
        }

        /**
         * @brief Everything the block carries between chunks: both convolution windows and the recurrent state.
         *
         * Restoring the mixer alone would leave each window describing tokens the mixer no longer has seen.
         */
        struct StateSnapshot
        {
            typename ConvType::StateSnapshot query_key_window;
            typename ConvType::StateSnapshot value_window;
            typename DeltaRuleType::StateSnapshot recurrent;
        };

        /// Snapshots sized for the built geometry. Allocates; hold them and reuse them.
        StateSnapshot makeStateSnapshot() const
        {
            requireStatefulChildren( "makeStateSnapshot" );

            return StateSnapshot{ conv_qk_->makeStateSnapshot(), conv_v_->makeStateSnapshot(), delta_rule_->makeStateSnapshot() };
        }

        /// Ordered on the stream: the host may read or free @p destination once it synchronizes.
        void snapshotState( StateSnapshot& destination ) const
        {
            requireStatefulChildren( "snapshotState" );

            conv_qk_->snapshotState( destination.query_key_window );
            conv_v_->snapshotState( destination.value_window );
            delta_rule_->snapshotState( destination.recurrent );
        }

        /// Ordered on the stream: @p source is the copy's until it synchronizes.
        void restoreState( const StateSnapshot& source )
        {
            requireStatefulChildren( "restoreState" );

            conv_qk_->restoreState( source.query_key_window );
            conv_v_->restoreState( source.value_window );
            delta_rule_->restoreState( source.recurrent );
        }

        /// The three pieces a snapshot holds, as their FP32 bytes, then the per-layer embedding's history and window;
        /// nothing for an empty conversation.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const override
        {
            if ( cached_length == 0 )
                return 0;

            return mixerStateBytes() + embeddingStateBytes( cached_length );
        }

        void copyStateOut( dim_t cached_length, std::span<std::byte> destination ) override
        {
            requireStateBytes( destination.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            StateSnapshot& transfer = transferSnapshot();
            snapshotState( transfer );
            this->synchronize();

            std::byte* out = destination.data();

            for ( const auto* piece : snapshotPieces( transfer ) )
            {
                std::memcpy( out, piece->rawData(), pieceBytes( *piece ) );
                out += pieceBytes( *piece );
            }

            if ( auto embedding = perLayerEmbedding() )
                embedding->copyStateOut( cached_length, destination.subspan( mixerStateBytes() ) );
        }

        void copyStateIn( dim_t cached_length, std::span<const std::byte> source ) override
        {
            requireStateBytes( source.size(), stateBytes( cached_length ) );

            if ( cached_length == 0 )
                return;

            StateSnapshot& transfer = transferSnapshot();
            const std::byte* in = source.data();

            for ( auto* piece : snapshotPieces( transfer ) )
            {
                std::memcpy( piece->rawData(), in, pieceBytes( *piece ) );
                in += pieceBytes( *piece );
            }

            // Waited for, since the next conversation's state is staged through the same memory.
            restoreState( transfer );
            this->synchronize();

            if ( auto embedding = perLayerEmbedding() )
                embedding->copyStateIn( cached_length, source.subspan( mixerStateBytes() ) );
        }

        /**
         * @brief Take every activation but the per-layer embedding's from the transformer's workspace (pooling); before
         *        build(). A block without one allocates its own, as a harness that builds blocks itself does.
         */
        void installSharedWorkspace( const Qwen4BlockWorkspace<TDeviceType, TPrecision>& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "Qwen4DeltaNetBlock::installSharedWorkspace: must be called before build()" );

            workspace_ = workspace;
            workspace_installed_ = true;
        }

        // ====================================================================
        // Component interface
        // ====================================================================

        const ComponentType getType() const override
        {
            return ComponentType::Transformer;
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Prefill, ComputePass::Decode } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            for ( const auto& child : this->getComponents() )
                stats += child->getMemoryStats();

            // An installed workspace is counted once, by the transformer.
            if ( !workspace_installed_ )
            {
                for ( auto* t : { q_.get(), k_.get() } )
                {
                    if ( t )
                        stats.device_state_bytes += occupiedTensorBytes( *t );
                }
            }

            return this->foldBuiltParameterArena( stats );
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * The transformer states that it will install a workspace through the context, since it installs it only
         * between this and the build.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( this->parameterArenaPricing( context ) );
            const std::string n = this->getName();
            const bool pooled = workspace_installed_ || context.hasInstalledOutput();

            auto required = [&]( const auto& component, const BuildContext& child_context )
            {
                return component->getRequiredMemory( child_context.withInstalledOutput( pooled ) );
            };

            MemoryStats stats;

            if ( config_.hasPerLayerEmbedding( layer_ ) )
                stats += required( perLayerEmbedding(), contexts.stream );

            stats += required( residual( "attn_residual" ), contexts.stream );

            for ( const char* projection : { "fc_in_proj_qk", "fc_in_proj_v", "fc_in_proj_z", "fc_in_proj_a", "fc_in_proj_b" } )
                stats += required( this->template getComponentAs<LinearType>( n + "." + projection ), contexts.hidden );

            stats += required( this->template getComponentAs<ConvType>( n + ".conv_qk" ), contexts.query_key );
            stats += required( this->template getComponentAs<ConvType>( n + ".conv_v" ), contexts.value );
            stats += required( this->template getComponentAs<ConvActivationType>( n + ".conv_act_qk" ), contexts.query_key );
            stats += required( this->template getComponentAs<ConvActivationType>( n + ".conv_act_v" ), contexts.value );
            stats += required( this->template getComponentAs<DeltaRuleType>( n + ".delta_rule" ), contexts.value );
            stats += required( this->template getComponentAs<RmsNormType>( n + ".norm_gate" ), contexts.per_head );
            stats += required( this->template getComponentAs<OutputGateType>( n + ".output_gate" ), contexts.value );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_out_proj" ), contexts.value );
            stats += required( residual( "mlp_residual" ), contexts.stream );
            stats += required( feedForward(), contexts.hidden );

            if ( !pooled )
            {
                stats.device_state_bytes += 2 * occupiedDeviceBytes(
                    storageBytes<TPrecision>( contexts.batch * contexts.chunk * config_.getDeltaNetKeyWidth() ),
                    context.getAllocationGranularity() );
            }

            return this->foldParameterArena( stats, context );
        }

        std::shared_ptr<FeedForwardType> feedForward() const
        {
            return this->template getComponentAs<FeedForwardType>( this->getName() + ".ffn" );
        }

        /// The per-layer embedding the network runs before this block, or null on a layer without one.
        std::shared_ptr<PerLayerEmbeddingType> perLayerEmbedding() const
        {
            if ( !config_.hasPerLayerEmbedding( layer_ ) )
                return nullptr;

            return this->template getComponentAs<PerLayerEmbeddingType>( this->getName() + ".ple" );
        }

        std::string toString() const override
        {
            return std::format( "Qwen4DeltaNetBlock: {}, {} key / {} value heads x {}, streams {} x {}\n", this->getName(),
                config_.getLinearNumKeyHeads(), config_.getLinearNumValueHeads(), config_.getLinearHeadDim(),
                config_.getStreams(), config_.getModelDim() );
        }

    protected:

        struct BlockContexts
        {
            BuildContext stream;
            BuildContext hidden;
            BuildContext query_key;
            BuildContext value;
            BuildContext per_head;

            dim_t batch{ 0 };
            dim_t chunk{ 0 };
        };

        BlockContexts resolveBlockContexts( const BuildContext& context ) const
        {
            BlockContexts contexts;
            contexts.batch = context.inputShape()[ 0 ];
            contexts.chunk = context.getPrefillSize();

            const dim_t B = contexts.batch;
            const dim_t chunk = contexts.chunk;

            contexts.stream = context.withShape( shape_t{ B, chunk, config_.getStreamWidth() } );
            contexts.hidden = context.withShape( shape_t{ B, chunk, config_.getModelDim() } );
            contexts.query_key = context.withShape( shape_t{ B, chunk, queryKeyWidth() } );
            contexts.value = context.withShape( shape_t{ B, chunk, config_.getDeltaNetValueWidth() } );
            contexts.per_head = context.withShape( shape_t{
                B, chunk * config_.getLinearNumValueHeads(), config_.getLinearHeadDim() } );

            return contexts;
        }

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const BlockContexts contexts = resolveBlockContexts( context );
            const std::string n = this->getName();
            const auto& w = workspace_;

            // With a workspace installed, each child takes its slot before its build and allocates no output.
            auto install = [&]( auto& component, const auto& slot )
            {
                if ( workspace_installed_ )
                    component->installSharedOutput( slot );
            };

            auto linear = [&]( const char* suffix, const BuildContext& child_context, const std::shared_ptr<TensorType>& slot )
            {
                auto component = this->template getComponentAs<LinearType>( n + "." + suffix );
                install( component, slot );
                component->build( child_context );

                return component;
            };

            if ( auto embedding = perLayerEmbedding() )
            {
                if ( workspace_installed_ )
                {
                    embedding->installSharedOutputs( w.embedding_key, w.embedding_value, w.embedding_key_normed, w.embedding_query_normed,
                        w.embedding_gated, w.embedding_gated_normed, w.embedding_convolved );
                }

                embedding->build( contexts.stream );
            }

            attn_residual_ = residual( "attn_residual" );
            installResidual( attn_residual_, w.after_mixer );
            attn_residual_->build( contexts.stream );

            qk_proj_ = linear( "fc_in_proj_qk", contexts.hidden, w.deltanet_query_key );
            v_proj_ = linear( "fc_in_proj_v", contexts.hidden, w.deltanet_value );
            z_proj_ = linear( "fc_in_proj_z", contexts.hidden, w.deltanet_z );
            a_proj_ = linear( "fc_in_proj_a", contexts.hidden, w.deltanet_a );
            b_proj_ = linear( "fc_in_proj_b", contexts.hidden, w.deltanet_b );

            conv_qk_ = this->template getComponentAs<ConvType>( n + ".conv_qk" );
            install( conv_qk_, w.convolved_query_key );
            conv_qk_->build( contexts.query_key );

            conv_v_ = this->template getComponentAs<ConvType>( n + ".conv_v" );
            install( conv_v_, w.convolved_value );
            conv_v_->build( contexts.value );

            conv_act_qk_ = this->template getComponentAs<ConvActivationType>( n + ".conv_act_qk" );
            install( conv_act_qk_, w.activated_query_key );
            conv_act_qk_->build( contexts.query_key );

            conv_act_v_ = this->template getComponentAs<ConvActivationType>( n + ".conv_act_v" );
            install( conv_act_v_, w.activated_value );
            conv_act_v_->build( contexts.value );

            delta_rule_ = this->template getComponentAs<DeltaRuleType>( n + ".delta_rule" );
            install( delta_rule_, w.core );
            delta_rule_->build( contexts.value );

            norm_gate_ = this->template getComponentAs<RmsNormType>( n + ".norm_gate" );
            install( norm_gate_, w.core_normed );
            norm_gate_->build( contexts.per_head );

            output_gate_ = this->template getComponentAs<OutputGateType>( n + ".output_gate" );
            install( output_gate_, w.deltanet_gated );
            output_gate_->build( contexts.value );

            out_proj_ = linear( "fc_out_proj", contexts.value, w.mixer_output );

            mlp_residual_ = residual( "mlp_residual" );
            installResidual( mlp_residual_, w.stream );
            mlp_residual_->build( contexts.stream );

            ffn_ = feedForward();

            if ( workspace_installed_ )
                ffn_->installSharedWorkspace( w );

            ffn_->build( contexts.hidden );

            if ( workspace_installed_ )
            {
                q_ = w.deltanet_query;
                k_ = w.deltanet_key;
            }
            else
            {
                auto device = this->getExecutionContext()->getDeviceId();
                const shape_t split_shape{ contexts.batch, contexts.chunk, config_.getDeltaNetKeyWidth() };

                q_ = std::make_shared<TensorType>( device, split_shape, n + ".q" );
                k_ = std::make_shared<TensorType>( device, split_shape, n + ".k" );
            }
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            for ( const auto& child : this->getComponents() )
                child->setTrainingMode( training_mode );
        }

    private:
        Qwen4Config config_;
        dim_t layer_;
        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };

        // Not part of the block's state: a buffer the state's copies pass through.
        mutable std::optional<StateSnapshot> transfer_snapshot_;

        std::shared_ptr<ResidualType> attn_residual_{ nullptr };
        std::shared_ptr<LinearType> qk_proj_{ nullptr };
        std::shared_ptr<LinearType> v_proj_{ nullptr };
        std::shared_ptr<LinearType> z_proj_{ nullptr };
        std::shared_ptr<LinearType> a_proj_{ nullptr };
        std::shared_ptr<LinearType> b_proj_{ nullptr };
        std::shared_ptr<ConvType> conv_qk_{ nullptr };
        std::shared_ptr<ConvType> conv_v_{ nullptr };
        std::shared_ptr<ConvActivationType> conv_act_qk_{ nullptr };
        std::shared_ptr<ConvActivationType> conv_act_v_{ nullptr };
        std::shared_ptr<DeltaRuleType> delta_rule_{ nullptr };
        std::shared_ptr<RmsNormType> norm_gate_{ nullptr };
        std::shared_ptr<OutputGateType> output_gate_{ nullptr };
        std::shared_ptr<LinearType> out_proj_{ nullptr };
        std::shared_ptr<ResidualType> mlp_residual_{ nullptr };
        std::shared_ptr<FeedForwardType> ffn_{ nullptr };

        // The q/k split of the convolved query-key stream, sized at the prefill chunk; the workspace's when installed.
        std::shared_ptr<TensorType> q_{ nullptr };
        std::shared_ptr<TensorType> k_{ nullptr };

        Qwen4BlockWorkspace<TDeviceType, TPrecision> workspace_{};
        bool workspace_installed_{ false };

        // Both residuals share the workspace's slots but their outputs.
        void installResidual( const std::shared_ptr<ResidualType>& residual, const std::shared_ptr<TensorType>& output ) const
        {
            if ( !workspace_installed_ )
                return;

            const auto& w = workspace_;

            residual->installSharedOutputs( w.residual_normed, w.residual_down, w.residual_activated, w.residual_up,
                w.sublayer_input, w.residual_raw_weights, w.residual_weights, output );
        }

        /// [q | k], the convolved projection the converter splits from in_proj_qkv.
        dim_t queryKeyWidth() const noexcept { return 2 * config_.getDeltaNetKeyWidth(); }

        std::shared_ptr<ResidualType> residual( const char* suffix ) const
        {
            return this->template getComponentAs<ResidualType>( this->getName() + "." + suffix );
        }

        StateSnapshot& transferSnapshot() const
        {
            if ( !transfer_snapshot_ )
                transfer_snapshot_.emplace( makeStateSnapshot() );

            return *transfer_snapshot_;
        }

        template<typename TSnapshot>
        static auto snapshotPieces( TSnapshot& snapshot )
        {
            return std::array{ &snapshot.query_key_window, &snapshot.value_window, &snapshot.recurrent };
        }

        template<typename TPiece>
        static std::size_t pieceBytes( const TPiece& piece ) noexcept
        {
            return static_cast<std::size_t>( piece.size() ) * sizeof( float );
        }

        /// The convolution windows' and the recurrent state's FP32 bytes.
        std::size_t mixerStateBytes() const
        {
            std::size_t bytes = 0;

            for ( const auto* piece : snapshotPieces( transferSnapshot() ) )
                bytes += pieceBytes( *piece );

            return bytes;
        }

        std::size_t embeddingStateBytes( dim_t cached_length ) const
        {
            const auto embedding = perLayerEmbedding();

            return embedding ? embedding->stateBytes( cached_length ) : 0;
        }

        void requireStateBytes( std::size_t given, std::size_t expected ) const
        {
            if ( given != expected )
            {
                throw std::invalid_argument( std::format(
                    "Qwen4DeltaNetBlock '{}': {} bytes given for a state that takes {}", this->getName(), given, expected ) );
            }
        }

        void requireStatefulChildren( const std::string& operation ) const
        {
            if ( !conv_qk_ || !conv_v_ || !delta_rule_ )
            {
                throw std::runtime_error( std::format(
                    "Qwen4DeltaNetBlock '{}': {} requires a built block", this->getName(), operation ) );
            }
        }

        // A decode of several tokens runs each projection at one token's arithmetic, where forward() would run a prefill's.
        static TensorType& project( LinearType& projection, const TensorType& input, bool is_decode )
        {
            return is_decode ? projection.decode( input ) : projection.forward( input );
        }

        static TensorType& read( ResidualType& residual, const TensorType& stream, bool is_decode )
        {
            return is_decode ? residual.decodeTokens( stream ) : residual.read( stream );
        }

        TensorType& run( const TensorType& input, dim_t B, dim_t T, dim_t position, bool is_decode, bool advance_state = true )
        {
            const dim_t key_width = config_.getDeltaNetKeyWidth();
            const dim_t heads = config_.getLinearNumValueHeads();
            const dim_t head_dim = config_.getLinearHeadDim();

            // --- DeltaNet sublayer --------------------------------------------
            auto& x = read( *attn_residual_, input, is_decode );

            const std::array<LinearType*, 5> in_projections{ qk_proj_.get(), v_proj_.get(), z_proj_.get(), a_proj_.get(), b_proj_.get() };
            std::array<TensorType*, 5> projected{};

            if ( is_decode )
            {
                projected = LinearType::decodeTogether( x, in_projections );
            }
            else
            {
                for ( std::size_t i = 0; i < in_projections.size(); ++i )
                    projected[ i ] = &in_projections[ i ]->forward( x );
            }

            auto& qk = *projected[ 0 ];
            auto& v_projected = *projected[ 1 ];
            auto& z = *projected[ 2 ];
            auto& a = *projected[ 3 ];
            auto& b = *projected[ 4 ];

            auto convolve = [&]( ConvType& convolution, const TensorType& input_rows ) -> TensorType&
            {
                if ( !advance_state )
                    return convolution.decodeTokens( input_rows, position );

                return is_decode ? convolution.decode( input_rows, position ) : convolution.prefill( input_rows, position );
            };

            auto& conv_qk_out = convolve( *conv_qk_, qk );
            auto& conv_v_out = convolve( *conv_v_, v_projected );

            auto& qk_activated = conv_act_qk_->forward( conv_qk_out );
            auto& v_activated = conv_act_v_->forward( conv_v_out );

            auto q = q_->view( shape_t{ B, T, key_width }, 0 );
            auto k = k_->view( shape_t{ B, T, key_width }, 0 );

            split( qk_activated, q, k, this->getExecutionContext() );

            auto& core = !advance_state ? delta_rule_->decodeTokens( q, k, v_activated, a, b, position )
                : is_decode ? delta_rule_->decode( q, k, v_activated, a, b, position )
                : delta_rule_->prefill( q, k, v_activated, a, b, position );

            auto& core_normed = norm_gate_->forward( core.view( shape_t{ B, T * heads, head_dim }, 0 ) );
            auto& gated = output_gate_->forward( z, core_normed.view( shape_t{ B, T, heads * head_dim }, 0 ) );

            auto& mixed = project( *out_proj_, gated, is_decode );
            auto& after_mixer = attn_residual_->inject( input, mixed );

            // --- Feed-forward sublayer ----------------------------------------
            auto& ffn_input = read( *mlp_residual_, after_mixer, is_decode );
            auto& ffn_output = is_decode ? ffn_->decodeTokens( ffn_input ) : ffn_->forward( ffn_input );

            return mlp_residual_->inject( after_mixer, ffn_output );
        }

        void createGraph()
        {
            const std::string n = this->getName();
            const dim_t model_dim = config_.getModelDim();
            const dim_t value_width = config_.getDeltaNetValueWidth();
            const dim_t gating_width = config_.getLinearNumValueHeads();
            const dim_t kernel = config_.getLinearConvKernelDim();

            if ( config_.hasPerLayerEmbedding( layer_ ) )
                this->addComponent( std::make_shared<PerLayerEmbeddingType>( n + ".ple", config_.getPerLayerEmbeddingConfig( layer_ ) ) );

            this->addComponent( std::make_shared<ResidualType>( n + ".attn_residual", config_.getResidualConfig() ) );

            auto projection = [&]( const char* suffix, dim_t in, dim_t out )
            {
                this->addComponent( std::make_shared<LinearType>( n + "." + suffix, LinearConfig( in, out ).withBias( false ) ) );
            };

            projection( "fc_in_proj_qk", model_dim, queryKeyWidth() );
            projection( "fc_in_proj_v", model_dim, value_width );
            projection( "fc_in_proj_z", model_dim, value_width );
            projection( "fc_in_proj_a", model_dim, gating_width );
            projection( "fc_in_proj_b", model_dim, gating_width );

            this->addComponent( std::make_shared<ConvType>( n + ".conv_qk", CausalConv1dConfig( queryKeyWidth(), kernel ) ) );
            this->addComponent( std::make_shared<ConvType>( n + ".conv_v", CausalConv1dConfig( value_width, kernel ) ) );
            this->addComponent( std::make_shared<ConvActivationType>( n + ".conv_act_qk", ActivationConfig() ) );
            this->addComponent( std::make_shared<ConvActivationType>( n + ".conv_act_v", ActivationConfig() ) );

            this->addComponent( std::make_shared<DeltaRuleType>( n + ".delta_rule",
                GatedDeltaRuleConfig( config_.getLinearNumKeyHeads(), config_.getLinearNumValueHeads(),
                    config_.getLinearHeadDim(), config_.getLinearHeadDim() ) ) );

            // The gated norm takes the RAW weight, unlike every other norm of the family (Qwen4.md 3.2).
            this->addComponent( std::make_shared<RmsNormType>( n + ".norm_gate",
                RmsNormConfig( shape_t{ config_.getLinearHeadDim() } ).withEpsilon( config_.getRMSNormEpsilon() ).withBias( false ) ) );

            this->addComponent( std::make_shared<OutputGateType>( n + ".output_gate", AttentionOutputGateConfig() ) );

            projection( "fc_out_proj", value_width, model_dim );

            this->addComponent( std::make_shared<ResidualType>( n + ".mlp_residual", config_.getResidualConfig() ) );

            this->addComponent( std::make_shared<FeedForwardType>( n + ".ffn", config_ ) );
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& s = context.inputShape();

            if ( s.size() != 3 )
                throw std::invalid_argument( std::format(
                    "Qwen4DeltaNetBlock: input must be rank 3 [B, T, streams * H], got rank {}", s.size() ) );

            if ( s.back() != config_.getStreamWidth() )
                throw std::invalid_argument( std::format(
                    "Qwen4DeltaNetBlock: the residual state is {} wide, got {}", config_.getStreamWidth(), s.back() ) );
        }
    };
}
