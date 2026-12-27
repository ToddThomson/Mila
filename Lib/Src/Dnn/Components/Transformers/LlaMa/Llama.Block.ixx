/**
 * @file Llama.Block.ixx
 * @brief LLaMA transformer block -- module partition of LlamaTransformer.
 *
 * Implements the correct Llama 3.x attention sub-graph using fused projections,
 * zero-copy tensor views, and in-place RoPE rotation:
 *
 *   input [B, T, model_dim]
 *     +- RMSNorm (ln_1)
 *          +- fc_qkv_proj  [model_dim -> (n_heads + 2*n_kv_heads) * head_dim]  1 GEMM
 *               +- view Q  [B, T, n_heads    * head_dim]  --+
 *               +- view K  [B, T, n_kv_heads * head_dim]  --+ RoPE in-place
 *               +- view V  [B, T, n_kv_heads * head_dim]    | (V untouched)
 *                    +- GroupedQueryAttention (packed QKV)
 *                         +- fc_out_proj  [model_dim -> model_dim]
 *                              +- Residual (input + out_proj)            res_1
 *                                   +- RMSNorm (ln_2)
 *                                        +- fc_gate_up  [model_dim -> 2*hidden_dim]  1 GEMM
 *                                             +- SwiGLU  -> [B, T, hidden_dim]
 *                                                  +- fc_down  [hidden_dim -> model_dim]
 *                                                       +- Residual (res1 + ffn)    res_2
 *
 * Key design points:
 *  - Single GEMM for QKV (GQA-correct output dim).
 *  - RoPE applied in-place via zero-copy views -- no concat/split ops needed.
 *  - Single GEMM for gate+up (SwiGLU kernel expects [gate | up] layout).
 *  - FFN composed directly from Linear + SwiGLU primitives; no MLP composite.
 *  - Component names match convert_llama32.py tensor name mapping.
 *
 * Weight loader note:
 *  HuggingFace stores fc_gate and fc_up as separate tensors. The weight loader
 *  must concatenate them along dim 0 into a single [2*hidden_dim, model_dim]
 *  matrix when loading into fc_gate_up.
 */

export module Dnn.Components.LlamaTransformer:Block;

import std;
import :Config;
import :BlockWorkspace;

import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Component;
import Dnn.ComponentType;
import Dnn.CompositeComponent;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.ExecutionContext;
import Compute.IExecutionContext;
import Compute.ExecutionContextFactory;
import Compute.GqaState;
import Compute.Observation;
import Dnn.Components.RmsNorm;
import Dnn.Components.Rope;
import Dnn.Components.Gqa;
import Dnn.Components.Residual;
import Dnn.Components.Linear;
import Dnn.Components.Swiglu;
import Serialization.ModelArchive;
import Serialization.Mode;
import Dnn.Quantization.Weight.Policies;
import Dnn.Quantization.KvCache.Policy;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using namespace Mila::Dnn::Quant::KvCache;

    export template<DeviceType TDeviceType, TensorDataType TPrecision,
        WeightQuantPolicy TWeightQuant = NoWeightQuant, KvCachePolicy TKvPolicy = NoKvCompression>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class LlamaBlock : public CompositeComponent<TDeviceType, TPrecision>
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using CompositeComponentBase = CompositeComponent<TDeviceType, TPrecision>;
        using TensorType = Tensor<TPrecision, MR>;
        using RmsNormType = RmsNorm<TDeviceType, TPrecision>;
        using RopeType = Rope<TDeviceType, TPrecision>;
        using AttentionType = GroupedQueryAttention<TDeviceType, TPrecision, TKvPolicy>;
        using ResidualType = Residual<TDeviceType, TPrecision>;
        using LinearType = Linear<TDeviceType, TPrecision, TWeightQuant>;
        using SwiGLUType = Swiglu<TDeviceType, TPrecision>;

        explicit LlamaBlock( const std::string& name, const LlamaConfig& config, std::optional<DeviceId> device_id = std::nullopt )
            : CompositeComponentBase( name ), config_( config )
        {
            config_.validate();

            this->placeParametersInOneAllocation();

            createGraph();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "LlamaBlock: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );
                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~LlamaBlock() override = default;

        TensorType& forward( const TensorType& input )
        {
            // 1. Pre-attention RMSNorm.
            auto& rms1_out = rms1_->forward( input );

            // 2. Fused QKV projection -- single GEMM.
            //    Output: [B, T, (n_heads + 2*n_kv_heads) * head_dim]
            auto& qkv_out = qkv_proj_->forward( rms1_out );

            // REVIEW: The use of tensor views here is incorrect. The Q,K,V splits of qkv_out are not actually contiguous in memory,
            // so the views are lying about the true layout.
            // See the prefill() implementation for the correct approach.
            //
            // 3. Zero-copy views into the packed QKV buffer.
            auto Q = qkv_out.view( q_shape_, 0 );
            auto K = qkv_out.view( k_shape_, q_offset_ );
            // V occupies the remainder -- GQA reads the full qkv_out buffer.

            // 4. RoPE: rotate Q and K in-place inside qkv_out. V untouched.
            rope_->forward( Q, K );

            // 5. GQA receives the packed buffer -- Q and K are now rotated.
            auto& attn_out = attn_->forward( qkv_out );

            // 6. Output projection.
            auto& out_proj_out = out_proj_->forward( attn_out );

            // 7. First residual: input + out_proj.
            auto& res1_out = res1_->forward( input, out_proj_out );

            // 8. Post-attention RMSNorm.
            auto& rms2_out = rms2_->forward( res1_out );

            // 9. FFN -- fused gate+up projection, SwiGLU, down projection.
            auto& gate_up_out = fc_gate_up_->forward( rms2_out );

            auto& swiglu_out = swiglu_->forward( gate_up_out );

            auto& ffn_out = fc_down_->forward( swiglu_out );

            // 10. Second residual: res1 + ffn.
            auto& res2_out = res2_->forward( res1_out, ffn_out );

            // Cache activations for backward.
            last_rms1_out_ = &rms1_out;
            last_qkv_out_ = &qkv_out;
            last_attn_out_ = &attn_out;
            last_out_proj_out_ = &out_proj_out;
            last_res1_out_ = &res1_out;
            last_rms2_out_ = &rms2_out;
            last_gate_up_out_ = &gate_up_out;
            last_swiglu_out_ = &swiglu_out;
            last_ffn_out_ = &ffn_out;
            last_res2_out_ = &res2_out;

            forward_executed_ = this->isTrainingMode();

            return res2_out;
        }

        // ====================================================================
        // Decode (inference / KV-cache path)
        // ====================================================================

        TensorType& prefill( const TensorType& input, dim_t position_offset )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error(
                    "LlamaBlock::prefill: must be built before prefill()." );
            }

            std::int64_t B = input.shape()[ 0 ];
            std::int64_t T_actual = input.shape()[ 1 ];

            const std::int64_t n_heads = config_.getNumHeads();
            const std::int64_t n_kv = config_.getNumKVHeads();
            const std::int64_t head_dim = config_.getModelDim() / n_heads;

            // Pre-attention RMSNorm
            auto& rms1_out = rms1_->forward( input );

            // Fused QKV projection
            auto& qkv_out = qkv_proj_->forward( rms1_out );

            // Split the fused QKV output into separate Q, K and V for RoPE and GQA
            // Create T-trimmed views into the pre-allocated chunk buffers so split()'s
            // shape validation (B and T must match) succeeds when T_actual < the prefill chunk size.
            auto q_view = q_->view( shape_t{ B, T_actual, n_heads * head_dim }, 0 );
            auto k_view = k_->view( shape_t{ B, T_actual, n_kv * head_dim }, 0 );
            auto v_view = v_->view( shape_t{ B, T_actual, n_kv * head_dim }, 0 );

            split(
                qkv_out,
                q_view, k_view, v_view,
                this->getExecutionContext() );


            // RoPE
            rope_->prefill( q_view, k_view, position_offset );

            // GQA prefill
            auto& attn_out = attn_->prefill( q_view, k_view, v_view, position_offset );

            // 5. Output projection
            auto& out_proj_out = out_proj_->forward( attn_out );

            // 6. First residual. Reads the caller's input directly: nothing above writes it, and with a pooled workspace
            // the stream slot it lives in is overwritten only by res_2 below.
            auto& res1_out = res1_->forward( input, out_proj_out );

            // 7. Post-attention RMSNorm
            auto& rms2_out = rms2_->forward( res1_out );

            // 8. Fused gate+up projection
            auto& gate_up_out = fc_gate_up_->forward( rms2_out );

            // 9. SwiGLU
            auto& swiglu_out = swiglu_->forward( gate_up_out );

            // 10. Down projection
            auto& ffn_out = fc_down_->forward( swiglu_out );

            // 11. Second residual
            auto& res2_out = res2_->forward( res1_out, ffn_out );
            
            this->publish( ComputePass::Prefill, "output", res2_out );

            return res2_out;
        }

        TensorType& decode( const TensorType& input, dim_t position )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error(
                    "LlamaBlock::decode: must be built before decode()." );
            }

            std::int64_t B = input.shape()[ 0 ];
            const std::int64_t n_heads = config_.getNumHeads();
            const std::int64_t n_kv = config_.getNumKVHeads();
            const std::int64_t head_dim = config_.getModelDim() / n_heads;

            // Pre-attention RMSNorm, T=1
            auto& rms1_out = rms1_->forward( input );
            //this->getExecutionContext()->synchronize();

            // 2. Fused QKV projection, T=1
            auto& qkv_out = qkv_proj_->forward( rms1_out );
            //this->getExecutionContext()->synchronize();

            // Split fused QKV into separate contiguous tensors
            auto q_decode = q_->view( shape_t{ B, 1, n_heads * head_dim }, 0 );
            auto k_decode = k_->view( shape_t{ B, 1, n_kv * head_dim }, 0 );
            auto v_decode = v_->view( shape_t{ B, 1, n_kv * head_dim }, 0 );

            split( qkv_out, q_decode, k_decode, v_decode, this->getExecutionContext() );
            //this->getExecutionContext()->synchronize();

            // RoPE with correct absolute position
            rope_->decode( q_decode, k_decode, position );
            //this->getExecutionContext()->synchronize();

            // GQA decode -- KV cache lookup at position
            auto& attn_out = attn_->decode( q_decode, k_decode, v_decode, position );
            //this->getExecutionContext()->synchronize();

            // Output projection, T=1
            auto& out_proj_out = out_proj_->forward( attn_out );
            //this->getExecutionContext()->synchronize();

            // First residual, input + out_proj_out, T=1
            auto& res1_out = res1_->forward( input, out_proj_out );
            //this->getExecutionContext()->synchronize();

            // Post-attention RMSNorm -- T=1
            auto& rms2_out = rms2_->forward( res1_out );
            //this->getExecutionContext()->synchronize();

            // Fused gate+up projection -- T=1
            auto& gate_up_out = fc_gate_up_->forward( rms2_out );
            //this->getExecutionContext()->synchronize();

            // SwiGLU -- T=1
            auto& swiglu_out = swiglu_->forward( gate_up_out );
            //this->getExecutionContext()->synchronize();

            // Down projection -- T=1
            auto& ffn_out = fc_down_->forward( swiglu_out );
            //this->getExecutionContext()->synchronize();

            // Second residual -- res1_out + ffn_out, T=1
            auto& res2_out = res2_->forward( res1_out, ffn_out );
            //this->getExecutionContext()->synchronize();

            this->publish( ComputePass::Decode, "output", res2_out );

            return res2_out;
        }

        // ====================================================================
        // Backward
        // ====================================================================

        TensorType& backward( const TensorType& input, const TensorType& output_grad )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "LlamaBlock must be built before backward()." );
            }

            if ( !this->isTrainingMode() )
            {
                throw std::runtime_error( "LlamaBlock must be in training mode to call backward()." );
            }

            if ( !forward_executed_ )
            {
                throw std::runtime_error( "LlamaBlock::backward: call forward() in training mode first." );
            }

            // 10. Backward through res2.
            auto [d_res1_from_res2, d_ffn] =
                res2_->backward( *last_res1_out_, *last_ffn_out_, output_grad );

            // 9. Backward through FFN.
            auto& d_swiglu = fc_down_->backward( *last_swiglu_out_, d_ffn );

            auto& d_gate_up = swiglu_->backward( *last_gate_up_out_, d_swiglu );

            auto& d_rms2 = fc_gate_up_->backward( *last_rms2_out_, d_gate_up );

            // 8. Backward through rms2.
            auto& d_res1_from_rms2 = rms2_->backward( *last_res1_out_, d_rms2 );

            // Accumulate res1 gradients.
            zero( *d_res1_accum_ );
            add( d_res1_from_res2, d_res1_from_rms2, *d_res1_accum_ );

            // 7. Backward through res1.
            auto [d_input_from_res1, d_out_proj] =
                res1_->backward( input, *last_out_proj_out_, *d_res1_accum_ );

            // 6. Backward through out_proj.
            auto& d_attn = out_proj_->backward( *last_attn_out_, d_out_proj );

            // 5. Backward through GQA -- gradient w.r.t. packed QKV buffer.
            auto& d_qkv = attn_->backward( *last_qkv_out_, d_attn );

            // 4. Backward through RoPE -- in-place inverse rotation on Q and K
            //    gradient slices. V gradient passes through unchanged.
            auto d_Q = d_qkv.view( q_shape_, 0 );
            auto d_K = d_qkv.view( k_shape_, q_offset_ );

            rope_->backward( d_Q, d_K );

            // 3. Backward through fused QKV projection.
            auto& d_rms1 = qkv_proj_->backward( *last_rms1_out_, d_qkv );

            // 2. Backward through rms1.
            auto& d_input_from_rms1 = rms1_->backward( input, d_rms1 );

            // Accumulate total input gradient.
            zero( *d_input_ );
            add( d_input_from_res1, d_input_from_rms1, *d_input_ );

            forward_executed_ = false;

            return *d_input_;
        }

        // ====================================================================
        // KV cache
        // ====================================================================

        bool supportsKvCache() const noexcept
        {
            return attn_ && attn_->supportsKvCache();
        }

        void resetKvCache()
        {
            if ( attn_ )
            {
                attn_->resetKvCache();
            }
        }

        bool rewindKvCache( dim_t position, dim_t cached_length )
        {
            return attn_ && attn_->rewindKvCache( position, cached_length );
        }

        /// The bytes this layer's cache rows for a conversation of `cached_length` positions take.
        [[nodiscard]] std::size_t stateBytes( dim_t cached_length ) const
        {
            return requireAttention().kvCacheStateBytes( cached_length );
        }

        /// Copy this layer's cache rows out to host memory, ordered on its context (AssistantMasterSession.md 8.2).
        void copyStateOut( dim_t cached_length, std::span<std::byte> destination )
        {
            requireAttention().copyKvCacheOut( cached_length, destination );
        }

        /// Put back rows copyStateOut took, into the same allocation, ordered on its context.
        void copyStateIn( dim_t cached_length, std::span<const std::byte> source )
        {
            requireAttention().copyKvCacheIn( cached_length, source );
        }

        // ====================================================================
        // Gradient management
        // ====================================================================

        void zeroGradients() override
        {
            if ( d_res1_accum_ )
            {
                zero( *d_res1_accum_ );
            }

            if ( d_input_ )
            {
                zero( *d_input_ );
            }

            rope_->zeroGradients();
            attn_->zeroGradients();
            qkv_proj_->zeroGradients();
            out_proj_->zeroGradients();
            rms1_->zeroGradients();
            rms2_->zeroGradients();
            res1_->zeroGradients();
            res2_->zeroGradients();
            fc_gate_up_->zeroGradients();
            swiglu_->zeroGradients();
            fc_down_->zeroGradients();
        }

        /**
         * @brief Forward the shared GQA transient workspace to this block's attention layer.
         *
         * Must be called after build() and before prefill() or decode().
         *
         * @param state Non-owning pointers to workspace tensors owned by LlamaTransformer.
         */
        void setState( const GqaState& state )
        {
            if ( attn_ )
                attn_->setState( state );
        }

        /**
         * @brief Route this block's attention prefill through the fused FlashAttention kernel. BF16 only.
         *
         * The transformer couples this to the shared score-buffer width it installs through setState: with flash
         * on the buffer is one row wide, and the cuBLASLt path would overflow it.
         */
        void setUseFlashPrefill( bool enabled )
        {
            if ( attn_ )
                attn_->setUseFlashPrefill( enabled );
        }

        /// Route this block's attention decode through the fused decode-attention kernel. BF16 only.
        void setUseFlashDecode( bool enabled )
        {
            if ( attn_ )
                attn_->setUseFlashDecode( enabled );
        }

        /**
         * @brief Install the transformer-owned shared activation workspace (pooling). Inference only.
         *
         * Must be called before build(); onBuilding then routes each slot into the matching child and keeps the
         * split scratch for the block's own views. Self-allocation remains the default for standalone blocks.
         */
        void installSharedWorkspace( const LlamaBlockWorkspace<TDeviceType, TPrecision>& workspace )
        {
            if ( this->isBuilt() )
                throw std::logic_error( "LlamaBlock::installSharedWorkspace: must be called before build()" );

            workspace_ = workspace;
            q_ = workspace_.q;
            k_ = workspace_.k;
            v_ = workspace_.v;
            workspace_installed_ = true;
        }

        // ====================================================================
        // Serialization
        // ====================================================================

        // save_ is deliberately NOT overridden -- see the note in GptBlock. The hand-rolled
        // version this replaces pushed no scope, so every child collided on one path; it
        // also listed ten children where eleven are registered, so one was never written
        // at all.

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
            {
                stats += child->getMemoryStats();
            }

            // Split scratch a standalone block allocates itself. An installed workspace is owned and counted by the
            // transformer (the no-double-count rule).
            if ( !workspace_installed_ )
            {
                for ( auto* t : { q_.get(), k_.get(), v_.get() } )
                {
                    if ( t )
                    {
                        stats.device_state_bytes += occupiedTensorBytes( *t );
                    }
                }
            }

            if ( d_res1_accum_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *d_res1_accum_ );
            }

            if ( d_input_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *d_input_ );
            }

            return this->foldBuiltParameterArena( stats );
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Children are named rather than walked: each is built with its own context, and a
         * generic recursion over getComponents() would size every one of them against the
         * block's shape. Fetched by name because the member pointers are assigned in
         * onBuilding and are null before a build.
         * See Specifications/Dnn/Core/Components/MemoryFootprint.md section 4.4.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            const BlockBuildContexts contexts = resolveBlockBuildContexts( this->parameterArenaPricing( context ) );
            const std::string n = this->getName();

            // workspace_installed_ is still false here: the transformer calls installSharedWorkspace between
            // constructing this block and building it, and states its intent through the context instead.
            const bool pooled = workspace_installed_ || context.hasInstalledOutput();

            auto required = [&]( const auto& component, const BuildContext& child_context )
            {
                return component->getRequiredMemory( child_context.withInstalledOutput( pooled ) );
            };

            MemoryStats stats;

            stats += required( this->template getComponentAs<RmsNormType>( n + ".rmsn_1" ), contexts.main );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_qkv_proj" ), contexts.main );
            stats += required( this->template getComponentAs<RopeType>( n + ".rope" ), contexts.rope );
            stats += required( this->template getComponentAs<AttentionType>( n + ".gqa" ), contexts.qkv );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_out_proj" ), contexts.main );
            stats += required( this->template getComponentAs<ResidualType>( n + ".res_1" ), contexts.main );
            stats += required( this->template getComponentAs<RmsNormType>( n + ".rmsn_2" ), contexts.main );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_gate_up" ), contexts.main );
            stats += required( this->template getComponentAs<SwiGLUType>( n + ".sglu" ), contexts.gate_up );
            stats += required( this->template getComponentAs<LinearType>( n + ".fc_down" ), contexts.hidden );
            stats += required( this->template getComponentAs<ResidualType>( n + ".res_2" ), contexts.main );

            // Split scratch. An installed workspace is owned and counted by the transformer.
            const std::size_t granularity = context.getAllocationGranularity();

            if ( context.isInferenceMode() && !pooled )
            {
                const dim_t rows = contexts.batch * contexts.sequence;

                stats.device_state_bytes += occupiedDeviceBytes(
                    storageBytes<TPrecision>( rows * contexts.num_heads * contexts.head_dim ), granularity );
                stats.device_state_bytes += 2 * occupiedDeviceBytes(
                    storageBytes<TPrecision>( rows * contexts.num_kv_heads * contexts.head_dim ), granularity );
            }
            else if ( !context.isInferenceMode() )
            {
                // Backward scratch: d_res1_accum and d_input, both at the full training shape.
                stats.device_gradient_bytes += 2 * occupiedDeviceBytes(
                    storageBytes<TPrecision>( elementCount( contexts.main.inputShape() ) ), granularity );
            }

            return this->foldParameterArena( stats, context );
        }

    protected:

        /**
         * @brief The per-child build contexts this block implies.
         *
         * Shared with onBuilding() so the two cannot disagree. The inference and training
         * paths differ only in the sequence extent -- one prefill chunk against the full
         * context -- so both fall out of the same derivation.
         */
        struct BlockBuildContexts
        {
            BuildContext main;
            BuildContext rope;
            BuildContext qkv;
            BuildContext gate_up;
            BuildContext hidden;

            dim_t batch{ 0 };
            dim_t sequence{ 0 };
            dim_t num_heads{ 0 };
            dim_t num_kv_heads{ 0 };
            dim_t head_dim{ 0 };
            dim_t model_dim{ 0 };
        };

        BlockBuildContexts resolveBlockBuildContexts( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            BlockBuildContexts contexts;
            contexts.batch = input_shape[ 0 ];
            contexts.num_heads = config_.getNumHeads();
            contexts.num_kv_heads = config_.getNumKVHeads();
            contexts.model_dim = config_.getModelDim();
            contexts.head_dim = contexts.model_dim / contexts.num_heads;

            const dim_t context_length = input_shape[ 1 ];
            const dim_t hidden_dim = config_.getHiddenDimension() > 0
                ? config_.getHiddenDimension()
                : contexts.model_dim * 4;

            contexts.sequence = context.isInferenceMode()
                ? context.getPrefillSize()
                : context_length;

            const dim_t B = contexts.batch;
            const dim_t S = contexts.sequence;

            contexts.main = context.withShape( shape_t{ B, S, contexts.model_dim } );
            contexts.gate_up = context.withShape( shape_t{ B, S, 2 * hidden_dim } );
            contexts.hidden = context.withShape( shape_t{ B, S, hidden_dim } );

            // Attention is built at the full context length regardless -- that is what sizes
            // the KV cache, and it is why context length shows up in the footprint at all.
            contexts.qkv = context.withShape( shape_t{ B, context_length,
                ( contexts.num_heads + 2 * contexts.num_kv_heads ) * contexts.head_dim } );

            // RoPE too: its built length bounds every position it may rotate, and decode reaches
            // every position of the context, not only the first chunk.
            contexts.rope = context.withShape( shape_t{ B, context_length, contexts.model_dim } );

            return contexts;
        }

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();

            const std::int64_t B = input_shape[ 0 ];
            const std::int64_t n_heads = config_.getNumHeads();
            const std::int64_t n_kv = config_.getNumKVHeads();
            const std::int64_t head_dim = config_.getModelDim() / n_heads;

            // Decode view shapes -- T=1, always
            q_shape_ = { B, 1, n_heads * head_dim };
            k_shape_ = { B, 1, n_kv * head_dim };
            q_offset_ = B * 1 * n_heads * head_dim;

            const BlockBuildContexts contexts = resolveBlockBuildContexts( context );

            // Attention builds at the full context length, not the prefill chunk -- that is
            // what sizes the KV cache.
            const BuildContext& qkv_context = contexts.qkv;

            if ( context.isInferenceMode() )
            {
                // Tuned prefill chunk size, computed once by LlamaTransformer and
                // threaded down via BuildContext. Sizes every prefill-path buffer.
                const std::int64_t prefill_chunk_size = contexts.sequence;

                // Non-attention components built at the prefill chunk size --
                // owned_output_ sized to hold a full prefill chunk.
                // decode() uses resolveOutputView() to extract T=1 slice.
                const BuildContext& prefill_context = contexts.main;
                const BuildContext& gate_up_context = contexts.gate_up;
                const BuildContext& hidden_context = contexts.hidden;

                // With an installed workspace, route each graph position's slot into its component before build so
                // the component skips output self-allocation.
                auto install = [&]( auto& component, const std::shared_ptr<TensorType>& slot )
                {
                    if ( workspace_installed_ )
                        component->installSharedOutput( slot );
                };

                rms1_ = this->template getComponentAs<RmsNormType>( this->getName() + ".rmsn_1" );
                install( rms1_, workspace_.normed );
                rms1_->build( prefill_context );

                qkv_proj_ = this->template getComponentAs<LinearType>( this->getName() + ".fc_qkv_proj" );
                install( qkv_proj_, workspace_.qkv );
                qkv_proj_->build( prefill_context );

                rope_ = this->template getComponentAs<RopeType>( this->getName() + ".rope" );
                rope_->build( contexts.rope );

                attn_ = this->template getComponentAs<AttentionType>( this->getName() + ".gqa" );
                install( attn_, workspace_.attn );
                attn_->build( qkv_context );

                out_proj_ = this->template getComponentAs<LinearType>( this->getName() + ".fc_out_proj" );
                install( out_proj_, workspace_.o );
                out_proj_->build( prefill_context );

                res1_ = this->template getComponentAs<ResidualType>( this->getName() + ".res_1" );
                install( res1_, workspace_.res1 );
                res1_->build( prefill_context );

                rms2_ = this->template getComponentAs<RmsNormType>( this->getName() + ".rmsn_2" );
                install( rms2_, workspace_.ffn_in );
                rms2_->build( prefill_context );

                fc_gate_up_ = this->template getComponentAs<LinearType>( this->getName() + ".fc_gate_up" );
                install( fc_gate_up_, workspace_.gate_up );
                fc_gate_up_->build( prefill_context );

                swiglu_ = this->template getComponentAs<SwiGLUType>( this->getName() + ".sglu" );
                install( swiglu_, workspace_.ffn_act );
                swiglu_->build( gate_up_context );

                fc_down_ = this->template getComponentAs<LinearType>( this->getName() + ".fc_down" );
                install( fc_down_, workspace_.ffn_down );
                fc_down_->build( hidden_context );

                res2_ = this->template getComponentAs<ResidualType>( this->getName() + ".res_2" );
                install( res2_, workspace_.stream );
                res2_->build( prefill_context );

                // Split scratch, sized at the prefill chunk; decode takes T=1 views.
                const dim_t q_needed = B * prefill_chunk_size * n_heads * head_dim;
                const dim_t kv_needed = B * prefill_chunk_size * n_kv * head_dim;

                if ( workspace_installed_ )
                {
                    const bool covered = q_ && q_->size() >= q_needed
                        && k_ && k_->size() >= kv_needed
                        && v_ && v_->size() >= kv_needed;

                    if ( !covered )
                        throw std::invalid_argument( std::format(
                            "LlamaBlock '{}': installed shared scratch is smaller than the block geometry requires",
                            this->getName() ) );
                }
                else
                {
                    auto device = this->getExecutionContext()->getDeviceId();

                    q_ = std::make_shared<TensorType>( device, shape_t{ B, prefill_chunk_size, n_heads * head_dim }, this->getName() + ".q" );
                    k_ = std::make_shared<TensorType>( device, shape_t{ B, prefill_chunk_size, n_kv * head_dim }, this->getName() + ".k" );
                    v_ = std::make_shared<TensorType>( device, shape_t{ B, prefill_chunk_size, n_kv * head_dim }, this->getName() + ".v" );
                }
            }
            else
            {
                // Training -- build all components at full T
                const BuildContext& training_context = contexts.main;
                const BuildContext& gate_up_context = contexts.gate_up;
                const BuildContext& hidden_context = contexts.hidden;

                rms1_ = this->template getComponentAs<RmsNormType>( this->getName() + ".rmsn_1" );
                rms1_->build( training_context );

                qkv_proj_ = this->template getComponentAs<LinearType>( this->getName() + ".fc_qkv_proj" );
                qkv_proj_->build( training_context );

                rope_ = this->template getComponentAs<RopeType>( this->getName() + ".rope" );
                rope_->build( contexts.rope );

                attn_ = this->template getComponentAs<AttentionType>( this->getName() + ".gqa" );
                attn_->build( qkv_context );

                out_proj_ = this->template getComponentAs<LinearType>(
                    this->getName() + ".fc_out_proj" );
                out_proj_->build( training_context );

                res1_ = this->template getComponentAs<ResidualType>(
                    this->getName() + ".res_1" );
                res1_->build( training_context );

                rms2_ = this->template getComponentAs<RmsNormType>(
                    this->getName() + ".rmsn_2" );
                rms2_->build( training_context );

                fc_gate_up_ = this->template getComponentAs<LinearType>(
                    this->getName() + ".fc_gate_up" );
                fc_gate_up_->build( training_context );

                swiglu_ = this->template getComponentAs<SwiGLUType>(
                    this->getName() + ".sglu" );
                swiglu_->build( gate_up_context );

                fc_down_ = this->template getComponentAs<LinearType>(
                    this->getName() + ".fc_down" );
                fc_down_->build( hidden_context );

                res2_ = this->template getComponentAs<ResidualType>(
                    this->getName() + ".res_2" );
                res2_->build( training_context );

                // Training backward scratch buffers
                auto device = this->getExecutionContext()->getDeviceId();
                const shape_t& training_shape = training_context.inputShape();

                d_res1_accum_ = std::make_unique<TensorType>(
                    device, training_shape,
                    this->getName() + ".d_res1_accum" );
                zero( *d_res1_accum_ );

                d_input_ = std::make_unique<TensorType>(
                    device, training_shape,
                    this->getName() + ".d_input" );
                zero( *d_input_ );
            }
        }

        void onTrainingModeChanging( TrainingMode training_mode ) override
        {
            rope_->setTrainingMode( training_mode );
            attn_->setTrainingMode( training_mode );
            rms1_->setTrainingMode( training_mode );
            rms2_->setTrainingMode( training_mode );
            qkv_proj_->setTrainingMode( training_mode );
            out_proj_->setTrainingMode( training_mode );
            res1_->setTrainingMode( training_mode );
            res2_->setTrainingMode( training_mode );
            fc_gate_up_->setTrainingMode( training_mode );
            swiglu_->setTrainingMode( training_mode );
            fc_down_->setTrainingMode( training_mode );

            forward_executed_ = false;
        }

    private:

        AttentionType& requireAttention() const
        {
            if ( !attn_ )
                throw std::logic_error( std::format( "LlamaBlock '{}': no KV cache before build", this->getName() ) );

            return *attn_;
        }

        LlamaConfig config_;
        bool forward_executed_{ false };

        // Pre-computed at build -- reused every forward/backward call.
        shape_t q_shape_;
        shape_t k_shape_;
        dim_t q_offset_{ 0 };

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };

        // Components
        std::shared_ptr<RmsNormType> rms1_{ nullptr };
        std::shared_ptr<LinearType> qkv_proj_{ nullptr };
        std::shared_ptr<RopeType> rope_{ nullptr };
        std::shared_ptr<AttentionType> attn_{ nullptr };
        std::shared_ptr<LinearType> out_proj_{ nullptr };
        std::shared_ptr<ResidualType> res1_{ nullptr };
        std::shared_ptr<RmsNormType> rms2_{ nullptr };
        std::shared_ptr<LinearType> fc_gate_up_{ nullptr };
        std::shared_ptr<SwiGLUType> swiglu_{ nullptr };
        std::shared_ptr<LinearType> fc_down_{ nullptr };
        std::shared_ptr<ResidualType> res2_{ nullptr };

        // Split scratch: self-allocated at build, or the transformer workspace's set (installSharedWorkspace), which
        // every layer views prefixes of.
        std::shared_ptr<TensorType> q_{ nullptr };
        std::shared_ptr<TensorType> k_{ nullptr };
        std::shared_ptr<TensorType> v_{ nullptr };

        LlamaBlockWorkspace<TDeviceType, TPrecision> workspace_{};
        bool workspace_installed_{ false };

        // Backward scratch.
        std::unique_ptr<TensorType> d_res1_accum_{ nullptr };
        std::unique_ptr<TensorType> d_input_{ nullptr };

        // Cached forward activations (valid between forward() and backward()).
        TensorType* last_rms1_out_{ nullptr };
        TensorType* last_qkv_out_{ nullptr };
        TensorType* last_attn_out_{ nullptr };
        TensorType* last_out_proj_out_{ nullptr };
        TensorType* last_res1_out_{ nullptr };
        TensorType* last_rms2_out_{ nullptr };
        TensorType* last_gate_up_out_{ nullptr };
        TensorType* last_swiglu_out_{ nullptr };
        TensorType* last_ffn_out_{ nullptr };
        TensorType* last_res2_out_{ nullptr };

        void createGraph()
        {
            const std::int64_t model_dim = config_.getModelDim();
            const std::int64_t n_heads = config_.getNumHeads();
            const std::int64_t n_kv = config_.getNumKVHeads();
            const std::int64_t head_dim = model_dim / n_heads;
            const std::int64_t qkv_dim = (n_heads + 2 * n_kv) * head_dim;
            const std::int64_t hidden_dim = config_.getHiddenDimension() > 0 ? config_.getHiddenDimension() : model_dim * 4;

            const std::string name = this->getName();

            // Pre-attention RMSNorm.
            auto preattn_norm_config = RmsNormConfig( shape_t{ model_dim } )
                .withEpsilon( config_.getRMSNormEpsilon() )
                .withBias( false );
            auto rmsn_1 = std::make_shared<RmsNormType>( name + ".rmsn_1", preattn_norm_config );
            this->addComponent( rmsn_1 );

            // First residual.
            auto res1_cfg = ResidualConfig{};
            auto res1 = std::make_shared<ResidualType>( name + ".res_1", res1_cfg );
            this->addComponent( res1 );

            // Fused QKV projection: model_dim -> (n_heads + 2*n_kv) * head_dim
            auto qkv_cfg = LinearConfig( model_dim, qkv_dim )
                .withBias( false );

            auto qkv_proj = std::make_shared<LinearType>( name + ".fc_qkv_proj", qkv_cfg );
            this->addComponent( qkv_proj );

            // RoPE.
            auto rope_cfg = RopeConfig( model_dim, n_heads, n_kv, config_.getMaxSequenceLength() )
                .withBase( config_.getRoPETheta() )
                .withFrequencyScaling( config_.getRoPEFrequencyScaling() );

            auto rope = std::make_shared<RopeType>( name + ".rope", rope_cfg );
            this->addComponent( rope );

            // GQA.
            auto gqa_cfg = GqaConfig( model_dim, n_heads, n_kv );
            auto attn = std::make_shared<AttentionType>( name + ".gqa", gqa_cfg );
            this->addComponent( attn );

            // ----------------------------------------------------------------
            // Llama 3.2 FFN Block
            // ----------------------------------------------------------------

            // Fused gate+up projection: model_dim -> 2 * hidden_dim  [gate | up]
            auto gate_up_cfg = LinearConfig( model_dim, 2 * hidden_dim )
                .withBias( false );

            auto fc_gate_up = std::make_shared<LinearType>( name + ".fc_gate_up", gate_up_cfg );
            this->addComponent( fc_gate_up );

            // SwiGLU: 2 * hidden_dim -> hidden_dim.
            auto swiglu_cfg = SwigluConfig();
            auto swiglu = std::make_shared<SwiGLUType>( name + ".sglu", swiglu_cfg );
            this->addComponent( swiglu );

            // Down projection: hidden_dim -> model_dim.
            auto fc_down_cfg = LinearConfig( hidden_dim, model_dim )
                .withBias( false );

            auto fc_down = std::make_shared<LinearType>( name + ".fc_down", fc_down_cfg );
            this->addComponent( fc_down );

            // ----------------------------------------------------------------

            // Output projection.
            auto out_proj_cfg = LinearConfig( model_dim, model_dim )
                .withBias( false );

            auto out_proj = std::make_shared<LinearType>( name + ".fc_out_proj", out_proj_cfg );
            this->addComponent( out_proj );

            // Post-attention RMSNorm.
            auto ln2_cfg = RmsNormConfig(shape_t{ model_dim } )
                .withEpsilon( config_.getRMSNormEpsilon() )
                .withBias( false );

            auto ln2 = std::make_shared<RmsNormType>( name + ".rmsn_2", ln2_cfg, std::nullopt );
            this->addComponent( ln2 );

            // Second residual.
            auto res2_cfg = ResidualConfig{};
            auto res2 = std::make_shared<ResidualType>( name + ".res_2", res2_cfg, std::nullopt );
            this->addComponent( res2 );
        }

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            if ( input_shape.size() != 3 )
            {
                throw std::invalid_argument( std::format(
                    "LlamaBlock: input must be rank 3 [B, T, model_dim], got rank {}",
                    input_shape.size() ) );
            }

            if ( input_shape.back() != config_.getModelDim() )
            {
                throw std::invalid_argument( std::format(
                    "LlamaBlock: model dim mismatch -- expected {}, got {}",
                    config_.getModelDim(), input_shape.back() ) );
            }
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.size() != 3 )
            {
                throw std::invalid_argument(
                    "LlamaBlock: input must be [B, T, model_dim]" );
            }

            if ( input_shape.back() != config_.getModelDim() )
            {
                std::ostringstream oss;
                oss << "LlamaBlock: model_dim mismatch -- expected "
                    << config_.getModelDim() << ", got " << input_shape.back();
                throw std::invalid_argument( oss.str() );
            }
        }
    };
}
