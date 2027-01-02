/**
 * @file CudaGqaOp.ixx
 * @brief CUDA Grouped-Query Attention (GQA) operation using cuBLASLt.
 */

module;
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "Kernels/CudaGqa.cuh"

export module Compute.CudaGqaOp;

import std;
import :Dispatch;
import :Plans;

import Dnn.Components.GqaConfig;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.ComponentConfig;
import Compute.OperationBase;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceType;
import Compute.IExecutionContext;
import Compute.ExecutionContext;
import Compute.OperationType;
import Dnn.Component;
import Compute.MemoryResource;
import Compute.CpuMemoryResource;
import Compute.CudaDeviceMemoryResource;
import Compute.CudaTensorDataType;
import Compute.CudaDevice;
import Compute.IKvInference;
import Compute.GqaState;
import Compute.KvCacheView;
import Compute.LentCacheRows;
import Compute.KvCachePlanes;
import Compute.CudaKvCacheCopy;
import Compute.CublasLtPlan;
import CublasLt.Error;
import Logging.Logger;

import Cuda.Debug;

namespace Mila::Dnn::Compute::Cuda::Gqa
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute::Cuda;

    /**
     * @brief CUDA Grouped-Query Attention operation (inference only).
     *
     * GQA generalises MHA by allowing num_kv_heads < num_heads. Every group of
     * (num_heads / num_kv_heads) Q heads shares a single K/V head, reducing
     * KV cache memory and bandwidth proportionally to the group size.
     *
     * cuBLASLt plans are built against the compact [B, NKV, T, HS] layout with
     * grouped head strides (GS Q heads folded into M, batch_count = B * NKV), so
     * K and V are never materialized into an expanded [B, NH, T, HS] buffer. The
     * KV cache is the only retained allocation; all transient scratch is supplied
     * via setState() from the shared LlamaTransformer workspace. See GqaMemory.md
     * Phase 1 and Phase 2. A training backward() is a future aspiration and is not
     * implemented (Llama 3.x is inference only).
     *
     * Prefill pass (with KV cache):
     *  1. kvcache_write_kv          -> append K/V into compact [B,NKV,T,HS] cache
     *  2. permute_q_compact         -> Q [B,NH,chunk,HS] scratch
     *  3. qk plan                   -> preatt [B,NH,chunk,T]
     *  4. prefill_softmax           -> att [B,NH,chunk,T]
     *  5. att-value plan            -> v_out [B,NH,chunk,HS]
     *  6. prefill_unpermute_output  -> Y [B,chunk,C]
     *
     * Decode pass (one token; or a few in a row from the decode position, Gemma4Mtp.md 4.7, through the fused
     * kernel only):
     *  1. kvcache_write_kv          -> append the tokens' K/V into the cache
     *  2. permute_q_compact         -> single Q token [B,NH,1,HS] scratch
     *  3. qk decode plan            -> preatt_decode [B,NH,1,T]
     *  4. softmax_decode            -> att_decode
     *  5. att-value decode plan     -> v_out_decode [B,NH,1,HS]
     *  6. unpermute_output          -> Y [B,1,C]
     *
     * @tparam TPrecision Tensor element type and cuBLASLt data/compute type.
     * @tparam kBounded   When true (SlidingWindowKvCache policy), the KV cache is
     *                    bounded to a sliding-window ring of capacity
     *                    min(T, window + prefill_chunk - 1) instead of the full
     *                    context T. When false (NoKvCompression), capacity == T and
     *                    the path is byte-identical to the unbounded cache. See
     *                    SlidingWindowKvCache.md.
     * @tparam kFp8Cache  When true (PerTokenKvFp8 policy), the cache holds E4M3 codes and one FP32 scale per KV
     *                    head per token, written by the FP8 cache write and read only by the fused flash prefill
     *                    and fused decode kernels; a geometry those kernels do not serve is refused at build, and
     *                    flash off is refused at prefill or decode. BF16 only (Quantization.md, Part III). With
     *                    kBounded, the ring holds the codes (SlidingWindowKvFp8 policy).
     */
    export template<TensorDataType TPrecision, bool kBounded = false, bool kFp8Cache = false>
        requires PrecisionSupportedOnDevice<TPrecision, DeviceType::Cuda>
            && ( !kFp8Cache || TPrecision == TensorDataType::BF16 )
    class CudaGqaOp : public Operation<DeviceType::Cuda, TPrecision>, public IKvInference
    {
    public:
        using MR = CudaDeviceMemoryResource;
        using TensorType = Tensor<TPrecision, MR>;
        using NativeType = typename Mila::Dnn::Compute::Cuda::TensorDataTypeMap<TPrecision>::device_type;

        /// Whether a prefill limits its rows by the context's key bounds: the fused kernels do, which are BF16's.
        static constexpr bool kReadsPrefillKeyBounds = std::is_same_v<NativeType, nv_bfloat16>;
        using CacheTensorType = std::conditional_t<kFp8Cache, Tensor<TensorDataType::FP8_E4M3, MR>, TensorType>;
        using CacheNativeType = std::conditional_t<kFp8Cache, __nv_fp8_e4m3, NativeType>;
        using ScaleTensorType = Tensor<TensorDataType::FP32, MR>;
        using CudaExecutionContext = ExecutionContext<DeviceType::Cuda>;
        using ConfigType = GqaConfig;

        CudaGqaOp( IExecutionContext* context, const GqaConfig& config )
            : context_( validateExecutionContext_<DeviceType::Cuda>( context, "CudaGqaOp" ) )
            , config_( config )
        {
            config_.validate();
        }

        // No learnable parameters -- GQA weights live in the projection layers.
        void setParameters( ITensor*, ITensor* ) override
        {
        }

        void setGradients( ITensor*, ITensor* ) override
        {
        }

        /**
         * @brief Wire the shared transient scratch buffers for the optimized inference path.
         *
         * Called once per build by LlamaTransformer after all blocks are built. The tensors
         * are owned by LlamaTransformer and shared across all GQA layers sequentially.
         * Must be called before prefill() or decode().
         *
         * @param state Non-owning pointers to the shared workspace tensors. All slots must
         *              be non-null for the optimized inference path.
         */
        void setState( const GqaState& state )
        {
            if ( state.q_permute )
                q_permute_opt_ = static_cast<NativeType*>(state.q_permute->rawData());

            if ( state.preatt )
                preatt_opt_ = static_cast<NativeType*>(state.preatt->rawData());

            if ( state.att )
                att_opt_ = static_cast<NativeType*>(state.att->rawData());

            if ( state.v_out )
                v_out_opt_ = static_cast<NativeType*>(state.v_out->rawData());

            if ( state.preatt_decode )
                preatt_decode_opt_ = static_cast<NativeType*>(state.preatt_decode->rawData());

            if ( state.att_decode )
                att_decode_opt_ = static_cast<NativeType*>(state.att_decode->rawData());

            if ( state.v_out_decode )
                v_out_decode_opt_ = static_cast<NativeType*>(state.v_out_decode->rawData());
        }

        void initializeKvCache( dim_t batch_size, dim_t max_sequence_length ) override
        {
            if ( !this->isBuilt() )
                throw std::runtime_error(
                    "CudaGroupedQueryAttentionOp::initializeKvCache requires build() first" );

            if ( batch_size != B_ )
                throw std::invalid_argument(
                    "CudaGroupedQueryAttentionOp::initializeKvCache batch size mismatch" );

            if ( max_sequence_length <= 0 || max_sequence_length > T_ )
                throw std::invalid_argument(
                    "CudaGroupedQueryAttentionOp::initializeKvCache max_sequence_length out of range" );

            active_max_seq_len_ = narrowToKernelIndex( max_sequence_length );
            kv_cache_enabled_ = true;
        }

        // The fill count is the network's (DecodeGraph.md 4.3); the cache itself is only positional.
        void resetKvCache() override
        {
        }

        /**
         * @brief This op's cache, for attention another component runs over it without writing.
         *
         * @throws std::logic_error Before initializeKvCache(): there is no cache to view.
         */
        [[nodiscard]] KvCacheView getKvCacheView() const
        {
            ensureKvCacheEnabled();

            KvCacheView view;
            view.keys = k_opt_;
            view.values = v_opt_;
            view.key_scales = k_scale_opt_;
            view.value_scales = v_scale_opt_;
            view.capacity = cache_capacity_;
            view.num_kv_heads = NKV_;
            view.head_size = HS_;
            view.window = window_;
            view.fp8 = kFp8Cache;

            return view;
        }

        /**
         * @brief The cache's rows of keys and values, one entry a KV head of each, for other data to use until a pass writes
         *        them; none unless both prefill and decode run the fused kernels.
         *
         * Those read only rows a pass has written, where the unfused decode reads the whole capacity
         * (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1). An FP8 cache's scales are not lent.
         */
        [[nodiscard]] std::vector<LentCacheRows> lendCacheRows() const
        {
            std::vector<LentCacheRows> lent;

            if ( kBounded || !use_flash_prefill_ || !fusedDecodeRuns() )
                return lent;

            const std::size_t row_bytes = static_cast<std::size_t>( HS_ ) * sizeof( CacheNativeType );

            for ( CacheNativeType* tensor : { k_opt_, v_opt_ } )
            {
                for ( int plane = 0; plane < B_ * NKV_; ++plane )
                {
                    lent.push_back( { reinterpret_cast<std::byte*>( tensor )
                        + static_cast<std::size_t>( plane ) * static_cast<std::size_t>( cache_capacity_ ) * row_bytes,
                        cache_capacity_, row_bytes } );
                }
            }

            return lent;
        }

        bool rewindKvCache( dim_t position, dim_t cached_length ) override
        {
            if ( position < 0 || position > cached_length )
                return false;

            if constexpr ( kBounded )
            {
                // Ring validity: the resident rows are the last cache_capacity_
                // written positions. A continuation from `position` attends down to
                // position - window_, so the stale tail [position, cached_length)
                // must not have wrapped over that range:
                //   cached_length - position <= cache_capacity_ - window_
                // (the capacity is window + prefill_chunk - 1, so up to one chunk
                // minus one of stale tokens is tolerated).
                if ( cached_length - position > cache_capacity_ - window_ )
                    return false;
            }

            return true;
        }

        [[nodiscard]] std::size_t kvCacheStateBytes( dim_t cached_length ) const override
        {
            ensureKvCacheEnabled();

            return Compute::kvCacheStateBytes( cachePlanes(), savedRows( cached_length ) );
        }

        void copyKvCacheOut( dim_t cached_length, std::span<std::byte> destination ) override
        {
            ensureKvCacheEnabled();

            enqueueKvCacheRowsToHost( cachePlanes(), savedRows( cached_length ), destination, context_->getStream() );
        }

        void copyKvCacheIn( dim_t cached_length, std::span<const std::byte> source ) override
        {
            ensureKvCacheEnabled();

            enqueueKvCacheRowsFromHost( cachePlanes(), savedRows( cached_length ), source, context_->getStream() );
        }

        void prefill(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            dim_t position_offset ) override
        {
            ensureKvCacheEnabled();

            if constexpr ( kFp8Cache )
                prefillFp8Cache( q, k, v, output, narrowToKernelIndex( position_offset ) );
            else
                prefill_optimized( q, k, v, output, narrowToKernelIndex( position_offset ) );
        }

        void decode(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            dim_t position ) override
        {
            ensureKvCacheEnabled();

            if constexpr ( kFp8Cache )
                decodeFp8Cache( q, k, v, output, narrowToKernelIndex( position ) );
            else
                decode_optimized( q, k, v, output, narrowToKernelIndex( position ) );
        }

        /**
         * @brief A decode that attends only the cache positions `selected` names (Qwen4.md 3.3): one token, or a few in a
         *        row from the decode position (Gemma4Mtp.md 4.7), up to BuildContext::withDecodeTokens.
         *
         * The tokens' K/V are written to the cache as decode() writes them; each token's selected rows are then copied into a
         * compact buffer of GqaConfig::getSelectedKeys() rows, in the cache's own format, and attended there, by the
         * fused kernel where decode() would use it and by the cuBLASLt pipeline otherwise. Several tokens are attended one at a
         * time, so each output is its one-token decode's bit for bit. `selected` is [B, T, selected_keys] INT32, a row a
         * token: ascending cache positions then -1, as QsaIndexer writes it, naming the token's own position and none
         * past it. When the cache holds no more positions than a selection, every selection names them all and this is
         * decode().
         *
         * @throws std::logic_error When the config declared no selected keys.
         * @throws std::invalid_argument When `selected` is not [B, T, selected_keys] INT32, q holds more tokens than the
         *         op was built for, or several over more than one sequence.
         */
        void decodeSelected(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            dim_t position,
            const ITensor& selected )
        {
            ensureKvCacheEnabled();

            if ( selected_keys_ == 0 )
            {
                throw std::logic_error(
                    "CudaGqaOp::decodeSelected: this op was built without selected keys (GqaConfig::withSelectedKeys)" );
            }

            const shape_t expected{ B_, q.shape()[ 1 ], selected_keys_ };

            if ( selected.getDataType() != TensorDataType::INT32 || selected.shape() != expected )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::decodeSelected: the selection must be INT32 [{}, {}, {}]", B_, q.shape()[ 1 ], selected_keys_ ) );
            }

            if ( q.shape()[ 1 ] != 1 && B_ != 1 )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::decodeSelected: {} tokens of {} sequences; several tokens are decoded for one sequence",
                    q.shape()[ 1 ], B_ ) );
            }

            if constexpr ( !kBounded )
            {
                if ( k_selected_opt_ == nullptr )
                {
                    if constexpr ( kFp8Cache )
                        decodeFp8Cache( q, k, v, output, narrowToKernelIndex( position ) );
                    else
                        decode_optimized( q, k, v, output, narrowToKernelIndex( position ) );

                    return;
                }

                decodeSelectedRows( q, k, v, output, narrowToKernelIndex( position ),
                    static_cast<const int*>( selected.rawData() ) );
            }
        }

        /**
         * @brief Write a run of tokens' K/V to the cache as a prefill writes them, attending nothing: rows a later token
         *        attends and whose own output nothing reads.
         *
         * @throws std::logic_error      On a sliding window's cache.
         * @throws std::invalid_argument When the run passes the cache's end.
         */
        void writeKeysValues( const ITensor& k, const ITensor& v, dim_t position )
        {
            ensureKvCacheEnabled();

            if constexpr ( kBounded )
            {
                throw std::logic_error( "CudaGqaOp::writeKeysValues: a sliding window's cache is written by its prefill" );
            }
            else
            {
                const dim_t rows = k.shape()[ 1 ];

                if ( position < 0 || position + rows > active_max_seq_len_ )
                {
                    throw std::invalid_argument( std::format(
                        "CudaGqaOp::writeKeysValues: {} tokens from position {} exceed the cache's {}", rows, position,
                        active_max_seq_len_ ) );
                }

                writeCacheRows( k, v, narrowToKernelIndex( rows ), narrowToKernelIndex( position ), nullptr );
            }
        }

        /**
         * @brief A prefill chunk in which each query attends only the cache positions its row of `selected` names.
         *
         * The chunk's K/V are written to the cache as prefill() writes them. While every query of the chunk sees no
         * more positions than a selection holds, every selection names them all and this is prefill(). Past that, each
         * query attends its own selected rows straight from the cache. `selected` is [B, T, selected_keys] INT32,
         * ascending positions then -1, as QsaIndexer writes it.
         *
         * @throws std::logic_error When the config declared no selected keys, or the prefill carries key bounds.
         * @throws std::invalid_argument When `selected` is not [B, T, selected_keys] INT32.
         */
        void prefillSelected(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            dim_t position_offset,
            const ITensor& selected )
        {
            ensureKvCacheEnabled();

            if ( selected_keys_ == 0 )
            {
                throw std::logic_error(
                    "CudaGqaOp::prefillSelected: this op was built without selected keys (GqaConfig::withSelectedKeys)" );
            }

            const shape_t expected{ B_, q.shape()[ 1 ], selected_keys_ };

            if ( selected.getDataType() != TensorDataType::INT32 || selected.shape() != expected )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::prefillSelected: the selection must be INT32 [{}, {}, {}]", B_, q.shape()[ 1 ], selected_keys_ ) );
            }

            if constexpr ( !kBounded )
            {
                const int position = narrowToKernelIndex( position_offset );
                const int chunk_len = static_cast<int>( q.shape()[ 1 ] );

                if ( position + chunk_len <= selected_keys_ )
                {
                    if constexpr ( kFp8Cache )
                        prefillFp8Cache( q, k, v, output, position );
                    else
                        prefill_optimized( q, k, v, output, position );

                    return;
                }

                prefillSelectedRows( q, k, v, output, position, static_cast<const int*>( selected.rawData() ) );
            }
        }

        // ====================================================================
        // build / forward / backward
        // ====================================================================

        void build( const BuildContext& context ) override
        {
            const shape_t& input_shape = context.inputShape();

            validateInputShape( input_shape );

            B_ = static_cast<int>(input_shape[ 0 ]);
            T_ = static_cast<int>(input_shape[ 1 ]);

            NH_ = static_cast<int>(config_.getNumHeads());
            NKV_ = static_cast<int>(config_.getNumKvHeads());
            HS_ = static_cast<int>(config_.getHeadDim());
            C_ = static_cast<int>(config_.getModelDim());
            GS_ = NH_ / NKV_;
            window_ = static_cast<int>(config_.getWindow());
            attention_scale_ = config_.getAttentionScale();

            // The transformer decides fused decode on the context, so its scratch is known when
            // the network reserves; a test may still switch it on after build.
            use_flash_decode_ = use_flash_decode_ || context.usesFusedDecode();
            decode_tokens_ = static_cast<int>( context.getDecodeTokens() );

            // Tuned prefill chunk size, threaded down from LlamaTransformer via BuildContext.
            // Training-mode contexts carry no prefill size; fall back to the full sequence
            // length so the (vestigial) prefill plans are still built with a valid row count.
            const std::int64_t prefill_size = context.getPrefillSize();
            prefill_chunk_size_ = static_cast<int>( prefill_size > 0 ? prefill_size : T_ );

            cache_capacity_ = resolveCacheCapacity( context );

            active_max_seq_len_ = T_;
            kv_cache_enabled_ = false;

            selected_keys_ = static_cast<int>( config_.getSelectedKeys() );

            if constexpr ( kFp8Cache )
            {
                requireFp8CacheServed( HS_, GS_, cache_capacity_, selected_keys_ );
            }

            if constexpr ( kBounded )
            {
                if ( selected_keys_ > 0 )
                {
                    throw std::invalid_argument(
                        "CudaGqaOp: a selected decode reads a global cache, and this op holds a sliding window's ring" );
                }
            }

            if ( selected_keys_ > 0 && !cuda_gqa_selected_prefill_supported( HS_, GS_ ) )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp: the selected prefill does not serve head size {} with {} query heads per KV head",
                    HS_, GS_ ) );
            }

            initializeState_optimized( context );

            cublaslt_handle_ = context_->getCublasLtHandle();

            if ( !cublaslt_handle_ )
                throw std::runtime_error(
                    "CudaGroupedQueryAttentionOp requires cuBLASLt. "
                    "Ensure CUDA 10.1 or newer." );

            if constexpr ( !kFp8Cache )
            {
                buildCublasLtPlans_optimized();
            }

            Operation<DeviceType::Cuda, TPrecision>::build( context );
        }

        // ====================================================================
        // FUTURE: GQA training path (not implemented -- Llama 3.x is inference only)
        //
        // These are the standalone full-sequence (non-KV-cache) training entry
        // points. They are throwing stubs today so the GroupedQueryAttention
        // component contract compiles; drive GQA via prefill()/decode() for
        // inference. The bodies are intentionally left unimplemented rather than
        // ported, because the retired legacy versions ran on the EXPANDED
        // [B,NH,T,HS] layout that this op no longer allocates.
        //
        // A real implementation is a deliberate future design task. An open
        // question (see GqaMemory.md): keep the expanded layout for training (its
        // expand_kv <-> reduce_kv_grad pairing makes the gradient clean) or derive
        // the backward on the compact NKV layout used for inference. The retired
        // expanded-layout sketch -- preserved here as the structural starting point,
        // never numerically validated -- was:
        //
        //   forward  (full sequence, caches preatt/att [B,NH,T,T], v_out [B,NH,T,HS]):
        //     1. permute_qkv      -> Q[B,NH,T,HS], K/V[B,NKV,T,HS]
        //     2. expand_kv        -> k_exp/v_exp [B,NH,T,HS]
        //     3. qk score gemm    -> preatt [B,NH,T,T]
        //     4. softmax_forward  -> att
        //     5. att-value gemm   -> v_out [B,NH,T,HS]
        //     6. unpermute_output -> Y [B,T,NH*HS]
        //
        //   backward (needs dq/dK/dV, dK_exp/dV_exp, dpreatt/datt/dVout buffers):
        //     1. unpermute_backward -> dVout
        //     2. dV_exp = att^T @ dVout
        //     3. dAtt  = dVout @ v_exp^T
        //     4. softmax_backward   -> dPreatt
        //     5. dQ    = dPreatt @ k_exp
        //     6. dK_exp = dPreatt^T @ Q
        //     7. reduce_kv_grad     -> dK/dV [B,NKV,T,HS] (sum over group)
        //     8. permute_backward   -> dX [B,T,(NH+2*NKV)*HS]
        // ====================================================================

        void forward( const ITensor&, ITensor& ) const
        {
            throw std::runtime_error(
                "CudaGqaOp::forward (standalone training path) is not implemented; "
                "GQA is inference only - drive via prefill()/decode()." );
        }

        void backward( const ITensor&, const ITensor&, ITensor& ) const
        {
            throw std::runtime_error(
                "CudaGqaOp::backward is not implemented; GQA is inference only. "
                "See the FUTURE note above for the retired expanded-layout sketch." );
        }

        // ====================================================================
        // Operation interface
        // ====================================================================

        OperationType getOperationType() const override
        {
            return OperationType::GroupedQueryAttentionOp;
        }

        std::string getName() const override
        {
            return "Cuda::GqaOp";
        }

        const GqaConfig& getConfig() const
        {
            return config_;
        }

        std::size_t getStateMemorySize() const override
        {
            return state_memory_size_;
        }

        /**
         * @brief KV cache bytes build( context ) would allocate, without allocating.
         *
         * The term that scales with context length, and therefore the one the whole
         * footprint mechanism exists to report. Mirrors initializeState_optimized():
         * K and V, each [B, NKV, capacity, HS] in the compact NKV layout. All transient
         * scratch is wired in via setState() from the transformer's shared workspace and
         * is counted there, not here.
         */
        std::size_t getRequiredStateMemorySize( const BuildContext& context ) const override
        {
            const shape_t& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const dim_t batch = input_shape[ 0 ];
            const dim_t capacity = resolveCacheCapacity( context );
            const dim_t kv_heads = config_.getNumKvHeads();
            const dim_t head_dim = config_.getHeadDim();
            const dim_t selected_keys = config_.getSelectedKeys();

            if constexpr ( kFp8Cache )
            {
                // Refused when priced as well as at build, so a plan never prices a cache its load cannot build.
                requireFp8CacheServed( static_cast<int>( head_dim ), static_cast<int>( config_.getNumHeads() / kv_heads ),
                    static_cast<int>( capacity ), static_cast<int>( selected_keys ) );
            }

            const std::size_t granularity = context.getAllocationGranularity();

            // K and V over `rows` positions, and for an FP8 cache one FP32 scale per row of each.
            const auto rowsBytes = [&]( dim_t rows ) -> std::size_t
            {
                if constexpr ( kFp8Cache )
                {
                    return 2 * occupiedDeviceBytes( storageBytes<TensorDataType::FP8_E4M3>( batch * kv_heads * rows * head_dim ), granularity )
                        + 2 * occupiedDeviceBytes( storageBytes<TensorDataType::FP32>( batch * kv_heads * rows ), granularity );
                }
                else
                {
                    return 2 * occupiedDeviceBytes( storageBytes<TPrecision>( batch * kv_heads * rows * head_dim ), granularity );
                }
            };

            std::size_t bytes = rowsBytes( capacity );

            // The compact copy a selected decode attends, built only when a selection can be shorter than the cache.
            if ( selected_keys > 0 && selected_keys < capacity )
                bytes += rowsBytes( selected_keys ) + occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( 1 ), granularity );

            return bytes;
        }

        std::size_t getScratchBytes() const override
        {
            return std::max( fusedDecodeScratchBytes( kFp8Cache || use_flash_decode_, B_, NH_, NKV_, HS_, decode_tokens_ ),
                selectedPrefillScratchBytes( B_, prefill_chunk_size_, NH_, NKV_, HS_, cache_capacity_, selected_keys_ ) );
        }

        std::size_t getRequiredScratchBytes( const BuildContext& context ) const override
        {
            const shape_t& input_shape = context.inputShape();

            validateInputShape( input_shape );

            const int batch = static_cast<int>( input_shape[ 0 ] );
            const int heads = static_cast<int>( config_.getNumHeads() );
            const int kv_heads = static_cast<int>( config_.getNumKvHeads() );
            const int head_size = static_cast<int>( config_.getHeadDim() );
            const std::int64_t prefill_size = context.getPrefillSize();

            // The FP8 cache always decodes through the fused kernel.
            return std::max(
                fusedDecodeScratchBytes( kFp8Cache || use_flash_decode_ || context.usesFusedDecode(),
                    batch, heads, kv_heads, head_size, static_cast<int>( context.getDecodeTokens() ) ),
                selectedPrefillScratchBytes( batch, static_cast<int>( prefill_size > 0 ? prefill_size : input_shape[ 1 ] ),
                    heads, kv_heads, head_size, resolveCacheCapacity( context ),
                    static_cast<int>( config_.getSelectedKeys() ) ) );
        }

        /**
         * @brief KV cache row count resolved at build time.
         *
         * Equals the context length T for the unbounded cache (kBounded == false)
         * and min(T, window + prefill_chunk - 1) for the bounded sliding-window
         * ring (kBounded == true). Exposed for the bounded-vs-oracle parity tests
         * (SlidingWindowKvCache.md 7.1).
         */
        int getCacheCapacity() const noexcept
        {
            return cache_capacity_;
        }

        static constexpr bool isBounded() noexcept
        {
            return kBounded;
        }

        /**
         * @brief Runtime A/B toggle for the FlashAttention prefill path (test hook).
         *
         * Affects both BF16 instantiations -- the unbounded/global kernel and the
         * bounded sliding-window ring variant; FP32 always runs the cuBLASLt pipeline
         * regardless. Lets a single test process run the flash and cuBLASLt paths
         * back-to-back and diff their outputs (GqaFlashAttention.md section 10).
         * Defaults to false (cuBLASLt); the Gemma transformer enables it explicitly
         * above the context threshold.
         */
        void setUseFlashPrefill( bool enabled ) noexcept
        {
            use_flash_prefill_ = enabled;
        }

        /**
         * @brief Whether this op's prefill can run the fused flash kernel at `head_size`.
         *
         * BF16 only, and the unbounded and ring kernels serve different head sizes. A caller that sizes the shared
         * score buffer for flash must ask first: flash switched on at an unsupported head size throws at prefill.
         */
        /// Whether the unfused pipeline is the faster prefill at `head_size` given a block of score rows: at none on CUDA.
        static bool prefersUnfusedPrefill( dim_t )
        {
            return false;
        }

        static bool supportsFlashPrefill( dim_t head_size )
        {
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                return Detail::cuda_gqa_kernels<NativeType>::flash_prefill_supported(
                    static_cast<int>( head_size ), kBounded );
            }
            else
            {
                return false;
            }
        }

        /**
         * @brief Runtime A/B toggle for the fused decode-attention path (test hook).
         *
         * When enabled, BF16 decode routes through cuda_gqa_decode_attention_bf16 --
         * one streaming online-softmax kernel over the live attention band --
         * instead of the cuBLASLt QK -> softmax_decode -> AV pipeline (which reads
         * the FULL allocated cache_capacity_ every token). Both kBounded
         * instantiations share the fused kernel. FP32 and unsupported geometries
         * always run cuBLASLt. Defaults to false so a single test process can diff
         * the two paths back-to-back; the transformers enable it explicitly.
         */
        void setUseFlashDecode( bool enabled ) noexcept
        {
            use_flash_decode_ = enabled;
        }

    private:

        /// Only the FP8 write, the fused flash prefill and the fused decode read an FP8 cache; there is no cuBLASLt
        /// path to fall back to. With a selection, only the packed kernel's selected prefill does.
        static void requireFp8CacheServed( int head_size, int group_size, int cache_capacity, int selected_keys )
        {
            if ( !Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv_fp8_supported( head_size )
                || !Detail::cuda_gqa_kernels<NativeType>::flash_prefill_fp8_supported( head_size )
                || !Detail::cuda_gqa_kernels<NativeType>::decode_attention_supported( head_size, group_size ) )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp: an FP8 KV cache needs the fused kernels, which do not serve head size {} with "
                    "{} query heads per KV head", head_size, group_size ) );
            }

            if ( selected_keys > 0 && !cuda_gqa_selected_prefill_fp8_supported( head_size, group_size, cache_capacity ) )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp: the selected prefill does not read an FP8 KV cache of {} rows at head size {} with {} query "
                    "heads per KV head", cache_capacity, head_size, group_size ) );
            }
        }

        /// The split-K partials the fused decode kernel requests from the context scratch:
        /// BF16 only, and only for a geometry the kernel supports, exactly as decode() routes.
        static std::size_t fusedDecodeScratchBytes(
            [[maybe_unused]] bool fused, [[maybe_unused]] int batch, [[maybe_unused]] int heads,
            [[maybe_unused]] int kv_heads, [[maybe_unused]] int head_size, [[maybe_unused]] int decode_tokens )
        {
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                if ( fused && kv_heads > 0
                    && Detail::cuda_gqa_kernels<NativeType>::decode_attention_supported( head_size, heads / kv_heads ) )
                {
                    return Detail::cuda_gqa_kernels<NativeType>::decode_attention_scratch_bytes(
                        batch, heads, head_size, decode_tokens );
                }
            }

            return 0;
        }

        /// The merged selections a selected prefill of up to @p chunk tokens takes from the context scratch: BF16 only.
        static std::size_t selectedPrefillScratchBytes(
            [[maybe_unused]] int batch, [[maybe_unused]] int chunk, [[maybe_unused]] int heads, [[maybe_unused]] int kv_heads,
            [[maybe_unused]] int head_size, [[maybe_unused]] int cache_capacity, [[maybe_unused]] int selected_keys )
        {
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                if ( selected_keys > 0 && kv_heads > 0 )
                {
                    return cuda_gqa_selected_prefill_scratch_bytes(
                        batch, chunk, heads / kv_heads, head_size, cache_capacity, selected_keys );
                }
            }

            return 0;
        }

        // A/B selector for the FlashAttention prefill path. When true, the BF16 prefill
        // routes through the fused flash kernel -- cuda_gqa_flash_prefill_bf16 (unbounded/
        // global) or cuda_gqa_flash_prefill_ring_bf16 (bounded sliding-window ring) --
        // instead of the cuBLASLt QK->softmax->AV pipeline. A runtime member (not
        // compile-time) so a single test process can diff the two paths back-to-back via
        // setUseFlashPrefill(). DEFAULTS TO FALSE (the safe cuBLASLt path): the Gemma
        // transformer is the source of truth and enables flash explicitly on both layer
        // kinds above a context threshold, coupling it to the reclaimed preatt/att
        // workspace width (GqaFlashAttention.md 5.6). A standalone op left at the default
        // therefore never flashes into a narrow shared buffer. FP32 always cuBLASLt.
        bool use_flash_prefill_{ false };

        // A/B selector for the fused decode-attention path (see setUseFlashDecode).
        // Unlike prefill, no workspace-width coupling: the fused path allocates its
        // split-K partials from the shared ExecutionContext scratch at decode time,
        // and the cuBLASLt fallback's preatt/att_decode buffers stay wired via
        // setState either way.
        bool use_flash_decode_{ false };

        // The most tokens one decode call takes (BuildContext::withDecodeTokens), which its scratch reservation holds.
        int decode_tokens_{ 1 };

        GqaConfig config_;
        CudaExecutionContext* context_;

        // -------- Static model topology (set in build(), never change) --------

        int B_{ 0 };   ///< Batch size
        int T_{ 0 };   ///< Max sequence length
        int C_{ 0 };   ///< Model dim  = NH * HS
        int NH_{ 0 };  ///< Number of Q heads
        int NKV_{ 0 }; ///< Number of KV heads
        int HS_{ 0 };  ///< Head dim   = C / NH
        int GS_{ 0 };  ///< Group size = NH / NKV
        int window_{ 0 }; ///< Sliding-window size (0 = global/unbounded causal)
        float attention_scale_{ 0.0f }; ///< QK softmax scale (config-derived; 1/sqrt(HS) for Llama, 1.0 for Gemma)

        int prefill_chunk_size_{ 0 };
        int selected_keys_{ 0 };    ///< Rows a selected decode attends (GqaConfig::getSelectedKeys); 0 = none
        int cache_capacity_{ 0 };   ///< KV cache row count: T_ unbounded, min(T_, window+chunk-1) bounded
        int active_max_seq_len_{ 0 };
        bool kv_cache_enabled_{ false };

        cublasLtHandle_t cublaslt_handle_{ nullptr };

        // ====================================================================
        // cuBLASLt plans (compact NKV layout, grouped head strides)
        // ====================================================================

        Detail::CublasLtMatMulPlan<NativeType> qk_prefill_plan_optimized_;
        Detail::CublasLtMatMulPlan<NativeType> att_value_prefill_plan_optimized_;
        Detail::CublasLtMatMulPlan<NativeType> qk_decode_plan_optimized_;
        Detail::CublasLtMatMulPlan<NativeType> att_value_decode_plan_optimized_;

        // A selected decode's plans, over the selected_keys_ rows of the compact copy.
        Detail::CublasLtMatMulPlan<NativeType> qk_selected_decode_plan_;
        Detail::CublasLtMatMulPlan<NativeType> att_value_selected_decode_plan_;

        // Keyed on makePlanKey(chunk_len, attended_len). Holds the unbounded causal-
        // triangular prefill plans (attended_len < capacity) and the bounded partial-chunk
        // plans (attended_len == capacity). See GqaAttentionExtent.md.
        std::unordered_map<std::int64_t, Detail::CublasLtMatMulPlan<NativeType>> qk_prefill_plan_cache_optimized_;
        std::unordered_map<std::int64_t, Detail::CublasLtMatMulPlan<NativeType>> att_value_prefill_plan_cache_optimized_;

        // ====================================================================
        // State tensors -- KV cache (compact NKV layout, retained across calls)
        // ====================================================================

        std::shared_ptr<CacheTensorType> k_tensor_;     // [B, NKV, T, HS]
        std::shared_ptr<CacheTensorType> v_tensor_;     // [B, NKV, T, HS]

        // FP8 cache only: one scale per row of K and of V.
        std::shared_ptr<ScaleTensorType> k_scale_tensor_;   // [B, NKV, T]
        std::shared_ptr<ScaleTensorType> v_scale_tensor_;   // [B, NKV, T]

        // A selected decode's compact copy of the rows it attends, as the cache holds them, and the last valid row's index.
        std::shared_ptr<CacheTensorType> k_selected_tensor_;        // [B, NKV, selected_keys, HS]
        std::shared_ptr<CacheTensorType> v_selected_tensor_;        // [B, NKV, selected_keys, HS]
        std::shared_ptr<ScaleTensorType> k_selected_scale_tensor_;  // [B, NKV, selected_keys], FP8 cache only
        std::shared_ptr<ScaleTensorType> v_selected_scale_tensor_;  // [B, NKV, selected_keys], FP8 cache only
        std::shared_ptr<Tensor<TensorDataType::INT32, MR>> selected_end_tensor_;   // [1]

        // ====================================================================
        // Raw device pointers -- KV cache plus shared transient scratch (via setState)
        // ====================================================================

        CacheNativeType* k_opt_{ nullptr };
        CacheNativeType* v_opt_{ nullptr };
        float* k_scale_opt_{ nullptr };
        float* v_scale_opt_{ nullptr };
        NativeType* q_permute_opt_{ nullptr };
        NativeType* preatt_opt_{ nullptr };
        NativeType* att_opt_{ nullptr };
        NativeType* v_out_opt_{ nullptr };
        NativeType* preatt_decode_opt_{ nullptr };
        NativeType* att_decode_opt_{ nullptr };
        NativeType* v_out_decode_opt_{ nullptr };
        CacheNativeType* k_selected_opt_{ nullptr };
        CacheNativeType* v_selected_opt_{ nullptr };
        float* k_selected_scale_opt_{ nullptr };
        float* v_selected_scale_opt_{ nullptr };
        int* selected_end_opt_{ nullptr };

        std::size_t state_memory_size_{ 0 };

        // ====================================================================
        // Private helpers
        // ====================================================================

        void validateInputShape( const shape_t& s ) const
        {
            if ( s.size() != 3 )
                throw std::invalid_argument(
                    "CudaGroupedQueryAttentionOp: input must be rank 3 [B, T, QKV_dim]" );

            const std::int64_t expected =
                (config_.getNumHeads() + 2 * config_.getNumKvHeads()) * config_.getHeadDim();

            if ( s[ 2 ] != expected )
            {
                std::ostringstream oss;
                oss << "CudaGroupedQueryAttentionOp: expected QKV trailing dim "
                    << expected << ", got " << s[ 2 ];
                throw std::invalid_argument( oss.str() );
            }
        }

        void validatePrefillInputShape( const shape_t& s ) const
        {
            validateInputShape( s );

            if ( s[ 1 ] <= 0 || s[ 1 ] > T_ )
                throw std::invalid_argument(
                    "CudaGroupedQueryAttentionOp: prefill sequence length out of range" );
        }

        void validateDecodeInputShape( const shape_t& s ) const
        {
            validateInputShape( s );

            if ( s[ 1 ] != 1 )
                throw std::invalid_argument(
                    "CudaGroupedQueryAttentionOp: decode input must have sequence length 1" );
        }

        /**
         * @brief Bounded sliding-window ring capacity (SlidingWindowKvCache.md D2).
         *
         * The cache need only hold a sliding layer's working set: the window plus one
         * prefill chunk's worth of in-flight keys, never more than the context T. The
         * unbounded path keeps capacity == T, so every downstream extent (allocation,
         * plan inner dim, kernel bounds) is unchanged.
         *
         * Shared by build() and getRequiredStateMemorySize() so the rule is stated once.
         * Reads config_ rather than the window_/T_ members, which build() has not yet
         * assigned when the footprint is asked for.
         */
        int resolveCacheCapacity( const BuildContext& context ) const
        {
            const int sequence_length = static_cast<int>( context.inputShape()[ 1 ] );
            const std::int64_t prefill_size = context.getPrefillSize();
            const int prefill_chunk =
                static_cast<int>( prefill_size > 0 ? prefill_size : sequence_length );

            if constexpr ( kBounded )
            {
                const int window = static_cast<int>( config_.getWindow() );

                if ( window <= 0 )
                    throw std::invalid_argument(
                        "CudaGqaOp<bounded>: SlidingWindowKvCache requires a positive window; "
                        "global/full-attention layers must use NoKvCompression" );

                return std::min( sequence_length, window + prefill_chunk - 1 );
            }
            else
            {
                return sequence_length;
            }
        }

        void ensureKvCacheEnabled() const
        {
            if ( !kv_cache_enabled_ )
                throw std::runtime_error(
                    "CudaGroupedQueryAttentionOp: KV cache must be initialized before "
                    "prefill or decode" );
        }

        static CacheNativeType* raw( const std::shared_ptr<CacheTensorType>& t )
        {
            return static_cast<CacheNativeType*>(t->rawData());
        }

        /// The cache as a saved state copies it: K and V [B, NKV, capacity, HS], and an FP8 cache's scales [B, NKV, capacity].
        std::vector<KvCachePlanes> cachePlanes() const
        {
            const std::size_t planes = static_cast<std::size_t>( B_ ) * NKV_;
            const std::size_t capacity = static_cast<std::size_t>( cache_capacity_ );
            const std::size_t row_bytes = static_cast<std::size_t>( HS_ ) * sizeof( CacheNativeType );

            std::vector<KvCachePlanes> tensors{
                KvCachePlanes{ k_opt_, planes, capacity, row_bytes },
                KvCachePlanes{ v_opt_, planes, capacity, row_bytes } };

            if constexpr ( kFp8Cache )
            {
                tensors.push_back( KvCachePlanes{ k_scale_opt_, planes, capacity, sizeof( float ) } );
                tensors.push_back( KvCachePlanes{ v_scale_opt_, planes, capacity, sizeof( float ) } );
            }

            return tensors;
        }

        std::size_t savedRows( dim_t cached_length ) const
        {
            return savedKvCacheRows( cached_length, active_max_seq_len_, static_cast<std::size_t>( cache_capacity_ ) );
        }

        // ====================================================================
        // initializeState_optimized -- allocates the compact NKV-layout KV cache.
        // Transient scratch is wired externally via setState() from the shared
        // LlamaTransformer workspace.
        // ====================================================================

        void initializeState_optimized( const BuildContext& )
        {
            auto device = context_->getDeviceId();

            // Cache row count is cache_capacity_: T_ for the unbounded cache, or the
            // bounded sliding-window ring capacity (<= T_). All plan and kernel extents
            // below use the same value, so the unbounded path is unchanged.
            const shape_t kv_shape = { B_, NKV_, cache_capacity_, HS_ };

            auto make = [&]<typename TTensor>( const shape_t& shape, const std::string& name )
                {
                    auto tensor = std::make_shared<TTensor>( device, shape, name );
                    state_memory_size_ += occupiedTensorBytes( *tensor );
                    return tensor;
                };

            // KV cache -- compact NKV layout, retained across calls. All transient
            // scratch (Q permute, prefill/decode attention buffers) is wired via
            // setState() from the shared LlamaTransformer workspace.
            k_tensor_ = make.template operator()<CacheTensorType>( kv_shape, "gqa.k" );
            k_opt_ = raw( k_tensor_ );

            v_tensor_ = make.template operator()<CacheTensorType>( kv_shape, "gqa.v" );
            v_opt_ = raw( v_tensor_ );

            if constexpr ( kFp8Cache )
            {
                const shape_t scale_shape = { B_, NKV_, cache_capacity_ };

                k_scale_tensor_ = make.template operator()<ScaleTensorType>( scale_shape, "gqa.k_scale" );
                k_scale_opt_ = static_cast<float*>( k_scale_tensor_->rawData() );

                v_scale_tensor_ = make.template operator()<ScaleTensorType>( scale_shape, "gqa.v_scale" );
                v_scale_opt_ = static_cast<float*>( v_scale_tensor_->rawData() );
            }

            // A cache no longer than a selection is attended whole: every selection names all of it.
            if ( selected_keys_ > 0 && selected_keys_ < cache_capacity_ )
            {
                const shape_t selected_shape = { B_, NKV_, selected_keys_, HS_ };

                k_selected_tensor_ = make.template operator()<CacheTensorType>( selected_shape, "gqa.k_selected" );
                k_selected_opt_ = raw( k_selected_tensor_ );

                v_selected_tensor_ = make.template operator()<CacheTensorType>( selected_shape, "gqa.v_selected" );
                v_selected_opt_ = raw( v_selected_tensor_ );

                if constexpr ( kFp8Cache )
                {
                    const shape_t scale_shape = { B_, NKV_, selected_keys_ };

                    k_selected_scale_tensor_ = make.template operator()<ScaleTensorType>( scale_shape, "gqa.k_selected_scale" );
                    k_selected_scale_opt_ = static_cast<float*>( k_selected_scale_tensor_->rawData() );

                    v_selected_scale_tensor_ = make.template operator()<ScaleTensorType>( scale_shape, "gqa.v_selected_scale" );
                    v_selected_scale_opt_ = static_cast<float*>( v_selected_scale_tensor_->rawData() );
                }

                selected_end_tensor_ = make.template operator()<Tensor<TensorDataType::INT32, MR>>(
                    shape_t{ 1 }, "gqa.selected_end" );
                selected_end_opt_ = static_cast<int*>( selected_end_tensor_->rawData() );
            }
        }

        // ====================================================================
        // The FP8 cache (PerTokenKvFp8): write, then read back through the fused kernels. Every read sees the
        // chunk's own keys as the cache holds them, so prefill and decode read the same values
        // (Quantization.md, Part III, decision 3).
        // ====================================================================

        void prefillFp8Cache(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position_offset )
        {
            const int chunk_len = static_cast<int>( q.shape()[ 1 ] );

            if ( position_offset < 0 || position_offset + chunk_len > active_max_seq_len_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::prefill: position_offset {} + chunk_len {} exceeds max_seq_len {}",
                    position_offset, chunk_len, active_max_seq_len_ ) );
            }

            if ( !use_flash_prefill_ )
            {
                throw std::logic_error(
                    "CudaGqaOp: an FP8 KV cache is read only by the flash prefill; switch it on before prefill" );
            }

            const int* key_bounds = context_->getPrefillKeyBounds( position_offset, chunk_len );
            cudaStream_t stream = context_->getStream();

            Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv_fp8(
                k_opt_, v_opt_, k_scale_opt_, v_scale_opt_,
                static_cast<const NativeType*>( k.rawData() ), static_cast<const NativeType*>( v.rawData() ),
                B_, chunk_len, NKV_, HS_, position_offset, nullptr, cache_capacity_, stream );

            if constexpr ( kBounded )
            {
                Detail::cuda_gqa_kernels<NativeType>::flash_prefill_ring_fp8(
                    static_cast<const NativeType*>( q.rawData() ), k_opt_, v_opt_, k_scale_opt_, v_scale_opt_,
                    static_cast<NativeType*>( output.rawData() ), key_bounds,
                    B_, chunk_len, NH_, NKV_, HS_, cache_capacity_,
                    position_offset, window_, attention_scale_, stream );
            }
            else
            {
                Detail::cuda_gqa_kernels<NativeType>::flash_prefill_fp8(
                    static_cast<const NativeType*>( q.rawData() ), k_opt_, v_opt_, k_scale_opt_, v_scale_opt_,
                    static_cast<NativeType*>( output.rawData() ), key_bounds,
                    B_, chunk_len, NH_, NKV_, HS_, cache_capacity_,
                    position_offset, window_, attention_scale_, stream );
            }
        }

        void decodeFp8Cache(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position )
        {
            const int rows = decodeTokenCount( q, position );
            cudaStream_t stream = context_->getStream();
            const int* device_position = context_->getDecodePosition();

            Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv_fp8(
                k_opt_, v_opt_, k_scale_opt_, v_scale_opt_,
                static_cast<const NativeType*>( k.rawData() ), static_cast<const NativeType*>( v.rawData() ),
                B_, rows, NKV_, HS_, 0, device_position, cache_capacity_, stream );

            // The split-K partials come from the shared context scratch, fetched on every call: it may be
            // reallocated on grow.
            float* split_scratch = static_cast<float*>( context_->getDeviceScratchBuffer(
                Detail::cuda_gqa_kernels<NativeType>::decode_attention_scratch_bytes( B_, NH_, HS_, rows ) ) );

            Detail::cuda_gqa_kernels<NativeType>::decode_attention_fp8(
                static_cast<const NativeType*>( q.rawData() ), k_opt_, v_opt_, k_scale_opt_, v_scale_opt_,
                static_cast<NativeType*>( output.rawData() ), split_scratch,
                B_, NH_, NKV_, HS_, cache_capacity_, device_position, rows, maximumDecodeBand(), window_,
                attention_scale_, stream );
        }

        /// Whether the BF16 cache decodes through the fused kernel: switched on, and a geometry it serves.
        bool fusedDecodeRuns() const
        {
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
                return use_flash_decode_ && Detail::cuda_gqa_kernels<NativeType>::decode_attention_supported( HS_, GS_ );
            else
                return false;
        }

        /**
         * The tokens of a decode call -- one, or a few in a row from the decode position (Gemma4Mtp.md 4.7) -- after
         * checking that the last of them is inside the cache and, on the ring, that writing them evicts no key the
         * first still attends.
         */
        int decodeTokenCount( const ITensor& q, int position ) const
        {
            const int rows = static_cast<int>( q.shape()[ 1 ] );

            if ( rows < 1 || position < 0 || position + rows > active_max_seq_len_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::decode: {} tokens from position {} do not fit the {} positions of the cache",
                    rows, position, active_max_seq_len_ ) );
            }

            // More would grow the shared scratch past its reservation, under any recorded step that captured it.
            if ( rows > decode_tokens_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::decode: {} tokens, and this op was built for decode calls of at most {} "
                    "(BuildContext::withDecodeTokens)", rows, decode_tokens_ ) );
            }

            if constexpr ( kBounded )
            {
                if ( rows > 1 && window_ + rows - 1 > cache_capacity_ )
                {
                    throw std::invalid_argument( std::format(
                        "CudaGqaOp::decode: {} tokens over a window of {} need {} ring rows; the ring holds {}",
                        rows, window_, window_ + rows - 1, cache_capacity_ ) );
                }
            }

            return rows;
        }

        /// The longest band a decode step can attend to: the window, or the whole context when there is none.
        int maximumDecodeBand() const noexcept
        {
            return ( window_ > 0 && window_ < active_max_seq_len_ ) ? window_ : active_max_seq_len_;
        }

        // ====================================================================
        // buildCublasLtPlans_optimized -- plans against the compact [B, NKV, T, HS]
        // layout. GS Q heads are folded into M so batch_count = B * NKV throughout.
        // No expansion buffers required. See GqaMemory.md Phase 1.
        // ====================================================================

        void buildCublasLtPlans_optimized()
        {
            const cudaDataType_t cuda_dt = getCudaDataType();
            cublasComputeType_t compute_type;
            cudaDataType_t scale_type;
            getComputeTypes( compute_type, scale_type );

            // Plans use cache_capacity_ as the K/V cache row count and the preatt
            // column count. For the unbounded cache cache_capacity_ == T_, so these
            // plans are byte-identical to before; for the bounded ring they are sized
            // to the capacity, shrinking the GEMM N dimension to the window working set.
            // Full-width prefill plans (attended_len == cache_capacity_). These serve the
            // bounded ring's full chunks, which attend over every capacity slot. The
            // unbounded path attends only position_offset + chunk_len keys per chunk and
            // routes through the attended-length plan cache instead. See GqaAttentionExtent.md.
            qk_prefill_plan_optimized_ = Detail::build_qk_prefill_plan_optimized<NativeType>(
                cublaslt_handle_,
                B_, NKV_, GS_,
                prefill_chunk_size_, cache_capacity_, HS_, cache_capacity_,
                cuda_dt, compute_type, scale_type );

            att_value_prefill_plan_optimized_ = Detail::build_att_value_prefill_plan_optimized<NativeType>(
                cublaslt_handle_,
                B_, NKV_, GS_,
                prefill_chunk_size_, cache_capacity_, HS_, cache_capacity_,
                cuda_dt, compute_type, scale_type );

            qk_decode_plan_optimized_ = Detail::build_qk_decode_plan_optimized<NativeType>(
                cublaslt_handle_,
                B_, NKV_, GS_,
                cache_capacity_, HS_,
                cuda_dt, compute_type, scale_type );

            att_value_decode_plan_optimized_ = Detail::build_att_value_decode_plan_optimized<NativeType>(
                cublaslt_handle_,
                B_, NKV_, GS_,
                cache_capacity_, HS_,
                cuda_dt, compute_type, scale_type );

            if ( k_selected_opt_ != nullptr )
            {
                qk_selected_decode_plan_ = Detail::build_qk_decode_plan_optimized<NativeType>(
                    cublaslt_handle_,
                    B_, NKV_, GS_,
                    selected_keys_, HS_,
                    cuda_dt, compute_type, scale_type );

                att_value_selected_decode_plan_ = Detail::build_att_value_decode_plan_optimized<NativeType>(
                    cublaslt_handle_,
                    B_, NKV_, GS_,
                    selected_keys_, HS_,
                    cuda_dt, compute_type, scale_type );
            }
        }

        // ====================================================================
        // prefill_optimized / decode_optimized -- NKV-layout plans, no expansion
        // buffers. See GqaMemory.md Phase 1 and Phase 2.
        // ====================================================================

        void prefill_optimized(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position_offset )
        {
            const int chunk_len = static_cast<int>(q.shape()[ 1 ]);

            if ( position_offset < 0 || position_offset + chunk_len > active_max_seq_len_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaGroupedQueryAttentionOp::prefill_optimized: position_offset {} + chunk_len {} exceeds max_seq_len {}",
                    position_offset, chunk_len, active_max_seq_len_ ) );
            }

            const NativeType* Xq = static_cast<const NativeType*>(q.rawData());
            const NativeType* Xk = static_cast<const NativeType*>(k.rawData());
            const NativeType* Xv = static_cast<const NativeType*>(v.rawData());
            NativeType* Y = static_cast<NativeType*>(output.rawData());
            cudaStream_t stream = context_->getStream();

            const float alpha = 1.0f;
            const float beta = 0.0f;
            const float scale = attention_scale_;   // config-derived: 1/sqrt(HS) (Llama) or explicit (Gemma 1.0)

            // Only the BF16 flash kernels read key bounds. Any other path would attend the chunk causally, which for a
            // prompt with an image is a different model, so it refuses rather than runs.
            const int* key_bounds = context_->getPrefillKeyBounds( position_offset, chunk_len );

            if ( key_bounds != nullptr && ( !std::is_same_v<NativeType, nv_bfloat16> || !use_flash_prefill_ ) )
            {
                throw std::logic_error(
                    "CudaGqaOp: prefill key bounds are read only by the BF16 flash prefill; this op runs FP32 or the "
                    "cuBLASLt pipeline" );
            }

            // Write K/V into the compact [B, NKV, cache_capacity_, HS] cache. The write
            // kernel wraps the row index by cache_capacity_ (the ring); unbounded keeps
            // cache_capacity_ == T_ so the wrap is the identity.
            Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv(
                k_opt_, v_opt_, Xk, Xv, B_, chunk_len, NKV_, HS_, position_offset, nullptr, cache_capacity_, stream );

            // FlashAttention prefill: fused, streaming, causal attention straight off the
            // compact cache -- no Q permute, no preatt/att/v_out materialization, no
            // unpermute. BF16 only; FP32 falls through to the cuBLASLt pipeline below. The
            // bounded ring routes to the kBoundedRing kernel variant (ring row mapping +
            // band-start key loop); the unbounded/global path is unchanged.
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                if ( use_flash_prefill_ )
                {
                    if constexpr ( kBounded )
                    {
                        Detail::cuda_gqa_kernels<NativeType>::flash_prefill_ring(
                            Xq, k_opt_, v_opt_, Y, key_bounds,
                            B_, chunk_len, NH_, NKV_, HS_, cache_capacity_,
                            position_offset, window_, scale, stream );
                    }
                    else
                    {
                        Detail::cuda_gqa_kernels<NativeType>::flash_prefill(
                            Xq, k_opt_, v_opt_, Y, key_bounds,
                            B_, chunk_len, NH_, NKV_, HS_, cache_capacity_,
                            position_offset, window_, scale, stream );
                    }

                    return;
                }
            }

            // A stack whose every layer flashes allocates no score buffers (makeGqaWorkspace).
            if ( preatt_opt_ == nullptr || att_opt_ == nullptr )
            {
                throw std::logic_error(
                    "CudaGroupedQueryAttentionOp::prefill_optimized: the cuBLASLt prefill needs the shared score buffers, "
                    "and this stack was built to prefill through flash on every layer without them" );
            }

            // Permute Q from [B, chunk, NH*HS] into compact [B, NH, chunk, HS] scratch.
            // strideA = chunk*HS between heads -- matches the NKV-layout plan geometry.
            Detail::cuda_gqa_kernels<NativeType>::permute_q_compact(
                q_permute_opt_, Xq, B_, chunk_len, NH_, HS_, stream );

            // Attended length L = causal key count for this chunk. For the unbounded
            // cache this shrinks the QK/AV GEMM N/K extent (and softmax width) from the
            // full allocated context to position_offset + chunk_len, making prefill
            // attention causal-triangular and independent of the allocated context. The
            // bounded ring attends over all cache_capacity_ ring slots (column j is a ring
            // slot, not an absolute position), so it keeps the full-width plans. See
            // GqaAttentionExtent.md.
            const int attended_len = kBounded ? cache_capacity_ : ( position_offset + chunk_len );

            const bool is_full_chunk = ( chunk_len == prefill_chunk_size_ );
            const bool use_full_plan = kBounded && is_full_chunk;
            const auto& qk_plan = use_full_plan
                ? qk_prefill_plan_optimized_
                : getOrBuildPrefillQKPlan_optimized( chunk_len, attended_len );
            const auto& av_plan = use_full_plan
                ? att_value_prefill_plan_optimized_
                : getOrBuildPrefillAVPlan_optimized( chunk_len, attended_len );

            execute_plan<NativeType>(
                cublaslt_handle_, qk_plan,
                &scale, q_permute_opt_, k_opt_, &beta, preatt_opt_,
                nullptr, stream,
                context_->getCublasLtWorkspace(),
                context_->getCublasLtWorkspaceSize() );

            // Prefill softmax over the cache_capacity_ cached columns. For the bounded
            // ring, column j is a ring slot whose absolute position is reconstructed (from
            // end = position_offset + chunk_len - 1) for window+causal masking; the
            // unbounded path keeps column j == absolute position j.
            if constexpr ( kBounded )
            {
                Detail::cuda_gqa_kernels<NativeType>::prefill_softmax_ring(
                    att_opt_, preatt_opt_,
                    B_, NH_, cache_capacity_, chunk_len, position_offset, window_, stream );
            }
            else
            {
                Detail::cuda_gqa_kernels<NativeType>::prefill_softmax(
                    att_opt_, preatt_opt_,
                    B_, NH_, cache_capacity_, attended_len, prefill_chunk_size_, chunk_len, position_offset, window_, stream );
            }

            execute_plan<NativeType>(
                cublaslt_handle_, av_plan,
                &alpha, att_opt_, v_opt_, &beta, v_out_opt_,
                nullptr, stream,
                context_->getCublasLtWorkspace(),
                context_->getCublasLtWorkspaceSize() );

            const int padded_T = is_full_chunk ? prefill_chunk_size_ : chunk_len;

            Detail::cuda_gqa_kernels<NativeType>::prefill_unpermute_output_padded(
                v_out_opt_, Y,
                B_, chunk_len, padded_T, NH_, HS_, stream );
        }

        void decode_optimized(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position )
        {
            const int rows = decodeTokenCount( q, position );

            // The cuBLASLt pipeline's plans, softmax and permutes are built for one query token; refused before the
            // cache is written.
            if ( rows > 1 && !fusedDecodeRuns() )
            {
                throw std::logic_error( std::format(
                    "CudaGqaOp::decode: {} tokens need the fused decode attention, which does not run here "
                    "(FP32, flash decode off, or head size {} with {} query heads per KV head)", rows, HS_, GS_ ) );
            }

            // Every kernel below reads the position from the context, which the network wrote at the start of
            // the step; `position` is only range-checked here (DecodeGraph.md 4.1).
            const int* device_position = context_->getDecodePosition();

            const NativeType* Xq = static_cast<const NativeType*>( q.rawData() );
            const NativeType* Xk = static_cast<const NativeType*>( k.rawData() );
            const NativeType* Xv = static_cast<const NativeType*>( v.rawData() );
            NativeType* Y = static_cast<NativeType*>( output.rawData() );
            cudaStream_t stream = context_->getStream();

            const float alpha = 1.0f;
            const float beta = 0.0f;
            const float scale = attention_scale_;   // config-derived: 1/sqrt(HS) (Llama) or explicit (Gemma 1.0)

            // Write K/V into the compact [B, NKV, cache_capacity_, HS] cache. The write
            // kernel wraps the row index by cache_capacity_; unbounded keeps
            // cache_capacity_ == T_ so the wrap is the identity.
            Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv(
                k_opt_, v_opt_, Xk, Xv, B_, rows, NKV_, HS_, 0, device_position, cache_capacity_, stream );

            // Fused decode attention: one streaming online-softmax kernel over the live
            // band, straight from Xq to Y -- no Q permute, no preatt/att round-trip, no
            // unpermute, and no full-capacity garbage reads. BF16 only; FP32 and
            // unsupported geometries fall through to the cuBLASLt pipeline below. The
            // split-K partial scratch is fetched from the shared context buffer on every
            // call -- it may be reallocated on grow, so the pointer is never cached.
            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                if ( fusedDecodeRuns() )
                {
                    float* split_scratch = static_cast<float*>( context_->getDeviceScratchBuffer(
                        Detail::cuda_gqa_kernels<NativeType>::decode_attention_scratch_bytes( B_, NH_, HS_, rows ) ) );

                    Detail::cuda_gqa_kernels<NativeType>::decode_attention(
                        Xq, k_opt_, v_opt_, Y, split_scratch,
                        B_, NH_, NKV_, HS_, cache_capacity_, device_position, rows, maximumDecodeBand(), window_,
                        scale, stream );

                    return;
                }
            }

            // Permute single Q token from [B, 1, NH*HS] into compact [B, NH, 1, HS] scratch.
            // strideA = 1*HS = HS between heads -- matches the NKV-layout decode plan geometry.
            Detail::cuda_gqa_kernels<NativeType>::permute_q_compact(
                q_permute_opt_, Xq, B_, 1, NH_, HS_, stream );

            execute_plan<NativeType>(
                cublaslt_handle_, qk_decode_plan_optimized_,
                &scale, q_permute_opt_, k_opt_, &beta, preatt_decode_opt_,
                nullptr, stream,
                context_->getCublasLtWorkspace(),
                context_->getCublasLtWorkspaceSize() );

            // Decode softmax over the cache_capacity_ cached columns. For the bounded
            // ring, column j is a ring slot whose absolute position is reconstructed for
            // window masking (slot->abs); the unbounded path keeps column j == absolute
            // position j. Both read exactly cache_capacity_ columns.
            if constexpr ( kBounded )
            {
                Detail::cuda_gqa_kernels<NativeType>::softmax_decode_ring_forward(
                    att_decode_opt_, 1.0f, preatt_decode_opt_,
                    B_, NH_, cache_capacity_, device_position, window_, stream );
            }
            else
            {
                Detail::cuda_gqa_kernels<NativeType>::softmax_decode_forward(
                    att_decode_opt_, 1.0f, preatt_decode_opt_,
                    B_, NH_, cache_capacity_, device_position, window_, stream );
            }

            execute_plan<NativeType>(
                cublaslt_handle_, att_value_decode_plan_optimized_,
                &alpha, att_decode_opt_, v_opt_, &beta, v_out_decode_opt_,
                nullptr, stream,
                context_->getCublasLtWorkspace(),
                context_->getCublasLtWorkspaceSize() );

            Detail::cuda_gqa_kernels<NativeType>::unpermute_output(
                v_out_decode_opt_, Y, B_, 1, NH_, HS_, stream );
        }

        /// Every token's K/V into the cache, then each token over its own selected rows, which name none past it.
        void decodeSelectedRows(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position,
            const int* selected )
        {
            const int rows = decodeTokenCount( q, position );
            const int* device_position = context_->getDecodePosition();

            const NativeType* Xq = static_cast<const NativeType*>( q.rawData() );
            NativeType* Y = static_cast<NativeType*>( output.rawData() );
            const std::ptrdiff_t row_width = static_cast<std::ptrdiff_t>( NH_ ) * HS_;

            writeCacheRows( k, v, rows, 0, device_position );

            for ( int row = 0; row < rows; ++row )
                attendSelectedRows( Xq + row * row_width, Y + row * row_width, selected + static_cast<std::ptrdiff_t>( row ) * selected_keys_ );
        }

        /**
         * One token over the selected rows: copy the rows `selected` names into the compact buffer, and attend that
         * buffer as a cache of selected_keys_ rows whose last valid row the copy wrote on the device. The rows hold no
         * absolute positions any more; RoPE is already in the keys and there is no window to apply.
         */
        void attendSelectedRows( const NativeType* Xq, NativeType* Y, const int* selected )
        {
            cudaStream_t stream = context_->getStream();

            if constexpr ( kFp8Cache )
            {
                // The codes and scales are copied unwidened, so a selected decode reads the values the prefill reads.
                cuda_gqa_gather_selected_kv_fp8(
                    k_selected_opt_, v_selected_opt_, k_selected_scale_opt_, v_selected_scale_opt_, selected_end_opt_,
                    k_opt_, v_opt_, k_scale_opt_, v_scale_opt_, selected,
                    B_, NKV_, HS_, cache_capacity_, selected_keys_, stream );

                Detail::cuda_gqa_kernels<NativeType>::decode_attention_fp8(
                    Xq, k_selected_opt_, v_selected_opt_, k_selected_scale_opt_, v_selected_scale_opt_, Y,
                    fusedDecodeScratch( 1 ),
                    B_, NH_, NKV_, HS_, selected_keys_, selected_end_opt_, 1, selected_keys_, 0,
                    attention_scale_, stream );
            }
            else
            {
                cuda_gqa_gather_selected_kv(
                    k_selected_opt_, v_selected_opt_, selected_end_opt_, k_opt_, v_opt_, selected,
                    B_, NKV_, HS_ * static_cast<int>( sizeof( NativeType ) ), cache_capacity_, selected_keys_, stream );

                if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
                {
                    if ( fusedDecodeRuns() )
                    {
                        Detail::cuda_gqa_kernels<NativeType>::decode_attention(
                            Xq, k_selected_opt_, v_selected_opt_, Y, fusedDecodeScratch( 1 ),
                            B_, NH_, NKV_, HS_, selected_keys_, selected_end_opt_, 1, selected_keys_, 0,
                            attention_scale_, stream );

                        return;
                    }
                }

                const float alpha = 1.0f;
                const float beta = 0.0f;
                const float scale = attention_scale_;

                Detail::cuda_gqa_kernels<NativeType>::permute_q_compact(
                    q_permute_opt_, Xq, B_, 1, NH_, HS_, stream );

                execute_plan<NativeType>(
                    cublaslt_handle_, qk_selected_decode_plan_,
                    &scale, q_permute_opt_, k_selected_opt_, &beta, preatt_decode_opt_,
                    nullptr, stream,
                    context_->getCublasLtWorkspace(),
                    context_->getCublasLtWorkspaceSize() );

                // Zero weight past the selection's end, over rows the copy zero-filled.
                Detail::cuda_gqa_kernels<NativeType>::softmax_decode_forward(
                    att_decode_opt_, 1.0f, preatt_decode_opt_,
                    B_, NH_, selected_keys_, selected_end_opt_, 0, stream );

                execute_plan<NativeType>(
                    cublaslt_handle_, att_value_selected_decode_plan_,
                    &alpha, att_decode_opt_, v_selected_opt_, &beta, v_out_decode_opt_,
                    nullptr, stream,
                    context_->getCublasLtWorkspace(),
                    context_->getCublasLtWorkspaceSize() );

                Detail::cuda_gqa_kernels<NativeType>::unpermute_output(
                    v_out_decode_opt_, Y, B_, 1, NH_, HS_, stream );
            }
        }

        /// The fused decode's split-K partials. Fetched on every call: the shared scratch may be reallocated on grow.
        float* fusedDecodeScratch( int rows )
        {
            return static_cast<float*>( context_->getDeviceScratchBuffer(
                Detail::cuda_gqa_kernels<NativeType>::decode_attention_scratch_bytes( B_, NH_, HS_, rows ) ) );
        }

        /// Writes `rows` tokens' K and V in the cache's own format, from @p device_position where given.
        void writeCacheRows( const ITensor& k, const ITensor& v, int rows, int position, const int* device_position )
        {
            const NativeType* keys = static_cast<const NativeType*>( k.rawData() );
            const NativeType* values = static_cast<const NativeType*>( v.rawData() );
            cudaStream_t stream = context_->getStream();

            if constexpr ( kFp8Cache )
            {
                Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv_fp8(
                    k_opt_, v_opt_, k_scale_opt_, v_scale_opt_, keys, values,
                    B_, rows, NKV_, HS_, position, device_position, cache_capacity_, stream );
            }
            else
            {
                Detail::cuda_gqa_kernels<NativeType>::kvcache_write_kv(
                    k_opt_, v_opt_, keys, values,
                    B_, rows, NKV_, HS_, position, device_position, cache_capacity_, stream );
            }
        }

        /// A chunk past the selection width: write its K/V, then each query over its own selected rows of the cache.
        void prefillSelectedRows(
            const ITensor& q, const ITensor& k, const ITensor& v,
            ITensor& output,
            int position_offset,
            const int* selected )
        {
            const int chunk_len = static_cast<int>( q.shape()[ 1 ] );

            if ( position_offset < 0 || position_offset + chunk_len > active_max_seq_len_ )
            {
                throw std::invalid_argument( std::format(
                    "CudaGqaOp::prefillSelected: position_offset {} + chunk_len {} exceeds max_seq_len {}",
                    position_offset, chunk_len, active_max_seq_len_ ) );
            }

            if ( context_->getPrefillKeyBounds( position_offset, chunk_len ) != nullptr )
            {
                throw std::logic_error(
                    "CudaGqaOp::prefillSelected: a selection is its own key bound, and this prefill carries others" );
            }

            cudaStream_t stream = context_->getStream();

            writeCacheRows( k, v, chunk_len, position_offset, nullptr );

            const NativeType* queries = static_cast<const NativeType*>( q.rawData() );
            NativeType* attended = static_cast<NativeType*>( output.rawData() );

            if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                const std::size_t scratch_bytes = selectedPrefillScratchBytes(
                    B_, chunk_len, NH_, NKV_, HS_, cache_capacity_, selected_keys_ );

                // Fetched on every call: the shared scratch may be reallocated on grow.
                void* scratch = scratch_bytes > 0 ? context_->getDeviceScratchBuffer( scratch_bytes ) : nullptr;

                if constexpr ( kFp8Cache )
                {
                    cuda_gqa_selected_prefill_fp8(
                        queries, k_opt_, v_opt_, k_scale_opt_, v_scale_opt_, attended, selected, scratch,
                        B_, chunk_len, NH_, NKV_, HS_, cache_capacity_, selected_keys_, attention_scale_, stream );
                }
                else
                {
                    cuda_gqa_selected_prefill(
                        queries, k_opt_, v_opt_, attended, selected, scratch,
                        B_, chunk_len, NH_, NKV_, HS_, cache_capacity_, selected_keys_, attention_scale_, stream );
                }
            }
            else
            {
                cuda_gqa_selected_prefill(
                    queries, k_opt_, v_opt_, attended, selected,
                    B_, chunk_len, NH_, NKV_, HS_, cache_capacity_, selected_keys_, attention_scale_, stream );
            }
        }
        // ====================================================================
        // Partial-chunk plan cache helpers (compact NKV layout)
        // ====================================================================

        // Plans vary per (chunk_len, attended_len): full unbounded chunks share chunk_len
        // but differ in attended_len (= position_offset + chunk_len), while the bounded
        // partial final chunk holds attended_len == cache_capacity_ with a per-prefill
        // chunk_len, so both fields are needed to key uniquely. Distinct plans ~= seq/chunk
        // for a full prefill; built once and reused across prefills. See GqaAttentionExtent.md.
        static std::int64_t makePlanKey( int chunk_len, int attended_len ) noexcept
        {
            return ( static_cast<std::int64_t>( chunk_len ) << 32 ) | static_cast<std::uint32_t>( attended_len );
        }

        const Detail::CublasLtMatMulPlan<NativeType>& getOrBuildPrefillQKPlan_optimized( int chunk_len, int attended_len )
        {
            const std::int64_t key = makePlanKey( chunk_len, attended_len );
            auto it = qk_prefill_plan_cache_optimized_.find( key );

            if ( it == qk_prefill_plan_cache_optimized_.end() )
            {
                const cudaDataType_t cuda_dt = getCudaDataType();
                cublasComputeType_t compute_type;
                cudaDataType_t scale_type;
                getComputeTypes( compute_type, scale_type );

                it = qk_prefill_plan_cache_optimized_.emplace(
                    key,
                    Detail::build_qk_prefill_plan_optimized<NativeType>(
                        cublaslt_handle_,
                        B_, NKV_, GS_,
                        chunk_len, cache_capacity_, HS_, attended_len,
                        cuda_dt, compute_type, scale_type ) ).first;
            }

            return it->second;
        }

        const Detail::CublasLtMatMulPlan<NativeType>& getOrBuildPrefillAVPlan_optimized( int chunk_len, int attended_len )
        {
            const std::int64_t key = makePlanKey( chunk_len, attended_len );
            auto it = att_value_prefill_plan_cache_optimized_.find( key );

            if ( it == att_value_prefill_plan_cache_optimized_.end() )
            {
                const cudaDataType_t cuda_dt = getCudaDataType();
                cublasComputeType_t compute_type;
                cudaDataType_t scale_type;
                getComputeTypes( compute_type, scale_type );

                it = att_value_prefill_plan_cache_optimized_.emplace(
                    key,
                    Detail::build_att_value_prefill_plan_optimized<NativeType>(
                        cublaslt_handle_,
                        B_, NKV_, GS_,
                        chunk_len, cache_capacity_, HS_, attended_len,
                        cuda_dt, compute_type, scale_type ) ).first;
            }

            return it->second;
        }

        // ====================================================================
        // Precision helpers -- shared by both paths
        // ====================================================================

        cudaDataType_t getCudaDataType() const
        {
            if constexpr ( std::is_same_v<NativeType, float> )
                return CUDA_R_32F;
            else if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
                return CUDA_R_16BF;
            else if constexpr ( std::is_same_v<NativeType, half> )
                return CUDA_R_16F;
        }

        void getComputeTypes( cublasComputeType_t& compute_type, cudaDataType_t& scale_type ) const
        {
            scale_type = CUDA_R_32F;

            if constexpr ( std::is_same_v<NativeType, half> )
            {
                compute_type = CUBLAS_COMPUTE_32F_FAST_16F;
            }
            else if constexpr ( std::is_same_v<NativeType, nv_bfloat16> )
            {
                compute_type = CUBLAS_COMPUTE_32F_FAST_16BF;
            }
            else
            {
                compute_type = CUBLAS_COMPUTE_32F;
            }
        }
    };

}
