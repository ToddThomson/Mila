/**
 * @file IKvCacheLifecycle.ixx
 * @brief Interface for operations that own and manage a KV cache.
 */

module;

export module Compute.IKvCacheLifecycle;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief Capability interface for KV-cache state management.
     *
     * Implemented by attention operations (GQA, MHA) that allocate and
     * maintain key/value caches across autoregressive decode steps.
     * This concern is orthogonal to positional dispatch -- an operation
     * may implement both IPositionalUnaryOp and IKvCacheLifecycle.
     */
    export struct IKvCacheLifecycle
    {
        /**
         * @brief Allocate the KV cache for a given batch size and maximum sequence length.
         *
         * @param batch_size          Number of sequences in the batch.
         * @param max_sequence_length Maximum number of tokens the cache must hold.
         */
        virtual void initializeKvCache( dim_t batch_size, dim_t max_sequence_length ) = 0;

        /**
         * @brief Reset the KV cache to an empty state, preserving the allocation.
         */
        virtual void resetKvCache() = 0;

        /**
         * @brief Whether positions [0, position) of this cache can be reused by a
         * subsequent partial prefill (PromptCaching.md), device K/V contents untouched.
         *
         * The number of positions the cache holds is the network's, passed as
         * `cached_length`: the op keeps no fill count of its own, so a decode step
         * leaves no host state behind (DecodeGraph.md section 4.3). The network
         * applies an accepted rewind by setting its cached length to `position`.
         *
         * @return false when reuse would be incorrect -- e.g. position exceeds
         * cached_length, or a bounded sliding-window ring has already overwritten
         * the window a continuation from `position` would attend to. On false the
         * caller falls back to a full prefill, which positionally overwrites
         * regardless of cache state.
         */
        virtual bool rewindKvCache( dim_t position, dim_t cached_length ) = 0;

        /**
         * @brief The bytes copyKvCacheOut writes for a cache holding `cached_length` positions.
         *
         * A positional cache's rows [0, cached_length) of every head; a ring's rows up to its capacity, whole once it
         * has wrapped; and a cache's scales with them (Apps/Assistant/AssistantMasterSession.md 8.2).
         *
         * Throws before the cache is initialized, as prefill and decode do.
         *
         * @throws std::invalid_argument For a negative length, or one past the cache's.
         */
        [[nodiscard]] virtual std::size_t kvCacheStateBytes( dim_t cached_length ) const = 0;

        /**
         * @brief Copy the cache's state for `cached_length` positions into host memory, after the work already
         * ordered on the operation's execution context.
         *
         * The copy is complete once the context synchronizes; until then `destination` must stay alive. On CUDA it is
         * asynchronous only into pinned memory.
         *
         * @param cached_length The positions the network's caches hold.
         * @param destination   Exactly kvCacheStateBytes( cached_length ) bytes.
         * @throws std::invalid_argument For a destination of another size, or a length past the cache's.
         */
        virtual void copyKvCacheOut( dim_t cached_length, std::span<std::byte> destination ) = 0;

        /**
         * @brief Put back a state copyKvCacheOut took at `cached_length`, into the same allocation, so recorded decode
         * passes stay valid (DecodeGraph.md), ordered before the work that follows on the operation's context.
         *
         * Rows past the state are left as they are; the network sets its cached length to `cached_length`. Until the
         * context synchronizes, `source` must stay alive and unchanged.
         *
         * @param cached_length The positions the state was saved at.
         * @param source        Exactly kvCacheStateBytes( cached_length ) bytes, from this operation or one built alike.
         * @throws std::invalid_argument For a source of another size, or a length past the cache's.
         */
        virtual void copyKvCacheIn( dim_t cached_length, std::span<const std::byte> source ) = 0;

        virtual ~IKvCacheLifecycle() = default;
    };
}
