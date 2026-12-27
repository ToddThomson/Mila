/**
 * @file KvCachePlanes.ixx
 * @brief One tensor of an attention cache described as planes of rows, for copying a saved state out and back in.
 */

module;

export module Compute.KvCachePlanes;

import std;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute
{
    /**
     * @brief One tensor of an attention cache as `planes` planes of `capacity` rows of `row_bytes` each.
     *
     * The layout of every cache Mila keeps: keys and values [B, KV heads, capacity, head size], an FP8 cache's scales
     * [B, KV heads, capacity]. A saved state holds the first rows of every plane, packed plane after plane, tensor
     * after tensor (Apps/Assistant/AssistantMasterSession.md 8.2).
     */
    export struct KvCachePlanes
    {
        void* data{ nullptr };
        std::size_t planes{ 0 };
        std::size_t capacity{ 0 };
        std::size_t row_bytes{ 0 };
    };

    /**
     * @brief The rows of each plane a state of `cached_length` positions holds: a positional cache's first
     * `cached_length`, a ring's every row once it has wrapped.
     *
     * @throws std::invalid_argument For a negative length, or one past `active_length`, the positions the cache was
     *         initialized to hold.
     */
    export std::size_t savedKvCacheRows( dim_t cached_length, dim_t active_length, std::size_t capacity )
    {
        if ( cached_length < 0 || cached_length > active_length )
        {
            throw std::invalid_argument( std::format(
                "KV cache state: {} positions, where the cache holds 0 to {}", cached_length, active_length ) );
        }

        return std::min( static_cast<std::size_t>( cached_length ), capacity );
    }

    /// The bytes a state of `rows` rows of every plane of `tensors` takes.
    export std::size_t kvCacheStateBytes( std::span<const KvCachePlanes> tensors, std::size_t rows ) noexcept
    {
        std::size_t bytes = 0;

        for ( const KvCachePlanes& tensor : tensors )
            bytes += tensor.planes * rows * tensor.row_bytes;

        return bytes;
    }

    /// @throws std::invalid_argument When `given` is not the bytes the state takes.
    export void requireKvCacheStateBytes( std::size_t given, std::size_t expected )
    {
        if ( given != expected )
        {
            throw std::invalid_argument( std::format(
                "KV cache state: {} bytes given, where the state takes {}", given, expected ) );
        }
    }

    /**
     * @brief Copy the first `rows` rows of every plane of `tensors` into `destination`, packed, from memory the host
     * reads directly (the Mac's unified memory). The caller has finished the device's work on the tensors.
     */
    export void copyKvCacheRowsToHost( std::span<const KvCachePlanes> tensors, std::size_t rows, std::span<std::byte> destination )
    {
        requireKvCacheStateBytes( destination.size(), kvCacheStateBytes( tensors, rows ) );

        std::byte* out = destination.data();

        for ( const KvCachePlanes& tensor : tensors )
        {
            const auto* plane = static_cast<const std::byte*>( tensor.data );
            const std::size_t saved_bytes = rows * tensor.row_bytes;

            for ( std::size_t p = 0; p < tensor.planes; ++p )
            {
                std::memcpy( out, plane + p * tensor.capacity * tensor.row_bytes, saved_bytes );
                out += saved_bytes;
            }
        }
    }

    /// Put back what copyKvCacheRowsToHost took, into memory the host writes directly; the device reads nothing of it
    /// until the copy returns.
    export void copyKvCacheRowsFromHost( std::span<const KvCachePlanes> tensors, std::size_t rows, std::span<const std::byte> source )
    {
        requireKvCacheStateBytes( source.size(), kvCacheStateBytes( tensors, rows ) );

        const std::byte* in = source.data();

        for ( const KvCachePlanes& tensor : tensors )
        {
            auto* plane = static_cast<std::byte*>( tensor.data );
            const std::size_t saved_bytes = rows * tensor.row_bytes;

            for ( std::size_t p = 0; p < tensor.planes; ++p )
            {
                std::memcpy( plane + p * tensor.capacity * tensor.row_bytes, in, saved_bytes );
                in += saved_bytes;
            }
        }
    }
}
