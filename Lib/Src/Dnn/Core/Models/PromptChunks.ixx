/**
 * @file PromptChunks.ixx
 * @brief The chunks a prefill reads a prompt in, for one sequence or several.
 */

export module Dnn.PromptChunks;

import std;
import Dnn.Component;
import Dnn.Tensor;
import Dnn.TensorOps;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief Cuts a prompt [B, T] into chunks [B, count], and takes every sequence's last row from the last one's output.
     *
     * A prompt holds one sequence after another, so the same positions of several sequences lie apart in it, and their last
     * rows apart in a chunk's output. For one sequence both are views and nothing is allocated. For several they are copied,
     * in the context's stream, into buffers allocate() made.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class PromptChunks
    {
    public:
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TPrecision, MR>;
        using TokenIndexType = Tensor<TensorDataType::INT32, MR>;

        /// What allocate() takes on the device, without allocating: nothing for one sequence.
        static std::size_t requiredBytes( dim_t sequences, dim_t chunk, dim_t width, std::size_t granularity )
        {
            if ( sequences == 1 )
                return 0;

            return kBuffers * occupiedDeviceBytes( storageBytes<TensorDataType::INT32>( sequences * chunk ), granularity )
                + occupiedDeviceBytes( storageBytes<TPrecision>( sequences * width ), granularity );
        }

        /**
         * @brief Make the buffers several sequences are copied through; none for one sequence.
         *
         * @param device    The device the network runs on.
         * @param sequences B, the sequences the network is built for.
         * @param chunk     The longest chunk.
         * @param width     The width of a row of a chunk's output.
         * @param name      The network's name, which the buffers' names begin with.
         */
        void allocate( DeviceId device, dim_t sequences, dim_t chunk, dim_t width, const std::string& name )
        {
            for ( Slot& slot : slots_ )
                slot = Slot{};

            last_rows_.reset();

            if ( sequences == 1 )
                return;

            for ( std::size_t i = 0; i < kBuffers; ++i )
                slots_[ i ].buffer = std::make_shared<TokenIndexType>( device, shape_t{ sequences, chunk }, std::format( "{}.tokens_{}", name, i ) );

            last_rows_ = std::make_shared<TensorType>( device, shape_t{ sequences, 1, width }, name + ".last_rows" );
        }

        [[nodiscard]] std::size_t deviceStorageBytes() const
        {
            std::size_t bytes = last_rows_ ? occupiedTensorBytes( *last_rows_ ) : 0;

            for ( const Slot& slot : slots_ )
                bytes += slot.buffer ? occupiedTensorBytes( *slot.buffer ) : 0;

            return bytes;
        }

        /// Start on another prompt: no chunk of the one before is taken for one of this.
        void begin()
        {
            for ( Slot& slot : slots_ )
                slot.first = kNoChunk;
        }

        /**
         * @brief Positions [@p first, @p first + @p count) of every sequence of @p prompt, as [B, count].
         *
         * The chunk taken before stays as it was, so the next one can be asked for while it is in use. A chunk asked for
         * again is not copied again.
         */
        TokenIndexType chunk( const TokenIndexType& prompt, dim_t first, dim_t count, IExecutionContext* context )
        {
            const dim_t sequences = prompt.shape()[ 0 ];
            const dim_t length = prompt.shape()[ 1 ];

            if ( sequences == 1 )
                return prompt.view( shape_t{ 1, count }, first );

            const auto held = std::ranges::find_if( slots_, [&]( const Slot& slot ) { return slot.first == first && slot.count == count; } );
            const bool copied = held != slots_.end();

            latest_ = copied ? static_cast<std::size_t>( held - slots_.begin() ) : ( latest_ + 1 ) % kBuffers;
            Slot& slot = slots_[ latest_ ];

            requireRoom( slot.buffer.get(), sequences * count );
            TokenIndexType tokens = slot.buffer->view( shape_t{ sequences, count } );

            if ( copied )
                return tokens;

            for ( dim_t s = 0; s < sequences; ++s )
            {
                auto row = tokens.view( shape_t{ count }, s * count );
                copy( prompt.view( shape_t{ count }, s * length + first ), row, context );
            }

            slot.first = first;
            slot.count = count;

            return tokens;
        }

        /// Every sequence's last row of a chunk's @p output [B, count, width], as [B, 1, width].
        TensorType lastRows( const TensorType& output, IExecutionContext* context )
        {
            const dim_t sequences = output.shape()[ 0 ];
            const dim_t count = output.shape()[ 1 ];
            const dim_t width = output.shape()[ 2 ];

            if ( sequences == 1 )
                return output.view( shape_t{ 1, 1, width }, ( count - 1 ) * width );

            requireRoom( last_rows_.get(), sequences * width );
            TensorType rows = last_rows_->view( shape_t{ sequences, 1, width } );

            for ( dim_t s = 0; s < sequences; ++s )
            {
                auto row = rows.view( shape_t{ width }, s * width );
                copy( output.view( shape_t{ width }, ( s * count + count - 1 ) * width ), row, context );
            }

            return rows;
        }

    private:
        // The chunk in use and the one after it.
        static constexpr std::size_t kBuffers = 2;
        static constexpr dim_t kNoChunk = -1;

        struct Slot
        {
            std::shared_ptr<TokenIndexType> buffer;
            dim_t first{ kNoChunk };
            dim_t count{ 0 };
        };

        std::array<Slot, kBuffers> slots_;
        std::size_t latest_{ 0 };

        std::shared_ptr<TensorType> last_rows_{ nullptr };

        static void requireRoom( const auto* buffer, dim_t elements )
        {
            if ( !buffer || buffer->size() < elements )
            {
                throw std::invalid_argument( std::format(
                    "PromptChunks: a chunk takes {} elements, and the network was built for {}: it was given more sequences "
                    "than it was built for", elements, buffer ? buffer->size() : dim_t{ 0 } ) );
            }
        }
    };
}
