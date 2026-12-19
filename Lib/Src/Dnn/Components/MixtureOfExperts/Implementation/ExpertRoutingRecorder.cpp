/**
 * @file ExpertRoutingRecorder.cpp
 * @brief The bodies of ExpertRoutingRecorder's members: the waiting routings and the little-endian records they become.
 */

module Dnn.Components.ExpertRoutingRecorder;

import std;
import Compute.Observation;

namespace Mila::Dnn
{
    namespace
    {
        // Large enough that a decode step's thirty layers cost one write in many; small enough to lose little on a crash.
        constexpr std::size_t kFlushBytes = 256 * 1024;

        constexpr std::array<char, 8> kMagic{ 'M', 'I', 'L', 'A', 'X', 'R', 'T', '\0' };
    }

    ExpertRoutingRecorder::ExpertRoutingRecorder( std::filesystem::path file, std::string session, std::string role )
        : file_( std::move( file ) ), session_( std::move( session ) ), role_( std::move( role ) )
    {
    }

    ExpertRoutingRecorder::~ExpertRoutingRecorder()
    {
        try
        {
            std::scoped_lock lock( mutex_ );

            for ( std::size_t layer = 0; layer < layers_.size(); ++layer )
            {
                writeWaiting( layer, RecordedPass::Unlabelled );
            }

            flushLocked();
        }
        catch ( ... )
        {
            // A destructor cannot report; the trace loses what was buffered.
        }
    }

    void ExpertRoutingRecorder::setTag( std::string session, std::string role )
    {
        std::scoped_lock lock( mutex_ );

        if ( session == session_ && role == role_ )
        {
            return;
        }

        for ( std::size_t layer = 0; layer < layers_.size(); ++layer )
        {
            writeWaiting( layer, RecordedPass::Unlabelled );
        }

        session_ = std::move( session );
        role_ = std::move( role );

        // Before the first record the header writes the tag; a tag record now would repeat it.
        if ( header_written_ )
        {
            writeTag();
        }
    }

    void ExpertRoutingRecorder::expertCount( std::string_view router_path, std::uint32_t count )
    {
        std::scoped_lock lock( mutex_ );

        const std::size_t layer = layerIndex( router_path );

        layers_[ layer ].expert_count = count;
    }

    void ExpertRoutingRecorder::routed( std::string_view router_path, std::uint32_t rows, std::uint32_t top_k,
        std::span<const std::int32_t> experts, std::span<const float> weights )
    {
        const std::size_t count = static_cast<std::size_t>( rows ) * top_k;

        if ( experts.size() != count )
        {
            const std::string message = std::format( "ExpertRoutingRecorder::routed: {} expert ids for {} rows of top {}",
                experts.size(), rows, top_k );

            throw std::invalid_argument( message );
        }

        if ( !weights.empty() && weights.size() != count )
        {
            const std::string message = std::format( "ExpertRoutingRecorder::routed: {} weights for {} rows of top {}",
                weights.size(), rows, top_k );

            throw std::invalid_argument( message );
        }

        if ( top_k > std::numeric_limits<std::uint8_t>::max() )
        {
            const std::string message = std::format( "ExpertRoutingRecorder::routed: top {} does not fit a byte", top_k );

            throw std::invalid_argument( message );
        }

        WaitingRouting routing;
        routing.rows = rows;
        routing.top_k = top_k;
        routing.experts.reserve( count );

        for ( const std::int32_t expert : experts )
        {
            if ( expert < 0 || expert > std::numeric_limits<std::uint16_t>::max() )
            {
                const std::string message = std::format( "ExpertRoutingRecorder::routed: expert id {} does not fit 16 bits",
                    expert );

                throw std::invalid_argument( message );
            }

            routing.experts.push_back( static_cast<std::uint16_t>( expert ) );
        }

        routing.weights.reserve( weights.size() );

        for ( const float weight : weights )
        {
            routing.weights.push_back( toBfloat16( weight ) );
        }

        std::scoped_lock lock( mutex_ );

        const std::size_t layer = layerIndex( router_path );

        // A second call before the first was labelled: the block published nothing between them.
        writeWaiting( layer, RecordedPass::Unlabelled );

        layers_[ layer ].waiting = std::move( routing );
        ++routing_count_;
    }

    void ExpertRoutingRecorder::finished( std::string_view path, ComputePass pass )
    {
        RecordedPass recorded = RecordedPass::Unlabelled;

        if ( pass == ComputePass::Prefill )
        {
            recorded = RecordedPass::Prefill;
        }
        else if ( pass == ComputePass::Decode )
        {
            recorded = RecordedPass::Decode;
        }
        else
        {
            return;
        }

        std::scoped_lock lock( mutex_ );

        for ( std::size_t layer = 0; layer < layers_.size(); ++layer )
        {
            if ( !layers_[ layer ].waiting )
            {
                continue;
            }

            const std::string& router_path = layers_[ layer ].router_path;

            // The publisher is the router's own block or one of its ancestors: its path and a dot begin the router's.
            const bool below = router_path.size() > path.size()
                && router_path.starts_with( path )
                && router_path[ path.size() ] == '.';

            if ( below )
            {
                writeWaiting( layer, recorded );
            }
        }
    }

    void ExpertRoutingRecorder::flush()
    {
        std::scoped_lock lock( mutex_ );

        flushLocked();
    }

    const std::filesystem::path& ExpertRoutingRecorder::file() const noexcept
    {
        return file_;
    }

    std::uint64_t ExpertRoutingRecorder::routingCount() const
    {
        std::scoped_lock lock( mutex_ );

        return routing_count_;
    }

    std::size_t ExpertRoutingRecorder::layerIndex( std::string_view router_path )
    {
        const std::string key( router_path );
        const auto found = layer_by_router_.find( key );

        if ( found != layer_by_router_.end() )
        {
            return found->second;
        }

        if ( layers_.size() > std::numeric_limits<std::uint16_t>::max() )
        {
            throw std::runtime_error( "ExpertRoutingRecorder: more routers than a layer id holds" );
        }

        const std::size_t layer = layers_.size();

        Layer added;
        added.router_path = key;
        layers_.push_back( std::move( added ) );
        layer_by_router_.emplace( key, layer );

        if ( !header_written_ )
        {
            writeTag();
        }

        appendByte( static_cast<std::uint8_t>( RecordKind::Layer ) );
        appendUnsigned16( static_cast<std::uint16_t>( layer ) );
        appendText( key );

        return layer;
    }

    void ExpertRoutingRecorder::writeWaiting( std::size_t layer, RecordedPass pass )
    {
        Layer& entry = layers_[ layer ];

        if ( !entry.waiting )
        {
            return;
        }

        const WaitingRouting& routing = *entry.waiting;
        const bool has_weights = !routing.weights.empty();
        const std::uint32_t expert_count = std::min<std::uint32_t>( entry.expert_count, std::numeric_limits<std::uint16_t>::max() );

        appendByte( static_cast<std::uint8_t>( RecordKind::Routing ) );
        appendByte( static_cast<std::uint8_t>( pass ) );
        appendUnsigned16( static_cast<std::uint16_t>( layer ) );
        appendUnsigned16( static_cast<std::uint16_t>( expert_count ) );
        appendByte( static_cast<std::uint8_t>( routing.top_k ) );
        appendUnsigned32( routing.rows );
        appendByte( has_weights ? 1 : 0 );

        for ( const std::uint16_t expert : routing.experts )
        {
            appendUnsigned16( expert );
        }

        for ( const std::uint16_t weight : routing.weights )
        {
            appendUnsigned16( weight );
        }

        entry.waiting.reset();

        if ( buffer_.size() >= kFlushBytes )
        {
            flushLocked();
        }
    }

    void ExpertRoutingRecorder::writeTag()
    {
        if ( !header_written_ )
        {
            for ( const char letter : kMagic )
            {
                appendByte( static_cast<std::uint8_t>( letter ) );
            }

            appendUnsigned16( kFormatVersion );
            appendUnsigned16( 0 );
            header_written_ = true;
        }

        appendByte( static_cast<std::uint8_t>( RecordKind::Tag ) );
        appendText( session_ );
        appendText( role_ );
    }

    void ExpertRoutingRecorder::appendByte( std::uint8_t value )
    {
        buffer_.push_back( static_cast<std::byte>( value ) );
    }

    void ExpertRoutingRecorder::appendUnsigned16( std::uint16_t value )
    {
        const auto low = static_cast<std::uint8_t>( value & 0xFFu );
        const auto high = static_cast<std::uint8_t>( value >> 8 );

        appendByte( low );
        appendByte( high );
    }

    void ExpertRoutingRecorder::appendUnsigned32( std::uint32_t value )
    {
        const auto low = static_cast<std::uint16_t>( value & 0xFFFFu );
        const auto high = static_cast<std::uint16_t>( value >> 16 );

        appendUnsigned16( low );
        appendUnsigned16( high );
    }

    void ExpertRoutingRecorder::appendText( std::string_view text )
    {
        const std::size_t length = std::min<std::size_t>( text.size(), std::numeric_limits<std::uint16_t>::max() );

        appendUnsigned16( static_cast<std::uint16_t>( length ) );

        for ( std::size_t i = 0; i < length; ++i )
        {
            appendByte( static_cast<std::uint8_t>( text[ i ] ) );
        }
    }

    void ExpertRoutingRecorder::flushLocked()
    {
        // Layer records alone wait for a routing: a model opened and never run leaves no file.
        if ( buffer_.empty() || routing_count_ == 0 )
        {
            return;
        }

        if ( !stream_.is_open() )
        {
            stream_.open( file_, std::ios::binary | std::ios::trunc );

            if ( !stream_ )
            {
                const std::string message = std::format( "ExpertRoutingRecorder: cannot open '{}' to write", file_.string() );

                throw std::runtime_error( message );
            }
        }

        const auto size = static_cast<std::streamsize>( buffer_.size() );

        const char* bytes = reinterpret_cast<const char*>( buffer_.data() );

        stream_.write( bytes, size );
        stream_.flush();

        if ( !stream_ )
        {
            const std::string message = std::format( "ExpertRoutingRecorder: writing '{}' failed", file_.string() );

            throw std::runtime_error( message );
        }

        buffer_.clear();
    }

    std::uint16_t ExpertRoutingRecorder::toBfloat16( float value ) noexcept
    {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>( value );

        if ( std::isnan( value ) )
        {
            return static_cast<std::uint16_t>( ( bits >> 16 ) | 0x0040u );
        }

        // Round to nearest, ties to even: add half an ulp of the kept bits plus the lowest kept bit.
        const std::uint32_t lowest_kept = ( bits >> 16 ) & 1u;
        const std::uint32_t rounded = bits + 0x7FFFu + lowest_kept;

        return static_cast<std::uint16_t>( rounded >> 16 );
    }
}
