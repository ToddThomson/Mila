/**
 * @file ExpertRoutingTrace.h
 * @brief A reader for the expert routing trace ExpertRoutingRecorder writes, for the tests that check its records.
 *
 * Included after the standard headers and `import Mila;`, so it includes nothing. The format is
 * Specifications/MixtureOfExperts.md 8.1; Lib/Tools/ExpertRouting/expert_cache_report.py reads the same records.
 */

#pragma once

namespace Mila::Tests::Dnn::ExpertRoutingTrace
{
    /// One routing record: pass 0 unlabelled, 1 prefill, 2 decode.
    struct Routing
    {
        std::uint8_t pass{ 0 };
        std::uint16_t layer{ 0 };
        std::uint16_t expert_count{ 0 };
        std::uint8_t top_k{ 0 };
        std::uint32_t rows{ 0 };
        std::vector<std::uint16_t> experts;
        std::vector<float> weights;
        std::string session;
        std::string role;
    };

    struct Trace
    {
        std::uint16_t version{ 0 };
        std::vector<std::string> layer_paths;
        std::vector<Routing> routings;
        std::size_t tags{ 0 };
    };

    /// Reads a trace's bytes in order; every read past the end throws.
    class Cursor
    {
    public:

        explicit Cursor( std::vector<unsigned char> bytes )
            : bytes_( std::move( bytes ) )
        {
        }

        bool atEnd() const noexcept
        {
            return position_ >= bytes_.size();
        }

        std::uint8_t byte()
        {
            if ( position_ >= bytes_.size() )
            {
                throw std::runtime_error( "expert routing trace ends inside a record" );
            }

            const std::uint8_t value = bytes_[ position_ ];
            ++position_;

            return value;
        }

        std::uint16_t unsigned16()
        {
            const std::uint16_t low = byte();
            const std::uint16_t high = byte();

            return static_cast<std::uint16_t>( low | ( high << 8 ) );
        }

        std::uint32_t unsigned32()
        {
            const std::uint32_t low = unsigned16();
            const std::uint32_t high = unsigned16();

            return low | ( high << 16 );
        }

        std::string text()
        {
            const std::uint16_t length = unsigned16();
            std::string value;

            for ( std::uint16_t i = 0; i < length; ++i )
            {
                value.push_back( static_cast<char>( byte() ) );
            }

            return value;
        }

    private:

        std::vector<unsigned char> bytes_;
        std::size_t position_{ 0 };
    };

    inline Trace read( const std::filesystem::path& file )
    {
        std::ifstream stream( file, std::ios::binary );

        if ( !stream )
        {
            throw std::runtime_error( "cannot open the expert routing trace" );
        }

        const std::istreambuf_iterator<char> first( stream );
        const std::istreambuf_iterator<char> last;
        const std::vector<char> raw( first, last );
        std::vector<unsigned char> bytes( raw.begin(), raw.end() );

        Cursor cursor( std::move( bytes ) );
        Trace trace;

        const std::string magic = "MILAXRT";

        for ( const char letter : magic )
        {
            if ( cursor.byte() != static_cast<std::uint8_t>( letter ) )
            {
                throw std::runtime_error( "not an expert routing trace" );
            }
        }

        if ( cursor.byte() != 0 )
        {
            throw std::runtime_error( "not an expert routing trace" );
        }

        trace.version = cursor.unsigned16();
        ( void )cursor.unsigned16();

        std::string session;
        std::string role;

        while ( !cursor.atEnd() )
        {
            const std::uint8_t kind = cursor.byte();

            if ( kind == 1 )
            {
                session = cursor.text();
                role = cursor.text();
                ++trace.tags;
            }
            else if ( kind == 3 )
            {
                const std::uint16_t layer = cursor.unsigned16();
                const std::string path = cursor.text();

                if ( layer != trace.layer_paths.size() )
                {
                    throw std::runtime_error( "layer records out of order" );
                }

                trace.layer_paths.push_back( path );
            }
            else if ( kind == 2 )
            {
                Routing routing;
                routing.pass = cursor.byte();
                routing.layer = cursor.unsigned16();
                routing.expert_count = cursor.unsigned16();
                routing.top_k = cursor.byte();
                routing.rows = cursor.unsigned32();

                const std::uint8_t flags = cursor.byte();
                const std::size_t count = static_cast<std::size_t>( routing.rows ) * routing.top_k;

                for ( std::size_t i = 0; i < count; ++i )
                {
                    routing.experts.push_back( cursor.unsigned16() );
                }

                if ( ( flags & 1u ) != 0 )
                {
                    for ( std::size_t i = 0; i < count; ++i )
                    {
                        const std::uint32_t bits = static_cast<std::uint32_t>( cursor.unsigned16() ) << 16;

                        routing.weights.push_back( std::bit_cast<float>( bits ) );
                    }
                }

                routing.session = session;
                routing.role = role;
                trace.routings.push_back( std::move( routing ) );
            }
            else
            {
                throw std::runtime_error( "unknown expert routing record kind" );
            }
        }

        return trace;
    }
}
