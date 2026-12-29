/**
 * @file ImageDetails.cpp
 * @brief The four formats' own structure, read far enough to find what is not the picture. The interface is ImageDetails.ixx.
 *
 * The files were made by somebody else, so every length is checked against the bytes there are before it is used.
 */

module Agents.ImageDetails;

import std;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;
    namespace
    {
        using Bytes = std::span<const std::uint8_t>;
        using Format = ImageContent::Format;

        constexpr std::string_view kExifPrefix{ "Exif\0\0", 6 };

        [[noreturn]] void malformed()
        {
            throw std::runtime_error( "the file is not laid out as its format says" );
        }

        Bytes part( Bytes bytes, std::size_t from, std::size_t length )
        {
            if ( from > bytes.size() || length > bytes.size() - from )
                malformed();

            return bytes.subspan( from, length );
        }

        std::uint64_t bigEndian( Bytes bytes, std::size_t from, std::size_t length )
        {
            std::uint64_t value = 0;

            for ( const std::uint8_t byte : part( bytes, from, length ) )
                value = ( value << 8 ) | byte;

            return value;
        }

        std::uint64_t littleEndian( Bytes bytes, std::size_t from, std::size_t length )
        {
            std::uint64_t value = 0;

            for ( const std::uint8_t byte : std::views::reverse( part( bytes, from, length ) ) )
                value = ( value << 8 ) | byte;

            return value;
        }

        std::string_view text( Bytes bytes ) noexcept
        {
            return { reinterpret_cast<const char*>( bytes.data() ), bytes.size() };
        }

        void append( std::vector<std::uint8_t>& out, Bytes bytes )
        {
            out.insert( out.end(), bytes.begin(), bytes.end() );
        }

        void append( std::vector<std::uint8_t>& out, std::string_view words )
        {
            out.insert( out.end(), words.begin(), words.end() );
        }

        /// The orientation tag of an Exif block's first directory, or 1.
        int orientationInTiff( Bytes tiff )
        {
            const std::string_view order = text( part( tiff, 0, 2 ) );
            const bool little = order == "II";

            if ( !little && order != "MM" )
                return 1;

            const auto read = [&]( std::size_t from, std::size_t length )
                {
                    return static_cast<std::size_t>( little ? littleEndian( tiff, from, length ) : bigEndian( tiff, from, length ) );
                };

            const std::size_t directory = read( 4, 4 );
            const std::size_t entries = read( directory, 2 );

            for ( std::size_t entry = 0; entry < entries; ++entry )
            {
                const std::size_t at = directory + 2 + entry * 12;

                if ( read( at, 2 ) == 0x0112 )
                {
                    const std::size_t value = read( at + 8, 2 );

                    return value >= 1 && value <= 8 ? static_cast<int>( value ) : 1;
                }
            }

            return 1;
        }

        int orientationInExif( Bytes exif )
        {
            return orientationInTiff( text( exif ).starts_with( kExifPrefix ) ? exif.subspan( kExifPrefix.size() ) : exif );
        }

        /// An Exif block that holds the orientation and nothing else.
        std::vector<std::uint8_t> exifOf( int orientation )
        {
            return { 'M', 'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0,
                static_cast<std::uint8_t>( orientation ), 0, 0, 0, 0, 0, 0 };
        }

        // ---- JPEG: segments, each a marker and a length, with the picture's own data after a scan's --------------------

        struct Segment
        {
            std::uint8_t marker;
            Bytes whole;
            Bytes content;

            /// The file ended before its end marker, so what stands at its end cannot be told from the picture.
            bool cut_short{ false };
        };

        /// Hand each segment to `take` in order, a scan's data with its own. Ends at the marker that ends the picture.
        template<typename TTake>
        void forEachSegment( Bytes file, TTake&& take )
        {
            std::size_t at = 2;

            while ( true )
            {
                const std::size_t start = at;

                if ( part( file, at, 1 )[ 0 ] != 0xFF )
                    malformed();

                while ( part( file, at, 1 )[ 0 ] == 0xFF )
                    ++at;

                const std::uint8_t marker = file[ at++ ];

                if ( marker == 0xD9 )
                    return;

                if ( marker == 0x01 || ( marker >= 0xD0 && marker <= 0xD7 ) )
                    continue;

                const std::size_t length = static_cast<std::size_t>( bigEndian( file, at, 2 ) );

                if ( length < 2 )
                    malformed();

                const Bytes content = part( file, at + 2, length - 2 );
                at += length;

                if ( marker == 0xDA )
                {
                    // The coded data runs to the next marker that is neither a stuffed 0xFF nor a restart.
                    while ( at + 1 < file.size() && !( file[ at ] == 0xFF && file[ at + 1 ] != 0x00 && file[ at + 1 ] != 0xFF
                        && !( file[ at + 1 ] >= 0xD0 && file[ at + 1 ] <= 0xD7 ) ) )
                    {
                        ++at;
                    }

                    if ( at + 1 >= file.size() )
                    {
                        // Cut short: a decoder shows what there is, and nothing follows it.
                        take( Segment{ marker, file.subspan( start ), content, true } );

                        return;
                    }
                }

                take( Segment{ marker, file.subspan( start, at - start ), content } );
            }
        }

        std::vector<std::uint8_t> cleanJpeg( Bytes file, int orientation )
        {
            std::vector<std::uint8_t> clean{ 0xFF, 0xD8 };

            forEachSegment( file, [&]( const Segment& segment )
                {
                    const std::string_view content = text( segment.content );

                    if ( segment.cut_short )
                        malformed();

                    if ( segment.marker == 0xE0 && content.starts_with( std::string_view( "JFIF\0", 5 ) ) )
                    {
                        // Its header without the small preview it may hold.
                        append( clean, std::string_view( "\xFF\xE0\x00\x10", 4 ) );
                        append( clean, part( segment.content, 0, 12 ) );
                        append( clean, std::string_view( "\0\0", 2 ) );

                        return;
                    }

                    const bool profile = segment.marker == 0xE2 && content.starts_with( std::string_view( "ICC_PROFILE\0", 12 ) );
                    const bool colors = segment.marker == 0xEE && content.starts_with( "Adobe" );

                    // What the picture is decoded from: frames, tables, scans and restarts. Any other segment is left out.
                    const bool picture = segment.marker >= 0xC0 && segment.marker <= 0xDF;

                    if ( picture || profile || colors )
                        append( clean, segment.whole );
                } );

            append( clean, std::string_view( "\xFF\xD9", 2 ) );

            if ( orientation != 1 )
            {
                const std::vector<std::uint8_t> tiff = exifOf( orientation );
                std::vector<std::uint8_t> exif;
                append( exif, std::string_view( "\xFF\xE1\x00", 3 ) );
                exif.push_back( static_cast<std::uint8_t>( 2 + kExifPrefix.size() + tiff.size() ) );
                append( exif, kExifPrefix );
                append( exif, Bytes( tiff ) );
                clean.insert( clean.begin() + 2, exif.begin(), exif.end() );
            }

            return clean;
        }

        // ---- PNG: chunks, each a length, a name, its content and a checksum --------------------------------------------

        template<typename TTake>
        void forEachPngChunk( Bytes file, TTake&& take )
        {
            for ( std::size_t at = 8; ; )
            {
                const std::size_t length = static_cast<std::size_t>( bigEndian( file, at, 4 ) );
                const Bytes whole = part( file, at, length + 12 );
                const std::string_view name = text( whole.subspan( 4, 4 ) );
                take( name, whole, whole.subspan( 8, length ) );

                if ( name == "IEND" )
                    return;

                at += whole.size();
            }
        }

        std::uint32_t pngChecksum( Bytes bytes )
        {
            std::uint32_t sum = 0xFFFFFFFF;

            for ( const std::uint8_t byte : bytes )
            {
                sum ^= byte;

                for ( int bit = 0; bit < 8; ++bit )
                    sum = ( sum >> 1 ) ^ ( ( sum & 1 ) != 0 ? 0xEDB88320u : 0u );
            }

            return ~sum;
        }

        std::vector<std::uint8_t> cleanPng( Bytes file, int orientation )
        {
            // The picture's own, and what says how its colors are meant.
            // Asked with contains: in a lambda, MSVC 19.52 compares find's result with another copy's end, so all are found.
            constexpr std::array<std::string_view, 12> kept{ "IHDR", "PLTE", "tRNS", "IDAT", "IEND", "gAMA", "cHRM", "sRGB", "iCCP",
                "cICP", "sBIT", "bKGD" };

            std::vector<std::uint8_t> clean;
            append( clean, part( file, 0, 8 ) );

            forEachPngChunk( file, [&]( std::string_view name, Bytes whole, Bytes )
                {
                    if ( !std::ranges::contains( kept, name ) )
                        return;

                    append( clean, whole );

                    if ( name == "IHDR" && orientation != 1 )
                    {
                        const std::vector<std::uint8_t> tiff = exifOf( orientation );
                        std::vector<std::uint8_t> named;
                        append( named, std::string_view( "eXIf" ) );
                        append( named, Bytes( tiff ) );
                        const std::uint32_t sum = pngChecksum( named );

                        append( clean, std::string_view( "\0\0\0", 3 ) );
                        clean.push_back( static_cast<std::uint8_t>( tiff.size() ) );
                        append( clean, Bytes( named ) );

                        for ( int shift = 24; shift >= 0; shift -= 8 )
                            clean.push_back( static_cast<std::uint8_t>( sum >> shift ) );
                    }
                } );

            return clean;
        }

        // ---- WebP: a RIFF file, whose chunks are each a name, a length and content padded to an even one ---------------

        template<typename TTake>
        void forEachWebPChunk( Bytes file, TTake&& take )
        {
            const std::size_t end = std::min( file.size(), static_cast<std::size_t>( littleEndian( file, 4, 4 ) ) + 8 );

            for ( std::size_t at = 12; at + 8 <= end; )
            {
                const std::size_t length = static_cast<std::size_t>( littleEndian( file, at + 4, 4 ) );
                const Bytes content = part( file, at + 8, length );
                take( text( file.subspan( at, 4 ) ), content );
                at += 8 + length + length % 2;
            }
        }

        void appendWebPChunk( std::vector<std::uint8_t>& out, std::string_view name, Bytes content )
        {
            append( out, name );

            for ( int shift = 0; shift < 32; shift += 8 )
                out.push_back( static_cast<std::uint8_t>( content.size() >> shift ) );

            append( out, content );

            if ( content.size() % 2 != 0 )
                out.push_back( 0 );
        }

        std::vector<std::uint8_t> cleanWebP( Bytes file, int orientation )
        {
            constexpr std::array<std::string_view, 7> kept{ "VP8 ", "VP8L", "VP8X", "ALPH", "ICCP", "ANIM", "ANMF" };
            constexpr std::uint8_t kSaysXmp = 0x04;
            constexpr std::uint8_t kSaysExif = 0x08;

            std::vector<std::uint8_t> clean;
            append( clean, std::string_view( "RIFF\0\0\0\0WEBP", 12 ) );

            forEachWebPChunk( file, [&]( std::string_view name, Bytes content )
                {
                    if ( !std::ranges::contains( kept, name ) )
                        return;

                    std::vector<std::uint8_t> held( content.begin(), content.end() );

                    if ( name == "VP8X" && !held.empty() )
                    {
                        held[ 0 ] = static_cast<std::uint8_t>( held[ 0 ] & ~( kSaysXmp | kSaysExif ) );

                        if ( orientation != 1 )
                            held[ 0 ] = static_cast<std::uint8_t>( held[ 0 ] | kSaysExif );
                    }

                    appendWebPChunk( clean, name, held );
                } );

            if ( orientation != 1 )
                appendWebPChunk( clean, "EXIF", exifOf( orientation ) );

            const std::size_t length = clean.size() - 8;

            for ( std::size_t byte = 0; byte < 4; ++byte )
                clean[ 4 + byte ] = static_cast<std::uint8_t>( length >> ( 8 * byte ) );

            return clean;
        }

        // ---- HEIC: boxes, with a table of items that says where each lies ----------------------------------------------

        struct Box
        {
            std::string_view name;
            std::size_t from;
            std::size_t end;
        };

        std::vector<Box> boxesIn( Bytes file, std::size_t from, std::size_t end )
        {
            std::vector<Box> boxes;

            while ( from < end )
            {
                std::size_t header = 8;
                std::uint64_t length = bigEndian( file, from, 4 );
                const std::string_view name = text( part( file, from + 4, 4 ) );

                if ( length == 1 )
                {
                    length = bigEndian( file, from + 8, 8 );
                    header = 16;
                } else if ( length == 0 ) {
                    length = end - from;
                }

                if ( length < header || length > end - from )
                    malformed();

                boxes.push_back( { name, from + header, from + static_cast<std::size_t>( length ) } );
                from += static_cast<std::size_t>( length );
            }

            return boxes;
        }

        const Box* boxNamed( const std::vector<Box>& boxes, std::string_view name )
        {
            const auto box = std::ranges::find( boxes, name, &Box::name );

            return box == boxes.end() ? nullptr : &*box;
        }

        /// The items that are no picture, such as the Exif block and descriptions written as XML; true for the Exif block.
        std::map<std::uint64_t, bool> detailItems( Bytes file, const Box& table )
        {
            // Coded pictures, and what puts them together.
            static constexpr std::array<std::string_view, 11> kPictures{ "hvc1", "hev1", "lhv1", "av01", "avc1", "j2k1", "jpeg", "grid",
                "iden", "iovl", "tmap" };

            std::map<std::uint64_t, bool> items;
            const std::size_t counted = file[ table.from ] == 0 ? 2 : 4;

            for ( const Box& entry : boxesIn( file, table.from + 4 + counted, table.end ) )
            {
                const std::uint64_t version = bigEndian( file, entry.from, 1 );

                if ( entry.name != "infe" || version < 2 )
                    malformed();

                const std::size_t width = version == 2 ? 2 : 4;
                const std::uint64_t item = bigEndian( file, entry.from + 4, width );
                const std::string_view kind = text( part( file, entry.from + 4 + width + 2, 4 ) );

                if ( !std::ranges::contains( kPictures, kind ) )
                    items[ item ] = kind == "Exif";
            }

            return items;
        }

        std::vector<std::uint8_t> cleanHeic( Bytes file )
        {
            // An Exif block with no entries, so a reader finds one it can read.
            constexpr std::string_view kEmptyExif{ "\0\0\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0", 18 };

            std::vector<std::uint8_t> clean( file.begin(), file.end() );
            const std::vector<Box> top = boxesIn( file, 0, file.size() );

            for ( const Box& box : top )
            {
                if ( box.name == "free" || box.name == "skip" || box.name == "uuid" )
                    std::fill( clean.begin() + static_cast<std::ptrdiff_t>( box.from ), clean.begin() + static_cast<std::ptrdiff_t>( box.end ), std::uint8_t{ 0 } );
            }

            const Box* meta = boxNamed( top, "meta" );

            // A sequence keeps its details in boxes this does not read.
            if ( meta == nullptr || boxNamed( top, "moov" ) != nullptr )
                malformed();

            const std::vector<Box> inside = boxesIn( file, meta->from + 4, meta->end );
            const Box* names = boxNamed( inside, "iinf" );
            const Box* places = boxNamed( inside, "iloc" );
            const Box* data = boxNamed( inside, "idat" );

            if ( names == nullptr || places == nullptr )
                malformed();

            std::map<std::uint64_t, bool> wanted = detailItems( file, *names );

            std::size_t at = places->from;
            const auto read = [&]( std::size_t length )
                {
                    const std::uint64_t value = bigEndian( file, at, length );
                    at += length;

                    return value;
                };

            const std::uint64_t version = read( 1 );
            read( 3 );
            const std::uint64_t sizes = read( 2 );
            const std::size_t offset_size = static_cast<std::size_t>( sizes >> 12 );
            const std::size_t length_size = static_cast<std::size_t>( ( sizes >> 8 ) & 15 );
            const std::size_t base_size = static_cast<std::size_t>( ( sizes >> 4 ) & 15 );
            const std::size_t index_size = static_cast<std::size_t>( sizes & 15 );
            const std::size_t wide = version < 2 ? 2 : 4;
            const std::uint64_t count = read( wide );

            for ( std::uint64_t entry = 0; entry < count; ++entry )
            {
                const std::uint64_t item = read( wide );
                const std::uint64_t method = version == 0 ? 0 : read( 2 ) & 15;
                read( 2 );
                const std::uint64_t base = read( base_size );
                const std::uint64_t extents = read( 2 );
                const auto found = wanted.find( item );
                std::string_view beginning = found != wanted.end() && found->second ? kEmptyExif : std::string_view{};

                for ( std::uint64_t extent = 0; extent < extents; ++extent )
                {
                    if ( version != 0 )
                        read( index_size );

                    const std::uint64_t offset = read( offset_size );
                    const std::uint64_t length = read( length_size );

                    if ( found == wanted.end() )
                        continue;

                    if ( method > 1 || ( method == 1 && data == nullptr ) )
                        malformed();

                    const std::uint64_t from = base + offset + ( method == 1 ? data->from : 0 );

                    // A length of zero means to the end of the file, and would take the picture with it.
                    if ( length == 0 || from > file.size() || length > file.size() - from )
                        malformed();

                    for ( std::uint64_t byte = 0; byte < length; ++byte )
                    {
                        const bool written = byte < beginning.size();
                        clean[ static_cast<std::size_t>( from + byte ) ] = written
                            ? static_cast<std::uint8_t>( beginning[ static_cast<std::size_t>( byte ) ] ) : std::uint8_t{ 0 };
                    }

                    beginning.remove_prefix( static_cast<std::size_t>( std::min<std::uint64_t>( length, beginning.size() ) ) );
                }

                if ( found != wanted.end() )
                    wanted.erase( found );
            }

            // One named and never placed could be anywhere.
            if ( !wanted.empty() )
                malformed();

            return clean;
        }
    }

    int orientationOf( std::span<const std::uint8_t> file, ImageContent::Format format )
    {
        int orientation = 1;

        try
        {
            if ( format == Format::Jpeg )
            {
                forEachSegment( file, [&]( const Segment& segment )
                    {
                        if ( segment.marker == 0xE1 && text( segment.content ).starts_with( kExifPrefix ) && orientation == 1 )
                            orientation = orientationInExif( segment.content );
                    } );
            } else if ( format == Format::Png ) {
                forEachPngChunk( file, [&]( std::string_view name, Bytes, Bytes content )
                    {
                        if ( name == "eXIf" )
                            orientation = orientationInExif( content );
                    } );
            } else if ( format == Format::WebP ) {
                forEachWebPChunk( file, [&]( std::string_view name, Bytes content )
                    {
                        if ( name == "EXIF" )
                            orientation = orientationInExif( content );
                    } );
            }
        }
        catch ( const std::runtime_error& )
        {
            // What was read before the file stopped making sense stands, as in the readers other programs use.
        }

        return orientation;
    }

    ImageContent withoutDetails( const ImageContent& image )
    {
        const Bytes file = image.bytes();
        const int orientation = orientationOf( file, image.format );
        ImageContent clean = image;

        try
        {
            std::vector<std::uint8_t> kept = image.format == Format::Jpeg ? cleanJpeg( file, orientation )
                : image.format == Format::Png ? cleanPng( file, orientation )
                : image.format == Format::WebP ? cleanWebP( file, orientation )
                : cleanHeic( file );

            clean.file = std::make_shared<const std::vector<std::uint8_t>>( std::move( kept ) );
        }
        catch ( const std::runtime_error& )
        {
            throw std::runtime_error( std::format( "The place, time and camera in {} could not be found to leave out, so it was not kept.",
                image.name.empty() ? std::string( "the picture" ) : image.name ) );
        }

        return clean;
    }
}
