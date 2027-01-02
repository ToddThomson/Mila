/**
 * @file ImageDecoder.cpp
 * @brief What opening a picture is on every system: its format, its limits and its turn. The interface is ImageDecoder.ixx.
 */

module Agents.ImageDecoder;

import std;
import Core.FilePath;
import Agents.ImageDetails;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;
    using Mila::Dnn::DecodedImage;
    using Mila::Dnn::dim_t;
    using Format = ImageContent::Format;

    namespace
    {
        std::string called( std::string_view name )
        {
            return name.empty() ? std::string( "The picture" ) : std::string( name );
        }

        [[noreturn]] void refuse( std::string_view name, std::string_view why )
        {
            throw std::runtime_error( std::format( "{} {}.", called( name ), why ) );
        }

        /// 40000 as 40,000.
        std::string grouped( dim_t value )
        {
            std::string digits = std::to_string( value );

            for ( std::size_t at = digits.size(); at > 3; )
            {
                at -= 3;
                digits.insert( at, "," );
            }

            return digits;
        }

        Format formatOf( std::span<const std::uint8_t> file, std::string_view name )
        {
            const std::string_view first( reinterpret_cast<const char*>( file.data() ), std::min<std::size_t>( file.size(), 1024 ) );
            const auto at = [&]( std::size_t from, std::string_view word ) { return first.size() >= from && first.substr( from ).starts_with( word ); };

            if ( at( 0, "\x89PNG\r\n\x1A\n" ) )
                return Format::Png;

            if ( at( 0, "\xFF\xD8\xFF" ) )
                return Format::Jpeg;

            if ( at( 0, "RIFF" ) && at( 8, "WEBP" ) )
                return Format::WebP;

            if ( at( 4, "ftyp" ) )
            {
                for ( const std::string_view brand : { "heic", "heix", "heim", "heis", "hevc", "hevx" } )
                {
                    if ( first.substr( 0, 64 ).contains( brand ) )
                        return Format::Heic;
                }
            }

            const std::string_view kind = at( 0, "GIF8" ) ? "a GIF" : at( 0, "BM" ) ? "a BMP" : at( 4, "ftypavif" ) ? "an AVIF"
                : at( 0, std::string_view( "II*\0", 4 ) ) || at( 0, std::string_view( "MM\0*", 4 ) ) ? "a TIFF"
                : first.contains( "<svg" ) ? "an SVG" : "";

            refuse( name, kind.empty() ? std::string( "is not a picture Mila can open. It opens PNG, JPEG, WebP and HEIC" )
                : std::format( "is {}, which Mila cannot open. Save it as a PNG or JPEG and attach that", kind ) );
        }

        /// What the system's decoder answers, its half sentence made whole when it refuses.
        template<typename TAsk>
        auto fromDecoder( std::string_view name, TAsk&& ask )
        {
            try
            {
                return ask();
            }
            catch ( const std::runtime_error& error )
            {
                refuse( name, error.what() );
            }
        }

        /// The size, refused where it is too large before anything is unpacked.
        StoredSize checkedSize( std::span<const std::uint8_t> file, Format format, std::string_view name )
        {
            const StoredSize size = fromDecoder( name, [&] { return readStoredSize( file, format ); } );

            if ( size.width < 1 || size.height < 1 )
                refuse( name, "is damaged, so it cannot be opened" );

            if ( size.width > kMaximumImagePixels / size.height )
            {
                refuse( name, std::format( "is {} x {} pixels, which is too large to open. Make it smaller and attach it again",
                    grouped( size.width ), grouped( size.height ) ) );
            }

            return size;
        }

        /// a * b / 255 as Pillow rounds it.
        int scaled( int a, int b ) noexcept
        {
            const int product = a * b + 128;

            return ( ( product >> 8 ) + product ) >> 8;
        }

        /// The pixels turned as the file's orientation asks.
        std::vector<std::uint8_t> turned( std::vector<std::uint8_t> pixels, const StoredSize& size, int orientation )
        {
            if ( orientation == 1 )
                return pixels;

            const dim_t width = size.width;
            const dim_t height = size.height;
            const dim_t upright_width = orientation >= 5 ? height : width;
            const dim_t upright_height = orientation >= 5 ? width : height;

            std::vector<std::uint8_t> upright( pixels.size() );
            std::uint8_t* out = upright.data();

            for ( dim_t y = 0; y < upright_height; ++y )
            {
                for ( dim_t x = 0; x < upright_width; ++x )
                {
                    dim_t column = orientation >= 5 ? y : x;
                    dim_t row = orientation >= 5 ? x : y;

                    if ( orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8 )
                        column = width - 1 - column;

                    if ( orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7 )
                        row = height - 1 - row;

                    const std::uint8_t* in = pixels.data() + static_cast<std::size_t>( ( row * width + column ) * 3 );
                    *out++ = in[ 0 ];
                    *out++ = in[ 1 ];
                    *out++ = in[ 2 ];
                }
            }

            return upright;
        }

        /// Checked, decoded and turned.
        DecodedImage decoded( std::span<const std::uint8_t> file, Format format, std::string_view name )
        {
            const StoredSize size = checkedSize( file, format, name );
            const int orientation = format == Format::Heic ? size.heic_turn : orientationOf( file, format );
            std::vector<std::uint8_t> pixels = turned(
                fromDecoder( name, [&] { return decodeStored( file, format, size ); } ), size, orientation );

            return orientation >= 5 ? DecodedImage( size.height, size.width, std::move( pixels ) )
                : DecodedImage( size.width, size.height, std::move( pixels ) );
        }
    }

    void convertInks( const std::uint8_t* inks, std::uint8_t* colors ) noexcept
    {
        const int light = 255 - inks[ 3 ];

        for ( int color = 0; color < 3; ++color )
            colors[ color ] = static_cast<std::uint8_t>( std::clamp( light - scaled( inks[ color ], light ), 0, 255 ) );
    }

    ImageContent openImage( const std::filesystem::path& file, std::optional<std::string> known_as )
    {
        const std::string name = known_as.has_value() ? std::move( *known_as ) : Core::utf8FromPath( file.filename() );
        std::error_code failed;
        const std::uintmax_t bytes = std::filesystem::file_size( file, failed );

        if ( failed )
            refuse( name, "could not be read" );

        if ( bytes > kMaximumImageFileBytes )
            refuse( name, std::format( "is {} MB, and the largest picture Mila opens is 256 MB", bytes >> 20 ) );

        std::vector<std::uint8_t> read( static_cast<std::size_t>( bytes ) );
        std::ifstream in( file, std::ios::binary );

        if ( !in || !in.read( reinterpret_cast<char*>( read.data() ), static_cast<std::streamsize>( read.size() ) ) )
            refuse( name, "could not be read" );

        return openImage( std::make_shared<const std::vector<std::uint8_t>>( std::move( read ) ), name );
    }

    ImageContent openImage( std::shared_ptr<const std::vector<std::uint8_t>> file, std::string name )
    {
        if ( file == nullptr || file->empty() )
            refuse( name, "is empty" );

        if ( file->size() > kMaximumImageFileBytes )
            refuse( name, std::format( "is {} MB, and the largest picture Mila opens is 256 MB", file->size() >> 20 ) );

        const Format format = formatOf( *file, name );
        const DecodedImage image = decoded( *file, format, name );

        return ImageContent{ std::move( file ), format, std::move( name ), image.width(), image.height() };
    }

    DecodedImage decodeImage( const ImageContent& image )
    {
        return decoded( image.bytes(), image.format, image.name );
    }
}
