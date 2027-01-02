/**
 * @file ImageDecoder.Apple.cpp
 * @brief Pictures decoded by macOS's ImageIO.
 *
 * ImageIO is allowed the one format the file's first bytes name, so no other reader of the system's is given the file. The
 * pixels are taken as it stores them and never drawn, since drawing converts their colors and blends their transparency.
 */

module;

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

module Agents.ImageDecoder;

import std;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;
    using Mila::Dnn::dim_t;
    using Format = ImageContent::Format;

    namespace
    {
        struct Release
        {
            void operator()( CFTypeRef held ) const noexcept
            {
                CFRelease( held );
            }
        };

        /// What a Core Foundation call gave this program to let go of.
        template<typename TReference>
        using Held = std::unique_ptr<std::remove_pointer_t<TReference>, Release>;

        [[noreturn]] void refuseAsDamaged()
        {
            throw std::runtime_error( "is damaged, so it cannot be opened" );
        }

        template<typename TReference>
        Held<TReference> require( TReference given )
        {
            if ( given == nullptr )
                refuseAsDamaged();

            return Held<TReference>( given );
        }

        std::vector<CFTypeRef> typesOf( Format format )
        {
            switch ( format )
            {
                case Format::Png:
                    return { CFSTR( "public.png" ) };

                case Format::Jpeg:
                    return { CFSTR( "public.jpeg" ) };

                case Format::WebP:
                    return { CFSTR( "org.webmproject.webp" ) };

                // One picture, several in a row, and the family's own name.
                case Format::Heic:
                    return { CFSTR( "public.heic" ), CFSTR( "public.heics" ), CFSTR( "public.heif" ) };
            }

            return {};
        }

        /// A file ImageIO reads, and what it was opened with, which outlives it.
        struct OpenedFile
        {
            Held<CFDataRef> bytes;
            Held<CFDictionaryRef> options;
            Held<CGImageSourceRef> source;
        };

        OpenedFile openFile( std::span<const std::uint8_t> file, Format format )
        {
            const std::vector<CFTypeRef> types = typesOf( format );
            const Held<CFArrayRef> allowed = require( CFArrayCreate( nullptr, const_cast<const void**>( types.data() ),
                static_cast<CFIndex>( types.size() ), &kCFTypeArrayCallBacks ) );

            const void* keys[] = { kCGImageSourceAllowableTypes, kCGImageSourceShouldCache };
            const void* values[] = { allowed.get(), kCFBooleanFalse };

            OpenedFile opened;
            opened.bytes = require( CFDataCreateWithBytesNoCopy( nullptr, file.data(), static_cast<CFIndex>( file.size() ), kCFAllocatorNull ) );
            opened.options = require( CFDictionaryCreate( nullptr, keys, values, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks ) );
            opened.source = require( CGImageSourceCreateWithData( opened.bytes.get(), opened.options.get() ) );

            if ( CGImageSourceGetCount( opened.source.get() ) < 1 )
                refuseAsDamaged();

            return opened;
        }

        long numberIn( CFDictionaryRef properties, CFStringRef key, long otherwise )
        {
            long value = otherwise;
            const auto number = static_cast<CFNumberRef>( CFDictionaryGetValue( properties, key ) );

            if ( number != nullptr )
                CFNumberGetValue( number, kCFNumberLongType, &value );

            return value;
        }

        /// A PNG's size, from the chunk every PNG begins with. ImageIO gives 0 x 0 for one it finds too large.
        StoredSize sizeInPngHeader( std::span<const std::uint8_t> file )
        {
            constexpr std::size_t kName = 12;
            constexpr std::size_t kWidth = 16;
            constexpr std::size_t kHeight = 20;

            if ( file.size() < kHeight + 4 || !std::ranges::equal( file.subspan( kName, 4 ), std::string_view( "IHDR" ) ) )
                refuseAsDamaged();

            const auto number = [&]( std::size_t at )
                {
                    return static_cast<dim_t>( file[ at ] ) << 24 | static_cast<dim_t>( file[ at + 1 ] ) << 16
                        | static_cast<dim_t>( file[ at + 2 ] ) << 8 | static_cast<dim_t>( file[ at + 3 ] );
                };

            return { number( kWidth ), number( kHeight ) };
        }

        /// The bytes of one pixel, and which of them are its red, green and blue.
        struct PixelLayout
        {
            std::size_t pixel_bytes;
            std::array<std::size_t, 3> colors;
        };

        /// How ImageIO laid out a grey or colored picture, or nothing for a layout that is not whole bytes a color.
        std::optional<PixelLayout> layoutOf( CGImageRef image )
        {
            const CGColorSpaceModel model = CGColorSpaceGetModel( CGImageGetColorSpace( image ) );
            const std::size_t bits = CGImageGetBitsPerComponent( image );
            const std::uint32_t information = CGImageGetBitmapInfo( image );
            const std::uint32_t order = information & kCGBitmapByteOrderMask;
            const std::uint32_t transparency = information & kCGBitmapAlphaInfoMask;

            if ( ( model != kCGColorSpaceModelRGB && model != kCGColorSpaceModelMonochrome ) || ( bits != 8 && bits != 16 )
                || ( information & kCGBitmapFloatInfoMask ) != 0 || ( information & kCGImagePixelFormatMask ) != 0
                || transparency == kCGImageAlphaPremultipliedFirst || transparency == kCGImageAlphaPremultipliedLast
                || CGImageGetDecode( image ) != nullptr )
            {
                return std::nullopt;
            }

            const bool as_written = order == kCGBitmapByteOrderDefault || order == kCGBitmapByteOrder16Big || order == kCGBitmapByteOrder32Big;
            const bool upper_byte_last = bits == 16 && order == kCGBitmapByteOrder16Little;
            const bool backwards = bits == 8 && order == kCGBitmapByteOrder32Little && CGImageGetBitsPerPixel( image ) == 32;

            if ( !as_written && !upper_byte_last && !backwards )
                return std::nullopt;

            const std::size_t before = transparency == kCGImageAlphaFirst || transparency == kCGImageAlphaNoneSkipFirst ? 1 : 0;
            PixelLayout layout{ CGImageGetBitsPerPixel( image ) / 8, {} };

            for ( std::size_t color = 0; color < 3; ++color )
            {
                const std::size_t place = before + ( model == kCGColorSpaceModelRGB ? color : 0 );

                // Of 16 bits the upper 8.
                layout.colors[ color ] = backwards ? 3 - place : place * ( bits / 8 ) + ( upper_byte_last ? 1 : 0 );
            }

            return layout;
        }

        /// Calls convert( in, out ) for each pixel of a picture of whole bytes, `in` as ImageIO stores it and `out` red, green and blue.
        template<typename TConvert>
        std::vector<std::uint8_t> convertPixels( CGImageRef image, std::size_t pixel_bytes, TConvert&& convert )
        {
            const std::size_t width = CGImageGetWidth( image );
            const std::size_t height = CGImageGetHeight( image );
            const std::size_t stride = CGImageGetBytesPerRow( image );
            const Held<CFDataRef> stored = require( CGDataProviderCopyData( CGImageGetDataProvider( image ) ) );

            if ( stride < width * pixel_bytes || static_cast<std::size_t>( CFDataGetLength( stored.get() ) ) < stride * ( height - 1 ) + width * pixel_bytes )
                refuseAsDamaged();

            std::vector<std::uint8_t> pixels( width * height * 3 );
            std::uint8_t* out = pixels.data();

            for ( std::size_t row = 0; row < height; ++row )
            {
                const std::uint8_t* in = CFDataGetBytePtr( stored.get() ) + row * stride;

                for ( std::size_t column = 0; column < width; ++column )
                {
                    convert( in, out );
                    in += pixel_bytes;
                    out += 3;
                }
            }

            return pixels;
        }

        /// The colors a palette holds, red, green and blue of each, or nothing for a picture without one of that kind.
        std::vector<std::uint8_t> paletteOf( CGImageRef image )
        {
            const CGColorSpaceRef space = CGImageGetColorSpace( image );

            if ( CGColorSpaceGetModel( space ) != kCGColorSpaceModelIndexed || CGImageGetBitsPerPixel( image ) != 8 || CGImageGetDecode( image ) != nullptr
                || CGColorSpaceGetNumberOfComponents( CGColorSpaceGetBaseColorSpace( space ) ) != 3 )
            {
                return {};
            }

            std::vector<std::uint8_t> palette( CGColorSpaceGetColorTableCount( space ) * 3 );
            CGColorSpaceGetColorTable( space, palette.data() );

            // One byte can name any of 256, whatever the file holds.
            palette.resize( 256 * 3 );

            return palette;
        }

        /// A picture in any other layout, such as the 10 bits a color of some HEICs, drawn in its own colors so that none is converted.
        std::vector<std::uint8_t> drawn( CGImageRef image )
        {
            const std::size_t width = CGImageGetWidth( image );
            const std::size_t height = CGImageGetHeight( image );
            CGColorSpaceRef own = CGImageGetColorSpace( image );
            Held<CGColorSpaceRef> standard;

            if ( own == nullptr || CGColorSpaceGetModel( own ) != kCGColorSpaceModelRGB )
            {
                standard = require( CGColorSpaceCreateWithName( kCGColorSpaceSRGB ) );
                own = standard.get();
            }

            const Held<CGContextRef> canvas = require( CGBitmapContextCreate( nullptr, width, height, 8, width * 4, own, kCGImageAlphaNoneSkipLast ) );
            CGContextSetInterpolationQuality( canvas.get(), kCGInterpolationNone );
            CGContextDrawImage( canvas.get(), CGRectMake( 0, 0, static_cast<CGFloat>( width ), static_cast<CGFloat>( height ) ), image );
            const Held<CGImageRef> result = require( CGBitmapContextCreateImage( canvas.get() ) );

            return convertPixels( result.get(), 4, []( const std::uint8_t* in, std::uint8_t* out ) { std::copy_n( in, 3, out ); } );
        }
    }

    StoredSize readStoredSize( std::span<const std::uint8_t> file, ImageContent::Format format )
    {
        if ( format == Format::Png )
            return sizeInPngHeader( file );

        const OpenedFile opened = openFile( file, format );
        const Held<CFDictionaryRef> properties = require( CGImageSourceCopyPropertiesAtIndex( opened.source.get(), 0, opened.options.get() ) );

        StoredSize size{ numberIn( properties.get(), kCGImagePropertyPixelWidth, 0 ), numberIn( properties.get(), kCGImagePropertyPixelHeight, 0 ) };

        if ( format == Format::Heic )
        {
            const long turn = numberIn( properties.get(), kCGImagePropertyOrientation, 1 );
            size.heic_turn = turn >= 1 && turn <= 8 ? static_cast<int>( turn ) : 1;
        }

        return size;
    }

    std::vector<std::uint8_t> decodeStored( std::span<const std::uint8_t> file, ImageContent::Format format, const StoredSize& size )
    {
        const OpenedFile opened = openFile( file, format );
        const Held<CGImageRef> image = require( CGImageSourceCreateImageAtIndex( opened.source.get(), 0, opened.options.get() ) );

        if ( std::cmp_not_equal( CGImageGetWidth( image.get() ), size.width ) || std::cmp_not_equal( CGImageGetHeight( image.get() ), size.height )
            || CGImageGetColorSpace( image.get() ) == nullptr )
        {
            refuseAsDamaged();
        }

        if ( CGColorSpaceGetModel( CGImageGetColorSpace( image.get() ) ) == kCGColorSpaceModelCMYK && CGImageGetBitsPerPixel( image.get() ) == 32 )
        {
            // A JPEG's inks are stored inverted, which ImageIO says by a range that runs from 1 to 0.
            const CGFloat* range = CGImageGetDecode( image.get() );
            const std::uint8_t inverted = range != nullptr && range[ 0 ] > range[ 1 ] ? 0xFF : 0;

            return convertPixels( image.get(), 4, [inverted]( const std::uint8_t* in, std::uint8_t* out )
                {
                    const std::array<std::uint8_t, 4> inks{ static_cast<std::uint8_t>( in[ 0 ] ^ inverted ), static_cast<std::uint8_t>( in[ 1 ] ^ inverted ),
                        static_cast<std::uint8_t>( in[ 2 ] ^ inverted ), static_cast<std::uint8_t>( in[ 3 ] ^ inverted ) };

                    convertInks( inks.data(), out );
                } );
        }

        if ( const std::vector<std::uint8_t> palette = paletteOf( image.get() ); !palette.empty() )
        {
            return convertPixels( image.get(), 1, [&palette]( const std::uint8_t* in, std::uint8_t* out )
                {
                    std::copy_n( palette.data() + static_cast<std::size_t>( *in ) * 3, 3, out );
                } );
        }

        if ( const std::optional<PixelLayout> layout = layoutOf( image.get() ) )
        {
            return convertPixels( image.get(), layout->pixel_bytes, [colors = layout->colors]( const std::uint8_t* in, std::uint8_t* out )
                {
                    out[ 0 ] = in[ colors[ 0 ] ];
                    out[ 1 ] = in[ colors[ 1 ] ];
                    out[ 2 ] = in[ colors[ 2 ] ];
                } );
        }

        return drawn( image.get() );
    }
}
