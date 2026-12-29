/**
 * @file ImageDecoder.Windows.cpp
 * @brief Pictures decoded by the Windows Imaging Component.
 *
 * The decoder is made for the format the file's first bytes name, never the one Windows would choose for it, so no other
 * reader a computer has installed is given the file.
 */

module;

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

module Agents.ImageDecoder;

import std;

namespace Mila::Agents
{
    using Mila::Dnn::Conversation::ImageContent;
    using Microsoft::WRL::ComPtr;
    using Mila::Dnn::dim_t;
    using Format = ImageContent::Format;

    namespace
    {
        constexpr std::string_view kDamaged = "is damaged, so it cannot be opened";

        void require( HRESULT result, std::string_view otherwise = kDamaged )
        {
            if ( FAILED( result ) )
                throw std::runtime_error( std::string( otherwise ) );
        }

        /// COM on this thread for as long as this lives; a thread that has it in another mode keeps that one.
        class ComThread
        {
        public:

            ComThread() : begun_( SUCCEEDED( CoInitializeEx( nullptr, COINIT_MULTITHREADED ) ) ) {}

            ~ComThread()
            {
                if ( begun_ )
                    CoUninitialize();
            }

            ComThread( const ComThread& ) = delete;
            ComThread& operator=( const ComThread& ) = delete;

        private:
            bool begun_;
        };

        GUID containerOf( Format format ) noexcept
        {
            switch ( format )
            {
                case Format::Png:
                    return GUID_ContainerFormatPng;

                case Format::Jpeg:
                    return GUID_ContainerFormatJpeg;

                case Format::WebP:
                    return GUID_ContainerFormatWebp;

                case Format::Heic:
                    return GUID_ContainerFormatHeif;
            }

            return GUID_ContainerFormatPng;
        }

        /// A file's first frame, and what it was made with, which outlives it.
        struct OpenedFrame
        {
            ComPtr<IWICImagingFactory> factory;
            ComPtr<IWICStream> stream;
            ComPtr<IWICBitmapDecoder> decoder;
            ComPtr<IWICBitmapFrameDecode> frame;
        };

        OpenedFrame openFrame( std::span<const std::uint8_t> file, Format format )
        {
            OpenedFrame opened;
            require( CoCreateInstance( CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS( &opened.factory ) ),
                "cannot be opened, because Windows' picture decoder did not start" );

            const std::string_view missing = format == Format::Heic
                ? "is a HEIC, and Windows needs its HEIF Image Extensions from the Microsoft Store to open one"
                : format == Format::WebP ? "is a WebP, and Windows needs its WebP Image Extensions from the Microsoft Store to open one"
                : "cannot be opened, because Windows has no decoder for it";

            require( opened.factory->CreateDecoder( containerOf( format ), nullptr, &opened.decoder ), missing );
            require( opened.factory->CreateStream( &opened.stream ) );

            // The stream only reads, though its interface takes bytes it could write.
            require( opened.stream->InitializeFromMemory( const_cast<BYTE*>( file.data() ), static_cast<DWORD>( file.size() ) ) );

            const HRESULT begun = opened.decoder->Initialize( opened.stream.Get(), WICDecodeMetadataCacheOnDemand );
            require( begun, begun == WINCODEC_ERR_COMPONENTNOTFOUND || begun == WINCODEC_ERR_COMPONENTINITIALIZEFAILURE ? missing : kDamaged );
            require( opened.decoder->GetFrame( 0, &opened.frame ) );

            return opened;
        }

        /// a * b / 255 as Pillow rounds it.
        int scaled( int a, int b ) noexcept
        {
            const int product = a * b + 128;

            return ( ( product >> 8 ) + product ) >> 8;
        }

        /// How a row in one of WIC's formats becomes red, green and blue.
        struct RowFormat
        {
            WICPixelFormatGUID asked;
            std::size_t bytes_per_pixel;
            void ( *toRgb )( const std::uint8_t* in, std::uint8_t* out );
        };

        /// Formats WIC would convert its own way are read as stored and converted here as HuggingFace's loader does.
        RowFormat rowFormatFor( const WICPixelFormatGUID& stored ) noexcept
        {
            if ( stored == GUID_WICPixelFormat32bppCMYK )
            {
                return { stored, 4, []( const std::uint8_t* in, std::uint8_t* out )
                    {
                        const int light = 255 - in[ 3 ];

                        for ( int color = 0; color < 3; ++color )
                            out[ color ] = static_cast<std::uint8_t>( std::clamp( light - scaled( in[ color ], light ), 0, 255 ) );
                    } };
            }

            // The upper 8 bits of 16, the second byte of each value.
            if ( stored == GUID_WICPixelFormat16bppGray )
                return { stored, 2, []( const std::uint8_t* in, std::uint8_t* out ) { out[ 0 ] = out[ 1 ] = out[ 2 ] = in[ 1 ]; } };

            const auto upperBytes = []( const std::uint8_t* in, std::uint8_t* out )
                {
                    out[ 0 ] = in[ 1 ];
                    out[ 1 ] = in[ 3 ];
                    out[ 2 ] = in[ 5 ];
                };

            if ( stored == GUID_WICPixelFormat48bppRGB )
                return { stored, 6, upperBytes };

            if ( stored == GUID_WICPixelFormat64bppRGBA )
                return { stored, 8, upperBytes };

            // Transparency is dropped and not blended: the color beneath it is what a model is given.
            return { GUID_WICPixelFormat32bppBGRA, 4, []( const std::uint8_t* in, std::uint8_t* out )
                {
                    out[ 0 ] = in[ 2 ];
                    out[ 1 ] = in[ 1 ];
                    out[ 2 ] = in[ 0 ];
                } };
        }
    }

    StoredSize readStoredSize( std::span<const std::uint8_t> file, ImageContent::Format format )
    {
        const ComThread com;
        const OpenedFrame opened = openFrame( file, format );
        UINT width = 0;
        UINT height = 0;
        require( opened.frame->GetSize( &width, &height ) );

        return { static_cast<dim_t>( width ), static_cast<dim_t>( height ) };
    }

    std::vector<std::uint8_t> decodeStored( std::span<const std::uint8_t> file, ImageContent::Format format, const StoredSize& size )
    {
        const ComThread com;
        const OpenedFrame opened = openFrame( file, format );

        WICPixelFormatGUID stored{};
        require( opened.frame->GetPixelFormat( &stored ) );
        const RowFormat row_format = rowFormatFor( stored );
        ComPtr<IWICBitmapSource> source = opened.frame;

        if ( stored != row_format.asked )
        {
            ComPtr<IWICFormatConverter> converter;
            require( opened.factory->CreateFormatConverter( &converter ) );
            require( converter->Initialize( opened.frame.Get(), row_format.asked, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom ) );
            source = converter;
        }

        // A few rows at a time, so the picture is never held twice.
        constexpr dim_t kRows = 64;
        const std::size_t stride = static_cast<std::size_t>( size.width ) * row_format.bytes_per_pixel;
        std::vector<std::uint8_t> strip( stride * static_cast<std::size_t>( std::min( kRows, size.height ) ) );
        std::vector<std::uint8_t> pixels( static_cast<std::size_t>( size.width * size.height * 3 ) );
        std::uint8_t* out = pixels.data();

        for ( dim_t row = 0; row < size.height; row += kRows )
        {
            const dim_t rows = std::min( kRows, size.height - row );
            const WICRect rectangle{ 0, static_cast<INT>( row ), static_cast<INT>( size.width ), static_cast<INT>( rows ) };
            require( source->CopyPixels( &rectangle, static_cast<UINT>( stride ), static_cast<UINT>( strip.size() ), strip.data() ) );

            const std::uint8_t* in = strip.data();

            for ( dim_t pixel = 0; pixel < rows * size.width; ++pixel )
            {
                row_format.toRgb( in, out );
                in += row_format.bytes_per_pixel;
                out += 3;
            }
        }

        return pixels;
    }
}
