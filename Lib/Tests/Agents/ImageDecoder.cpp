// Opening a person's or a tool's picture (Specifications/Agents/Messages.md 4 and 8.3): the pixels HuggingFace's loader gives, the
// limits checked before anything is unpacked, and a kept copy with none of the photo's details.
//
// Pictures/make_pictures.py drew the files and printed the hashes, with Pillow, as transformers' load_image reads them.

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

import Mila;

namespace Mila::Tests::Agents
{
    using Mila::Agents::decodeImage;
    using Mila::Dnn::Conversation::ImageContent;
    using Mila::Agents::openImage;
    using Mila::Agents::withoutDetails;
    using Mila::Dnn::DecodedImage;
    using Mila::Dnn::dim_t;

    namespace
    {
        struct Expected
        {
            std::string_view file;
            dim_t width;
            dim_t height;
            std::uint64_t hash;
        };

        constexpr Expected kPictures[] = {
            { "plain.png", 97, 61, 0x6637EB20954B547E },
            { "wide-color.png", 97, 61, 0x6637EB20954B547E },
            { "transparent.png", 97, 61, 0x6637EB20954B547E },
            { "palette.png", 97, 61, 0xFC419968BBB52631 },
            { "plain.jpg", 97, 61, 0x58D9D2623C4C3DEE },
            { "progressive.jpg", 97, 61, 0x58D9D2623C4C3DEE },
            { "wide-color.jpg", 97, 61, 0x58D9D2623C4C3DEE },
            { "grey.jpg", 97, 61, 0xD96BD3995F5479AA },
            { "print.jpg", 97, 61, 0x5BF18131225AD4DA },
            { "turn-2.jpg", 97, 61, 0xD704D8CBA3B7505A },
            { "turn-3.jpg", 97, 61, 0xB807FBB85A7CA21E },
            { "turn-4.jpg", 97, 61, 0x451342D6D633E18A },
            { "turn-5.jpg", 61, 97, 0x40DE115FBE032D9A },
            { "turn-6.jpg", 61, 97, 0x3C7A38790199FE06 },
            { "turn-7.jpg", 61, 97, 0x714E1356C9429752 },
            { "turn-8.jpg", 61, 97, 0xF22845748AA9794E },
            { "photo.png", 61, 97, 0x0EA18315D2A2606E },
            { "photo.jpg", 61, 97, 0x3C7A38790199FE06 } };

        std::filesystem::path pathOf( std::string_view file )
        {
            return std::filesystem::path( MILA_TEST_PICTURES_DIR ) / file;
        }

        std::vector<std::uint8_t> bytesOf( std::string_view file )
        {
            std::ifstream in( pathOf( file ), std::ios::binary );

            return { std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() };
        }

        ImageContent openBytes( std::vector<std::uint8_t> bytes, std::string name )
        {
            return openImage( std::make_shared<const std::vector<std::uint8_t>>( std::move( bytes ) ), std::move( name ) );
        }

        ImageContent openWords( std::string_view words, std::string name )
        {
            return openBytes( { words.begin(), words.end() }, std::move( name ) );
        }

        std::uint64_t hashOf( const DecodedImage& image )
        {
            std::uint64_t hash = 0xCBF29CE484222325;

            for ( const std::uint8_t byte : image.pixels() )
            {
                hash = ( hash ^ byte ) * 0x100000001B3;
            }

            return hash;
        }

        bool holds( const ImageContent& image, std::string_view words )
        {
            return !std::ranges::search( image.bytes(), words, {}, []( std::uint8_t byte ) { return static_cast<char>( byte ); } ).empty();
        }

        /// What openImage says, or an empty string when it opens.
        template<typename TOpen>
        std::string refusalOf( TOpen&& open )
        {
            try
            {
                (void)open();
            }
            catch ( const std::runtime_error& refused )
            {
                return refused.what();
            }

            return {};
        }

        /// A WebP or HEIC, or nothing where this computer has no reader for it.
        std::optional<ImageContent> openWhereRead( std::string_view file )
        {
            try
            {
                return openImage( pathOf( file ) );
            }
            catch ( const std::runtime_error& refused )
            {
                EXPECT_NE( std::string_view( refused.what() ).find( "from the Microsoft Store" ), std::string_view::npos ) << refused.what();
            }

            return std::nullopt;
        }
    }

    TEST( ImageDecoderTests, EveryValueIsHuggingFacesLoaders )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif

        for ( const Expected& expected : kPictures )
        {
            SCOPED_TRACE( std::string( expected.file ) );
            const ImageContent image = openImage( pathOf( expected.file ) );
            const DecodedImage decoded = decodeImage( image );

            EXPECT_EQ( image.name, expected.file );
            EXPECT_EQ( image.width, expected.width );
            EXPECT_EQ( image.height, expected.height );
            EXPECT_EQ( decoded.width(), expected.width );
            EXPECT_EQ( decoded.height(), expected.height );
            EXPECT_EQ( hashOf( decoded ), expected.hash );
        }
    }

    TEST( ImageDecoderTests, WebP_IsTurnedAndIsHuggingFaces )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        const std::optional<ImageContent> image = openWhereRead( "photo.webp" );

        if ( !image.has_value() )
        {
            GTEST_SKIP() << "This computer has no reader for WebP.";
        }

        EXPECT_EQ( image->width, 61 );
        EXPECT_EQ( hashOf( decodeImage( *image ) ), 0x597DF61F946FB68B );
    }

    TEST( ImageDecoderTests, Heic_IsTurnedOnce )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        const std::optional<ImageContent> image = openWhereRead( "photo.heic" );

        if ( !image.has_value() )
        {
            GTEST_SKIP() << "This computer has no reader for HEIC.";
        }

        // Its reader is not HuggingFace's, so the values are compared with those of the same picture as a PNG, roughly.
        const DecodedImage heic = decodeImage( *image );
        const DecodedImage png = decodeImage( openImage( pathOf( "photo.png" ) ) );
        ASSERT_EQ( heic.width(), png.width() );
        ASSERT_EQ( heic.height(), png.height() );

        // The pixel of the PNG that each of the eight ways to turn or mirror the HEIC would put in its place, scaled to its sides.
        std::array<double, 8> differences{};

        for ( dim_t y = 0; y < heic.height(); ++y )
        {
            for ( dim_t x = 0; x < heic.width(); ++x )
            {
                for ( std::size_t turn = 0; turn < differences.size(); ++turn )
                {
                    dim_t from_x = turn % 2 == 0 ? x : heic.width() - 1 - x;
                    dim_t from_y = turn / 2 % 2 == 0 ? y : heic.height() - 1 - y;

                    if ( turn >= 4 )
                    {
                        const dim_t across = from_x;
                        from_x = from_y * heic.width() / heic.height();
                        from_y = across * heic.height() / heic.width();
                    }

                    for ( dim_t color = 0; color < 3; ++color )
                    {
                        differences[ turn ] += std::abs( static_cast<double>( heic.pixels()[ static_cast<std::size_t>( ( y * heic.width() + x ) * 3 + color ) ] )
                            - static_cast<double>( png.pixels()[ static_cast<std::size_t>( ( from_y * heic.width() + from_x ) * 3 + color ) ] ) );
                    }
                }
            }
        }

        std::cout << "[ HEIC ] differs from the PNG by";

        for ( const double difference : differences )
        {
            std::cout << ' ' << difference / static_cast<double>( png.pixels().size() );
        }

        std::cout << " of 255 on average, upright first\n";
        EXPECT_EQ( std::ranges::min_element( differences ), differences.begin() ) << "the picture is turned or mirrored";
    }

    TEST( ImageDecoderTests, APictureTooLarge_IsRefusedByItsHeader )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        EXPECT_EQ( refusalOf( [] { return openImage( pathOf( "map.png" ) ); } ),
            "map.png is 40,000 x 40,000 pixels, which is too large to open. Make it smaller and attach it again." );
    }

    TEST( ImageDecoderTests, WhatIsNoPicture_IsRefusedInWords )
    {
        EXPECT_NE( refusalOf( [] { return openWords( "GIF89a......", "dance.gif" ); } ).find( "dance.gif is a GIF, which Mila cannot open" ), std::string::npos );
        EXPECT_NE( refusalOf( [] { return openWords( "<?xml version=\"1.0\"?><svg xmlns=\"http://www.w3.org/2000/svg\">", "logo.png" ); } )
            .find( "logo.png is an SVG" ), std::string::npos ) << "its format is read from its bytes and not from its name";
        EXPECT_NE( refusalOf( [] { return openWords( "Dear Sir,", "letter.jpg" ); } ).find( "is not a picture Mila can open" ), std::string::npos );
        EXPECT_NE( refusalOf( [] { return openWords( "", "" ); } ).find( "The picture is empty" ), std::string::npos );
        EXPECT_NE( refusalOf( [] { return openImage( pathOf( "no-such-picture.png" ) ); } ).find( "no-such-picture.png could not be read" ),
            std::string::npos );
    }

    TEST( ImageDecoderTests, ADamagedPicture_IsRefusedOrShownInPart_AndNeverEndsTheProgram )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        for ( const Expected& expected : kPictures )
        {
            const std::vector<std::uint8_t> whole = bytesOf( expected.file );

            for ( std::size_t step = 1; step < 16; ++step )
            {
                std::vector<std::uint8_t> cut( whole.begin(), whole.begin() + static_cast<std::ptrdiff_t>( whole.size() * step / 16 ) );
                (void)refusalOf( [&] { return openBytes( cut, "cut" ); } );

                std::vector<std::uint8_t> changed = whole;
                changed[ whole.size() * step / 16 ] ^= 0xFF;
                (void)refusalOf( [&] { return openBytes( changed, "changed" ); } );
            }
        }
    }

    TEST( ImageDetailsTests, TheKeptCopy_HasNoneOfThePhotosDetails_AndTheSamePicture )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        for ( const std::string_view file : { "photo.jpg", "photo.png", "photo.webp", "photo.heic", "turn-3.jpg", "turn-5.jpg" } )
        {
            SCOPED_TRACE( std::string( file ) );
            const std::optional<ImageContent> image = openWhereRead( file );

            if ( !image.has_value() )
            {
                continue;
            }

            ASSERT_TRUE( holds( *image, "Planted" ) ) << "the file has nothing to leave out";

            const ImageContent kept = withoutDetails( *image );

            for ( const std::string_view detail : { "Planted", "2026:12:28", "GPSLatitude", "xmpmeta" } )
            {
                EXPECT_FALSE( holds( kept, detail ) ) << detail;
            }

            const DecodedImage before = decodeImage( *image );
            const DecodedImage after = decodeImage( kept );
            EXPECT_EQ( after.width(), before.width() );
            EXPECT_EQ( hashOf( after ), hashOf( before ) ) << "the picture itself changed";
        }
    }

    TEST( ImageDetailsTests, TheColorProfile_IsKept )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system's decoder is not written.";
#endif
        EXPECT_TRUE( holds( withoutDetails( openImage( pathOf( "photo.jpg" ) ) ), "ICC_PROFILE" ) );
        EXPECT_TRUE( holds( withoutDetails( openImage( pathOf( "wide-color.png" ) ) ), "iCCP" ) );
    }

    TEST( ImageDetailsTests, AFileWhoseDetailsCannotBeFound_IsRefused )
    {
        // Damaged at each place in turn: what comes back holds none of the details, or nothing comes back.
        for ( const std::string_view file : { "photo.jpg", "photo.png", "photo.webp", "photo.heic" } )
        {
            const std::vector<std::uint8_t> whole = bytesOf( file );
            const ImageContent::Format format = file.ends_with( "jpg" ) ? ImageContent::Format::Jpeg : file.ends_with( "png" ) ? ImageContent::Format::Png
                : file.ends_with( "webp" ) ? ImageContent::Format::WebP : ImageContent::Format::Heic;
            int refused = 0;

            for ( std::size_t at = 0; at < whole.size(); at += 3 )
            {
                std::vector<std::uint8_t> changed = whole;
                changed[ at ] ^= 0x55;

                const ImageContent image{ std::make_shared<const std::vector<std::uint8_t>>( std::move( changed ) ), format, std::string( file ), 61, 97 };

                try
                {
                    const ImageContent kept = withoutDetails( image );
                    EXPECT_FALSE( holds( kept, "Planted" ) || holds( kept, "2026:12:28" ) ) << file << " damaged at " << at;
                }
                catch ( const std::runtime_error& error )
                {
                    ++refused;
                    EXPECT_NE( std::string_view( error.what() ).find( file ), std::string_view::npos );
                }
            }

            EXPECT_GT( refused, 0 ) << file;
        }
    }
}
