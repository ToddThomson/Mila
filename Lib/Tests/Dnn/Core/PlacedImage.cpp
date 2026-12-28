/**
 * @file PlacedImage.cpp
 * @brief Images matched to a prompt's tokens, and where a prefill chunk and a reused prefix stop around them.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn
{
    using namespace Mila::Dnn;

    namespace
    {
        constexpr std::int32_t kImage = 9;

        PreparedImage imageOf( dim_t columns, dim_t rows, std::uint8_t value )
        {
            return PreparedImage( columns, rows, std::vector<std::uint8_t>( static_cast<std::size_t>( columns * rows * 3 ), value ) );
        }

        /// Images of 4 tokens at 3 and of 6 at 10.
        std::vector<PlacedImage> twoImages( std::uint8_t first = 1, std::uint8_t second = 2 )
        {
            return { PlacedImage{ 3, imageOf( 2, 2, first ) }, PlacedImage{ 10, imageOf( 3, 2, second ) } };
        }
    }

    TEST( PreparedImage, IsItsPixelsAndItsGrid )
    {
        const PreparedImage image = imageOf( 3, 2, 7 );

        EXPECT_EQ( image.tokens(), 6 );
        EXPECT_EQ( image.patchSize(), 3 );
        EXPECT_EQ( image, imageOf( 3, 2, 7 ) );
        EXPECT_NE( image, imageOf( 3, 2, 8 ) );
        EXPECT_NE( image, imageOf( 2, 3, 7 ) ) << "the same pixels in another grid are another image";

        const PreparedImage copy = image;
        EXPECT_EQ( copy.pixels().data(), image.pixels().data() ) << "a copy shares the pixels";

        EXPECT_THROW( PreparedImage( 0, 2, { 1, 2 } ), std::invalid_argument );
        EXPECT_THROW( PreparedImage( 2, 2, {} ), std::invalid_argument );
        EXPECT_THROW( PreparedImage( 2, 2, std::vector<std::uint8_t>( 5 ) ), std::invalid_argument );
    }

    TEST( PlacedImage, EachRunOfImageTokensIsAnImage )
    {
        const std::vector<std::int32_t> prompt{ 1, 2, kImage, kImage, 3, kImage, 4 };
        const std::vector<PreparedImage> images{ imageOf( 2, 1, 1 ), imageOf( 1, 1, 2 ) };

        const auto placed = placeImages( prompt, kImage, images );

        ASSERT_EQ( placed.size(), 2u );
        EXPECT_EQ( placed[ 0 ].position, 2 );
        EXPECT_EQ( placed[ 0 ].end(), 4 );
        EXPECT_EQ( placed[ 1 ].position, 5 );
        EXPECT_EQ( placed[ 1 ].image, images[ 1 ] );

        EXPECT_TRUE( placeImages( std::vector<std::int32_t>{ 1, 2 }, kImage, {} ).empty() );
        EXPECT_THROW( placeImages( prompt, kImage, {} ), std::invalid_argument ) << "image tokens and no image";
        EXPECT_THROW( placeImages( prompt, kImage, std::vector{ images[ 0 ] } ), std::invalid_argument );
        EXPECT_THROW( placeImages( prompt, kImage, std::vector{ images[ 1 ], images[ 0 ] } ), std::invalid_argument );
        EXPECT_THROW( placeImages( prompt, kImage, std::vector{ images[ 0 ], images[ 1 ], images[ 1 ] } ), std::invalid_argument );
    }

    TEST( PlacedImage, AChunkNeverCutsAnImage )
    {
        const auto images = twoImages();

        EXPECT_EQ( prefillChunkEnd( 0, 8, 20, {} ), 8 );
        EXPECT_EQ( prefillChunkEnd( 0, 8, 20, images ), 8 ) << "the first image lies whole in the chunk";
        EXPECT_EQ( prefillChunkEnd( 0, 7, 20, images ), 7 ) << "the chunk ends where the image does";
        EXPECT_EQ( prefillChunkEnd( 0, 6, 20, images ), 3 ) << "the chunk ends before the image it would cut";
        EXPECT_EQ( prefillChunkEnd( 3, 6, 20, images ), 9 );
        EXPECT_EQ( prefillChunkEnd( 7, 8, 20, images ), 10 );
        EXPECT_EQ( prefillChunkEnd( 16, 8, 20, images ), 20 );

        // The beginning of a prompt, up to an image or past it.
        EXPECT_EQ( prefillChunkEnd( 0, 8, 3, images ), 3 );
        EXPECT_EQ( prefillChunkEnd( 0, 16, 10, images ), 10 );

        EXPECT_THROW( prefillChunkEnd( 4, 8, 20, images ), std::invalid_argument ) << "starts inside an image";
        EXPECT_THROW( prefillChunkEnd( 0, 16, 12, images ), std::invalid_argument ) << "the prompt ends inside one";
        EXPECT_THROW( prefillChunkEnd( 10, 5, 20, images ), std::invalid_argument ) << "an image longer than a chunk";
    }

    TEST( PlacedImage, AReusedPrefixHoldsTheSameImagesWhole )
    {
        const auto images = twoImages();

        EXPECT_EQ( outsideImages( 3, images ), 3 );
        EXPECT_EQ( outsideImages( 5, images ), 3 );
        EXPECT_EQ( outsideImages( 7, images ), 7 );
        EXPECT_EQ( outsideImages( 15, images ), 10 );
        EXPECT_EQ( outsideImages( 16, images ), 16 );

        EXPECT_EQ( sharedWithImages( 18, images, twoImages() ), 18 );
        EXPECT_EQ( sharedWithImages( 18, images, twoImages( 1, 3 ) ), 10 ) << "the second image is another";
        EXPECT_EQ( sharedWithImages( 18, images, twoImages( 3, 2 ) ), 3 ) << "the first is";
        EXPECT_EQ( sharedWithImages( 9, images, twoImages( 1, 3 ) ), 9 ) << "the tokens part before the second";
        EXPECT_EQ( sharedWithImages( 18, images, std::vector{ images[ 0 ] } ), 10 ) << "the caches hold only the first";
        EXPECT_EQ( sharedWithImages( 2, images, {} ), 2 );
    }
}
