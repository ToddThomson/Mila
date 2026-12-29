// Qwen 4's resize and squares against HuggingFace's, value for value (Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 2.1).
//
// The hashes are of transformers 5.27.1's own squares, on torch 2.11.0 and torchvision 0.26.0, for pictures drawn by the formula
// below, printed by Lib/Tools/Converters/Qwen4/hf_qwen4_image_resize_reference.py. Print them again rather than edit one.

#include <gtest/gtest.h>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4Preparation
{
    using Mila::Dnn::DecodedImage;
    using Mila::Dnn::dim_t;
    using Mila::Dnn::PreparedImage;
    using Mila::Dnn::Qwen4::imageGrid;
    using Mila::Dnn::Qwen4::kNormalImageTokens;

    namespace
    {
        struct Reference
        {
            dim_t width;
            dim_t height;
            dim_t columns;
            dim_t rows;
            std::uint64_t hash;
        };

        constexpr Reference kReferences[] = {
            { 1056, 576, 33, 18, 0x0C8926725B4117B5 },
            { 2017, 1511, 63, 47, 0x988A8F5331BCE559 },
            { 640, 480, 20, 15, 0xDD722477EC283105 },
            { 480, 640, 15, 20, 0xB81E1F4F0FF26A85 },
            { 97, 61, 11, 7, 0xF827DC3EE79288F9 },
            { 30, 30, 8, 8, 0x43A677045BE9916A },
            { 1, 1, 8, 8, 0xD0FEA584B1DE2325 },
            { 3000, 40, 94, 1, 0xA7DFD63B8899467F },
            { 40, 3000, 1, 94, 0x00471473C3FD822F },
            { 1400, 7, 114, 1, 0x41B6BE479DC12CCA },
            { 1920, 1080, 60, 34, 0x5F93C509B90A9D23 },
            { 400, 432, 12, 14, 0xFE238E9E6C3978D1 },
            { 1520, 816, 48, 26, 0x1EAEE76119BF12CB },
            { 4032, 3024, 73, 55, 0x89E9539D1D2A790C } };

        DecodedImage drawn( dim_t width, dim_t height )
        {
            std::vector<std::uint8_t> pixels;
            pixels.reserve( static_cast<std::size_t>( width * height * 3 ) );

            for ( std::uint32_t y = 0; y < static_cast<std::uint32_t>( height ); ++y )
            {
                for ( std::uint32_t x = 0; x < static_cast<std::uint32_t>( width ); ++x )
                {
                    for ( std::uint32_t channel = 0; channel < 3; ++channel )
                    {
                        pixels.push_back( static_cast<std::uint8_t>(
                            x * 3 + y * 5 + channel * 40 + ( x * y >> 4 ) + ( ( x / 5 + y / 7 ) % 2 ) * 160 ) );
                    }
                }
            }

            return DecodedImage( width, height, std::move( pixels ) );
        }

        std::uint64_t hashOf( std::span<const std::uint8_t> bytes )
        {
            std::uint64_t hash = 0xCBF29CE484222325;

            for ( const std::uint8_t byte : bytes )
            {
                hash = ( hash ^ byte ) * 0x100000001B3;
            }

            return hash;
        }
    }

    TEST( Qwen4ImagePreparationTests, EveryValueIsHuggingFaces )
    {
        for ( const Reference& reference : kReferences )
        {
            SCOPED_TRACE( ::testing::Message() << reference.width << " x " << reference.height );
            const PreparedImage prepared = Mila::Dnn::Qwen4::prepareImage( drawn( reference.width, reference.height ), kNormalImageTokens );

            EXPECT_EQ( prepared.columns(), reference.columns );
            EXPECT_EQ( prepared.rows(), reference.rows );
            EXPECT_EQ( hashOf( prepared.pixels() ), reference.hash );
        }
    }

    TEST( Qwen4ImagePreparationTests, ThePositionsOfAPrompt_AreKnownFromTheSizeAlone )
    {
        for ( const Reference& reference : kReferences )
        {
            const auto grid = imageGrid( reference.width, reference.height, kNormalImageTokens );
            EXPECT_EQ( grid.tokens(), reference.columns * reference.rows );
        }

        // The model's own limit leaves the camera's picture nearly as it is.
        const auto whole = imageGrid( 4032, 3024, 4 * kNormalImageTokens );
        EXPECT_EQ( whole.columns, 126 );
        EXPECT_EQ( whole.rows, 94 );

        // Every size over the largest comes within it.
        for ( const dim_t width : { 2049, 4097, 12000, 65000 } )
        {
            for ( const dim_t height : { 2049, 3001, 12000, 65000 } )
                EXPECT_LE( imageGrid( width, height, kNormalImageTokens ).tokens(), kNormalImageTokens );
        }

        EXPECT_THROW( (void)imageGrid( 0, 5, kNormalImageTokens ), std::invalid_argument );
        EXPECT_THROW( (void)imageGrid( 2001, 10, kNormalImageTokens ), std::invalid_argument ) << "over 200 to 1";
        EXPECT_NO_THROW( (void)imageGrid( 2000, 10, kNormalImageTokens ) );
    }
}
