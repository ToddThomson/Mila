// Gemma 4's resize and patches against HuggingFace's, value for value (Specifications/Dnn/Models/Gemma/Gemma4Modality.md 2).
//
// The hashes are of transformers 5.12.1's own patches, on torch 2.11.0 and torchvision 0.26.0, for pictures drawn by the formula
// below, printed by Lib/Tools/Converters/Gemma/hf_gemma_image_resize_reference.py. Print them again rather than edit one.

#include <gtest/gtest.h>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models
{
    using Mila::Dnn::DecodedImage;
    using Mila::Dnn::dim_t;
    using Mila::Dnn::PreparedImage;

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
            { 1056, 576, 22, 12, 0x234F7CDC6451E97D },
            { 2017, 1511, 19, 14, 0x29E36ADC07413DB9 },
            { 640, 480, 19, 14, 0x5A1B6DCB2CB0B7C0 },
            { 480, 640, 14, 19, 0x9A2E2117B411D3DC },
            { 97, 61, 21, 13, 0x2E408EB026C8D9DF },
            { 30, 30, 16, 16, 0x513E3E1EEEB3173B },
            { 1, 1, 16, 16, 0x870E67C61FBE2325 },
            { 3000, 40, 144, 1, 0x73456EC68592B1CA },
            { 40, 3000, 1, 144, 0x42682EE21A3245C2 },
            { 20000, 7, 280, 1, 0xE39BFA7EB95158FA },
            { 1920, 1080, 22, 12, 0x8FF5FAF4E4B0BD40 },
            { 4032, 3024, 19, 14, 0x382B8967E086AC9E } };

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

    TEST( GemmaImagePreparationTests, EveryValueIsHuggingFaces )
    {
        for ( const Reference& reference : kReferences )
        {
            SCOPED_TRACE( ::testing::Message() << reference.width << " x " << reference.height );
            const PreparedImage prepared = Mila::Dnn::Gemma::prepareImage( drawn( reference.width, reference.height ) );

            EXPECT_EQ( prepared.columns(), reference.columns );
            EXPECT_EQ( prepared.rows(), reference.rows );
            EXPECT_EQ( hashOf( prepared.pixels() ), reference.hash );
        }
    }

    TEST( GemmaImagePreparationTests, ThePositionsOfAPrompt_AreKnownFromTheSizeAlone )
    {
        for ( const Reference& reference : kReferences )
        {
            const auto grid = Mila::Dnn::Gemma::imageGrid( reference.width, reference.height );
            EXPECT_EQ( grid.tokens(), reference.columns * reference.rows );
            EXPECT_LE( grid.tokens(), Mila::Dnn::Gemma::kMaximumImageTokens );
        }

        EXPECT_THROW( (void)Mila::Dnn::Gemma::imageGrid( 0, 5 ), std::invalid_argument );
    }
}
