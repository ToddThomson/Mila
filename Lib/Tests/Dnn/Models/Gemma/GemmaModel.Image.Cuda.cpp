/**
 * @file GemmaModel.Image.Cuda.cpp
 * @brief A picture in Gemma 4 12B's prompt: against HuggingFace's run on the same weights, and what a tiny network must
 *        hold whatever its weights are.
 *
 * Gemma4Modality.md 6. The real model needs its weights, its image weights and the capture, so those tests never run in CI:
 *     python Gemma/gemma_4_BF16/hf_gemma4_12b_image_prompt_reference.py \
 *         --output <repo>/Data/Models/Gemma/gemma4_12b_it_q4_0_image_prompt_reference.safetensors
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

import Mila;

#include "Common/TinyDecodeNetworks.h"
#include "Gemma12bReference.h"

namespace Mila::Tests::Dnn::Models::Gemma12b
{
    using namespace Mila::Deployment;

    namespace
    {
        using GemmaBf16 = GemmaModel<DeviceType::Cuda, TensorDataType::BF16>;
        using TinyGemma = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16,
            Quant::Weight::NoWeightQuant, GemmaBf16::GemmaSlidingKvPolicy>;

        constexpr dim_t kTinyContext = 256;
        constexpr dim_t kTinyChunk = 64;
        constexpr dim_t kTinyMaxPatches = 24;

        GemmaImageEmbedderConfig tinyImageConfig()
        {
            return GemmaImageEmbedderConfig().withPatchSize( 4 ).withEmbeddingDim( 64 ).withPositionCount( 16 )
                .withModelDim( Common::tinyGemmaConfig( kTinyContext ).getModelDim() ).withMaxPatches( kTinyMaxPatches );
        }

        PreparedImage tinyImage( dim_t columns, dim_t rows, int seed )
        {
            std::vector<std::uint8_t> pixels( static_cast<std::size_t>( columns * rows * tinyImageConfig().getPatchDim() ) );

            for ( std::size_t i = 0; i < pixels.size(); ++i )
                pixels[ i ] = static_cast<std::uint8_t>( ( i * static_cast<std::size_t>( 37 + 2 * seed ) + i / 48 * 11 ) % 256 );

            return PreparedImage( columns, rows, std::move( pixels ) );
        }

        std::unique_ptr<TinyGemma> buildTinyGemma( dim_t chunk, bool with_images = true )
        {
            auto& generator = Core::RandomGenerator::getInstance();
            const unsigned int previous = generator.getSeed();
            generator.setSeed( Common::kTinyDecodeSeed );

            auto network = std::make_unique<TinyGemma>( "tiny", Common::tinyGemmaConfig( kTinyContext ), Device::Cuda( 0 ) );

            if ( with_images )
                network->addImageEmbedder( tinyImageConfig() );

            network->build( BuildContext( shape_t{ 1, kTinyContext }, RuntimeMode::Inference, true ).withPrefillSize( chunk ) );
            network->synchronize();
            generator.setSeed( previous );

            return network;
        }

        std::vector<std::int32_t> tinyTokens( dim_t count )
        {
            std::vector<std::int32_t> tokens( static_cast<std::size_t>( count ) );

            for ( std::size_t i = 0; i < tokens.size(); ++i )
                tokens[ i ] = static_cast<std::int32_t>( ( 7 + 31 * i ) % Common::kTinyVocabulary );

            return tokens;
        }

        double relativeL2( const std::vector<float>& got, const std::vector<float>& want )
        {
            double difference = 0.0;
            double reference = 0.0;

            for ( std::size_t i = 0; i < want.size(); ++i )
            {
                difference += ( static_cast<double>( got[ i ] ) - want[ i ] ) * ( static_cast<double>( got[ i ] ) - want[ i ] );
                reference += static_cast<double>( want[ i ] ) * want[ i ];
            }

            return std::sqrt( difference / reference );
        }

        std::vector<float> prefillLogits( TinyGemma& network, const std::vector<std::int32_t>& tokens, dim_t start,
            std::span<const PlacedImage> images )
        {
            return Measurement::hostLogits( network,
                network.prefillWithImages( Measurement::deviceTokens( network, tokens ), start, images ) );
        }

        fs::path imageWeightsPath()
        {
            return weightsPath().parent_path() / "gemma4_12b_it_qat_image_bf16.safetensors";
        }

        fs::path imageReferencePath()
        {
            return weightsPath().parent_path() / "gemma4_12b_it_q4_0_image_prompt_reference.safetensors";
        }

        PreparedImage referenceImage()
        {
            const auto grid = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "grid" );

            return PreparedImage( grid[ 0 ], grid[ 1 ],
                HuggingFaceReference::valuesIn<std::uint8_t>( imageReferencePath(), "pixels" ) );
        }

        std::vector<std::int32_t> replyTo( GemmaBf16& model, const std::vector<std::int32_t>& prompt,
            std::span<const PreparedImage> images, int tokens, dim_t* reused = nullptr )
        {
            GenerateParams params;
            params.max_new_tokens = tokens;
            params.sampling.temperature = 0.0f;
            params.sampling.top_k = 0;
            params.images = images;

            std::vector<std::int32_t> reply;
            const GenerateResult result = model.generate( prompt, [&]( std::int32_t token ) { reply.push_back( token ); }, params );

            if ( reused != nullptr )
                *reused = result.reused_prompt_tokens;

            return reply;
        }
    }

    class GemmaImageCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if ( getDeviceCount( DeviceType::Cuda ) == 0 )
            {
                GTEST_SKIP() << "Needs a CUDA device";
            }
        }
    };

    TEST_F( GemmaImageCudaTests, PricedAsBuilt )
    {
        const BuildContext context = BuildContext( shape_t{ 1, kTinyContext }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) )
            .withPrefillSize( kTinyChunk );

        TinyGemma network( "tiny", Common::tinyGemmaConfig( kTinyContext ), Device::Cuda( 0 ) );
        const MemoryStats without = network.getRequiredMemory( context );
        EXPECT_EQ( network.shortestPrefillChunk(), 0 );

        network.addImageEmbedder( tinyImageConfig() );
        const MemoryStats priced = network.getRequiredMemory( context );
        EXPECT_EQ( network.shortestPrefillChunk(), kTinyMaxPatches );

        network.build( context );
        const MemoryStats built = network.getMemoryStats();

        EXPECT_EQ( priced.device_parameter_bytes, built.device_parameter_bytes );
        EXPECT_EQ( priced.device_state_bytes, built.device_state_bytes );
        EXPECT_EQ( priced.device_scratch_bytes, built.device_scratch_bytes );
        EXPECT_GT( priced.totalDeviceBytes(), without.totalDeviceBytes() );
    }

    // Every image shows in the logits after it, and a text prompt reads as it does without an embedder.
    TEST_F( GemmaImageCudaTests, ThePictureDecidesTheLogits )
    {
        auto network = buildTinyGemma( kTinyChunk );
        const auto tokens = tinyTokens( 90 );
        const std::vector images{ PlacedImage{ 5, tinyImage( 4, 3, 1 ) }, PlacedImage{ 40, tinyImage( 6, 4, 2 ) } };

        const auto first = prefillLogits( *network, tokens, 0, images );
        EXPECT_EQ( prefillLogits( *network, tokens, 0, images ), first ) << "the same prompt twice";

        auto changed = images;
        changed[ 0 ].image = tinyImage( 4, 3, 5 );
        EXPECT_NE( prefillLogits( *network, tokens, 0, changed ), first );

        changed = images;
        changed[ 1 ].image = tinyImage( 4, 6, 2 );
        EXPECT_NE( prefillLogits( *network, tokens, 0, changed ), first ) << "the same patches in another grid";

        // The tokens an image takes are not read.
        auto other_tokens = tokens;
        std::fill_n( other_tokens.begin() + 5, 12, 3 );
        EXPECT_EQ( prefillLogits( *network, other_tokens, 0, images ), first );

        const auto text = prefillLogits( *network, tokens, 0, {} );
        auto plain = buildTinyGemma( kTinyChunk, false );
        EXPECT_NE( text, first );
        EXPECT_EQ( Measurement::hostLogits( *plain, plain->prefill( Measurement::deviceTokens( *plain, tokens ) ) ), text )
            << "bounds or soft tokens of the prompt before are left behind";
    }

    // A chunk of 48 would cut the image at [40, 64); the pieces it is prefilled in change only the rounding.
    TEST_F( GemmaImageCudaTests, TheChunksDoNotShowInTheLogits )
    {
        const auto tokens = tinyTokens( 90 );
        const std::vector images{ PlacedImage{ 5, tinyImage( 4, 3, 1 ) }, PlacedImage{ 40, tinyImage( 6, 4, 2 ) } };

        auto whole = buildTinyGemma( 96 );
        const auto text = prefillLogits( *whole, tokens, 0, {} );
        const auto reference = prefillLogits( *whole, tokens, 0, images );
        const double without_images = relativeL2( text, reference );

        auto pieces = buildTinyGemma( 48 );
        const double in_pieces = relativeL2( prefillLogits( *pieces, tokens, 0, images ), reference );

        // From the end of the first image, its rows and those before it in the caches.
        ASSERT_TRUE( whole->rewindKvCache( 17 ) );
        const double resumed = relativeL2( prefillLogits( *whole, tokens, 17, images ), reference );

        std::cout << std::format( "relative L2 to one chunk: in pieces {:.3e}, resumed {:.3e}; without the images {:.3e}\n",
            in_pieces, resumed, without_images );

        EXPECT_LT( in_pieces, 0.1 * without_images );
        EXPECT_LT( resumed, 0.1 * without_images );
    }

    TEST_F( GemmaImageCudaTests, RefusesWhatItCannotRead )
    {
        const auto tokens = tinyTokens( 60 );
        const std::vector images{ PlacedImage{ 5, tinyImage( 4, 3, 1 ) } };

        auto plain = buildTinyGemma( kTinyChunk, false );
        EXPECT_THROW( prefillLogits( *plain, tokens, 0, images ), std::logic_error ) << "no embedder";

        auto network = buildTinyGemma( kTinyChunk );
        const auto reference = prefillLogits( *network, tokens, 0, {} );

        EXPECT_THROW( prefillLogits( *network, tokens, 8, images ), std::invalid_argument ) << "starts inside the image";
        EXPECT_THROW( prefillLogits( *network, tokens, 0, std::vector{ PlacedImage{ 5, tinyImage( 7, 4, 1 ) } } ),
            std::invalid_argument ) << "more patches than the build holds";
        EXPECT_EQ( prefillLogits( *network, tokens, 0, {} ), reference ) << "a refusal leaves no bounds";

        TinyGemma unbuilt( "tiny", Common::tinyGemmaConfig( kTinyContext ), Device::Cuda( 0 ) );
        EXPECT_THROW( unbuilt.addImageEmbedder( tinyImageConfig().withModelDim( 8 ) ), std::invalid_argument );
        EXPECT_THROW( unbuilt.addImageEmbedder( tinyImageConfig().withMaxPatches( unbuilt.getConfig().getWindow() + 1 ) ),
            std::invalid_argument );
    }

    class GemmaImageHuggingFaceCudaTests : public GemmaImageCudaTests
    {
    protected:
        void SetUp() override
        {
            GemmaImageCudaTests::SetUp();

            if ( !IsSkipped() && !( fs::exists( weightsPath() ) && fs::exists( imageWeightsPath() ) && fs::exists( imageReferencePath() ) ) )
            {
                GTEST_SKIP() << "Needs the Gemma 4 12B Q4_0 weights, its image weights and the picture prompt's capture in "
                    << weightsPath().parent_path().string();
            }
        }
    };

    // Mila's logits along HuggingFace's reply, held to HuggingFace's own BF16 distance from its FP32. Causal attention
    // over the picture is 17 times that distance, so the bound tells the masks apart.
    TEST_F( GemmaImageHuggingFaceCudaTests, LogitsAlongTheReply )
    {
        using Reference = Network<DeviceType::Cuda, TensorDataType::BF16>;

        const PreparedImage image = referenceImage();
        const auto reply = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "reply" );

        Serialization::WeightsReader reader( weightsPath() );
        Serialization::WeightsReader image_reader( imageWeightsPath() );
        const GemmaConfig config = capturedConfig<DeviceType::Cuda, TensorDataType::BF16>();
        const std::int64_t vocabulary = config.getVocabSize();

        Reference network( "gemma", config, Device::Cuda( 0 ) );
        network.addImageEmbedder( GemmaImageEmbedderConfig::fromMetadata( image_reader.getWeightsMetadata() ) );
        network.build( BuildContext( shape_t{ 1, kContext }, RuntimeMode::Inference, false ).withPrefillSize( 1024 ) );
        network.loadParameters( reader );
        network.loadImageParameters( image_reader );

        for ( const std::string name : { "chat", "across" } )
        {
            SCOPED_TRACE( name );

            const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), name + ".prompt" );
            const auto fp32 = HuggingFaceReference::valuesIn<float>( imageReferencePath(), name + ".fp32.logits" );
            const auto bf16 = HuggingFaceReference::valuesIn<float>( imageReferencePath(), name + ".bf16.logits" );
            const auto placed = placeImages( prompt, 258880, std::vector{ image } );

            std::vector<float> actual = Measurement::hostLogits( network,
                network.prefillWithImages( Measurement::deviceTokens( network, prompt ), 0, placed ) );

            for ( std::size_t step = 1; step < reply.size(); ++step )
            {
                const auto logits = Measurement::hostLogits( network, network.decode(
                    Measurement::deviceTokens( network, { reply[ step - 1 ] } ), static_cast<dim_t>( prompt.size() + step - 1 ) ) );
                actual.insert( actual.end(), logits.begin(), logits.end() );
            }

            const LogitsResult result = HuggingFaceReference::compareSteps( "picture " + name, actual, fp32, bf16, vocabulary );
            const double reference_mean = HuggingFaceReference::compareSteps( "HF BF16 " + name, bf16, fp32, bf16, vocabulary ).mean_relative_l2;

            EXPECT_EQ( result.non_finite, 0 );
            EXPECT_TRUE( result.argmax_disagreements.empty() );
            EXPECT_LE( result.mean_relative_l2, 2.0 * reference_mean );
        }
    }

    // The model as an application loads it: planned with its image weights, and asked about the picture.
    TEST_F( GemmaImageHuggingFaceCudaTests, RepliesAsHuggingFaceAndReusesOnlyTheSamePicture )
    {
        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );
        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "reply" );
        const PreparedImage image = referenceImage();
        const std::vector images{ image };

        // The end of the turn stops a generation and is not given.
        std::erase( expected, 106 );

        Request request;
        request.withContextLength( kContext ).withWeightQuantization( WeightQuantization::Q4_0 )
            .withAllowedDevices( Device::Cuda( 0 ) );

        auto text_only = GemmaBf16::planDeployment( weightsPath(), request );
        auto with_images = GemmaBf16::planDeployment( weightsPath(), request.withImageWeights( imageWeightsPath() ) );

        ASSERT_TRUE( text_only && with_images );
        std::cout << std::format( "the image weights add {:.1f} MiB to the plan\n",
            ( static_cast<double>( with_images->best().footprint().totalDeviceBytes() )
                - static_cast<double>( text_only->best().footprint().totalDeviceBytes() ) ) / ( 1024.0 * 1024.0 ) );
        EXPECT_GE( with_images->best().prefillChunkRows(), 280 );

        auto model = GemmaBf16::load( weightsPath(), with_images->best() );

        dim_t reused = -1;
        const auto reply = replyTo( *model, prompt, images, 40, &reused );
        EXPECT_EQ( reply, expected );
        EXPECT_EQ( reused, 0 );

        // The same picture again, from pixels of its own: everything but the last token is in the caches.
        const std::vector same{ PreparedImage( image.columns(), image.rows(), { image.pixels().begin(), image.pixels().end() } ) };
        EXPECT_EQ( replyTo( *model, prompt, same, 40, &reused ), expected );
        EXPECT_EQ( reused, static_cast<dim_t>( prompt.size() ) - 1 );

        // Another picture under the same tokens: nothing from its first token on.
        const std::vector black{ PreparedImage( image.columns(), image.rows(), std::vector<std::uint8_t>( image.pixels().size(), 0 ) ) };
        const auto of_black = replyTo( *model, prompt, black, 40, &reused );
        EXPECT_NE( of_black, expected );
        EXPECT_EQ( reused, placeImages( prompt, 258880, images ).front().position );

        // The conversation about the black picture set aside, the other's asked in between, then restored: each state
        // brings back the picture its caches hold.
        ModelState aside;
        model->saveState( aside );
        EXPECT_EQ( replyTo( *model, prompt, images, 40, &reused ), expected );
        model->restoreState( aside );
        EXPECT_EQ( replyTo( *model, prompt, black, 40, &reused ), of_black );
        EXPECT_EQ( reused, static_cast<dim_t>( prompt.size() ) - 1 );
        model->saveState( aside );
        model->restoreState( aside );
        EXPECT_EQ( replyTo( *model, prompt, images, 40, &reused ), expected );
        EXPECT_EQ( reused, placeImages( prompt, 258880, images ).front().position );

        // Image tokens with no image are refused, and the next prompt is read whole.
        EXPECT_THROW( ( void )replyTo( *model, prompt, {}, 4 ), std::invalid_argument ) << "image tokens and no image";
        EXPECT_EQ( replyTo( *model, prompt, images, 40, &reused ), expected ) << "after a refusal";
        EXPECT_EQ( reused, 0 );
    }

    // The picture as an application gives it, a file: opened, decoded, resized and asked about, against HuggingFace's
    // processor and reply for the same file (hf_gemma4_12b_image_prompt_reference.py --whole).
    TEST_F( GemmaImageHuggingFaceCudaTests, AFilesReplyIsHuggingFaces )
    {
#ifndef _WIN32
        GTEST_SKIP() << "This system decodes no pictures yet.";
#endif
        const fs::path reference = weightsPath().parent_path() / "gemma4_12b_it_q4_0_whole_picture_reference.safetensors";
        const fs::path file = weightsPath().parent_path().parent_path().parent_path().parent_path() / "Apps" / "Assistant" / "Ui" / "mock" / "harbour-at-dusk.png";

        if ( !fs::exists( reference ) )
        {
            GTEST_SKIP() << "Needs " << reference.string();
        }

        const PreparedImage image = Mila::Dnn::Gemma::prepareImage( Mila::Agents::decodeImage( Mila::Agents::openImage( file ) ) );
        const auto grid = HuggingFaceReference::valuesIn<std::int32_t>( reference, "grid" );
        const auto pixels = HuggingFaceReference::valuesIn<std::uint8_t>( reference, "pixels" );

        ASSERT_EQ( image.columns(), grid[ 0 ] );
        ASSERT_EQ( image.rows(), grid[ 1 ] );
        EXPECT_TRUE( std::ranges::equal( image.pixels(), pixels ) ) << "a pixel differs from HuggingFace's resize";

        Request request;
        request.withContextLength( kContext ).withWeightQuantization( WeightQuantization::Q4_0 )
            .withAllowedDevices( Device::Cuda( 0 ) ).withImageWeights( imageWeightsPath() );
        auto planned = GemmaBf16::planDeployment( weightsPath(), request );
        ASSERT_TRUE( planned );
        auto model = GemmaBf16::load( weightsPath(), planned->best() );

        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( reference, "reply" );
        std::erase( expected, 106 );
        EXPECT_EQ( replyTo( *model, HuggingFaceReference::valuesIn<std::int32_t>( reference, "chat.prompt" ), std::vector{ image }, 40 ), expected );
    }

    TEST_F( GemmaImageHuggingFaceCudaTests, AModelLoadedForTextRefusesAPicture )
    {
        GemmaModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );
        auto model = GemmaBf16::load( weightsPath(), config, Device::Cuda( 0 ) );

        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );

        EXPECT_THROW( ( void )replyTo( *model, prompt, std::vector{ referenceImage() }, 4 ), std::invalid_argument );
    }
}
