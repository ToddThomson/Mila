/**
 * @file GemmaModel.Image.Cuda.cpp
 * @brief A picture in Gemma 4 12B's and 26B-A4B's prompts: against HuggingFace's runs on the same weights, and what a tiny
 *        network must hold whatever its weights are.
 *
 * Gemma4Modality.md 6. A real model needs its weights, its image weights and the capture, so those tests never run in CI:
 *     python Gemma/gemma_4_BF16/hf_gemma4_12b_image_prompt_reference.py \
 *         --output <repo>/Data/Models/Gemma/gemma4_12b_it_q4_0_image_prompt_reference.safetensors
 *     python Gemma/gemma_4_26b_moe/hf_gemma4_26b_image_prompt_reference.py \
 *         --output <repo>/Data/Models/Gemma/gemma4_26b_a4b_it_q4_0_image_prompt_reference.safetensors
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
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
    using namespace Mila::Distribution;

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

        /// The 26B-A4B's package, its image weights and the capture of its picture prompt.
        fs::path weights26BPath()
        {
            return fs::path( TEST_DATA_DIR ) / "Hub" / "gemma-4-26b-a4b-it-q4_0" / "gemma4_26b_a4b_it_q4_0.safetensors";
        }

        fs::path imageWeights26BPath()
        {
            return weightsPath().parent_path() / "gemma4_26b_a4b_it_qat_image_bf16.safetensors";
        }

        fs::path imageReference26BPath()
        {
            return weightsPath().parent_path() / "gemma4_26b_a4b_it_q4_0_image_prompt_reference.safetensors";
        }

        PreparedImage referenceImage( const fs::path& reference = imageReferencePath() )
        {
            const auto grid = HuggingFaceReference::valuesIn<std::int32_t>( reference, "grid" );

            return PreparedImage( grid[ 0 ], grid[ 1 ], HuggingFaceReference::valuesIn<std::uint8_t>( reference, "pixels" ) );
        }

        /// Mila's logits at the end of a prompt with its picture, then at each token of the reply given to it, one after another.
        template<typename TNetwork>
        std::vector<float> logitsAlong( TNetwork& network, const std::vector<std::int32_t>& prompt, const PreparedImage& image,
            const std::vector<std::int32_t>& reply )
        {
            const auto placed = placeImages( prompt, 258880, std::vector{ image } );
            std::vector<float> actual = Measurement::hostLogits( network,
                network.prefillWithImages( Measurement::deviceTokens( network, prompt ), 0, placed ) );

            for ( std::size_t step = 1; step < reply.size(); ++step )
            {
                const auto logits = Measurement::hostLogits( network, network.decode(
                    Measurement::deviceTokens( network, { reply[ step - 1 ] } ), static_cast<dim_t>( prompt.size() + step - 1 ) ) );
                actual.insert( actual.end(), logits.begin(), logits.end() );
            }

            return actual;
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

    // The same terms for the vision tower, which the network takes in place of an embedder.
    TEST_F( GemmaImageCudaTests, AVisionTowerIsPricedAsBuilt )
    {
        const BuildContext context = BuildContext( shape_t{ 1, kTinyContext }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( Device::Cuda( 0 ) ) )
            .withPrefillSize( kTinyChunk );
        const auto tower = GemmaVisionTowerConfig().withPatchSize( 4 ).withAttention( 72, 1 ).withHiddenDimension( 96 )
            .withNumLayers( 2 ).withPositionCount( 24 ).withModelDim( tinyImageConfig().getModelDim() ).withMaxTokens( kTinyMaxPatches );

        for ( const ImageWeightsPlacement placement : { ImageWeightsPlacement::Device, ImageWeightsPlacement::Host } )
        {
            SCOPED_TRACE( imageWeightsPlacementName( placement ) );

            TinyGemma network( "tiny", Common::tinyGemmaConfig( kTinyContext ), Device::Cuda( 0 ) );
            EXPECT_THROW( network.addVisionTower( GemmaVisionTowerConfig( tower ).withModelDim( 8 ) ), std::invalid_argument );

            network.addVisionTower( tower, placement );
            EXPECT_THROW( network.addImageEmbedder( tinyImageConfig() ), std::logic_error ) << "one of the two";
            EXPECT_EQ( network.shortestPrefillChunk(), kTinyMaxPatches );
            EXPECT_EQ( network.hostImageBlocks( context ).empty(), placement == ImageWeightsPlacement::Device );

            const MemoryStats priced = network.getRequiredMemory( context );
            network.build( context );
            const MemoryStats built = network.getMemoryStats();

            EXPECT_EQ( priced.device_parameter_bytes, built.device_parameter_bytes );
            EXPECT_EQ( priced.device_state_bytes, built.device_state_bytes );
            EXPECT_EQ( priced.device_scratch_bytes, built.device_scratch_bytes );
            EXPECT_EQ( priced.host_state_bytes, built.host_state_bytes );
        }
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
            const std::vector<float> actual = logitsAlong( network, prompt, image, reply );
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

        EXPECT_EQ( with_images->best().largestImageTokens(), Mila::Dnn::Gemma::kMaximumImageTokens );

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

    // The 12B's image embedder is a few megabytes with no tower to wait in host memory.
    TEST_F( GemmaImageHuggingFaceCudaTests, AnEmbeddersWeightsAreNotKeptInHostMemory )
    {
        const Request request = Request().withContextLength( kContext ).withWeightQuantization( WeightQuantization::Q4_0 )
            .withAllowedDevices( Device::Cuda( 0 ) ).withImageWeights( imageWeightsPath() );

        const auto planned = GemmaBf16::planDeployment( weightsPath(), request );
        ASSERT_TRUE( planned ) << planned.error().toString();
        EXPECT_EQ( planned->best().imageWeightsPlacement(), ImageWeightsPlacement::Device );
        EXPECT_TRUE( planned->best().pinnedHostBlocks().empty() );

        EXPECT_THROW( ( void )GemmaBf16::planDeployment( weightsPath(), Request( request ).withImageWeightsPlacement( ImageWeightsPlacement::Host ) ),
            std::invalid_argument );
    }

    TEST_F( GemmaImageHuggingFaceCudaTests, AModelLoadedForTextRefusesAPicture )
    {
        GemmaModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );
        auto model = GemmaBf16::load( weightsPath(), config, Device::Cuda( 0 ) );

        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );

        EXPECT_THROW( ( void )replyTo( *model, prompt, std::vector{ referenceImage() }, 4 ), std::invalid_argument );
    }

    // The 26B-A4B, whose picture goes through its vision tower.
    class GemmaVisionTowerHuggingFaceCudaTests : public GemmaImageCudaTests
    {
    protected:
        void SetUp() override
        {
            GemmaImageCudaTests::SetUp();

            if ( !IsSkipped() && !( fs::exists( weights26BPath() ) && fs::exists( imageWeights26BPath() ) && fs::exists( imageReference26BPath() ) ) )
            {
                GTEST_SKIP() << "Needs the Gemma 4 26B-A4B package, its image weights and the picture prompt's capture";
            }

            constexpr std::size_t kNeeded = std::size_t( 15 ) << 30;

            if ( !IsSkipped() && DeviceRegistry::instance().getDevice( Device::Cuda( 0 ) )->getMemoryInfo().total_bytes < kNeeded )
            {
                GTEST_SKIP() << "The model whole needs a 16 GB card";
            }
        }

        /// The deployment the library chooses for an application on this card, with its draft model where there is room.
        static ChosenDeployment choose( Request request )
        {
            const SpeculativeDecode draft{ weights26BPath().parent_path() / "gemma4_26b_a4b_it_qat_drafter_int6_head.safetensors", 2 };

            return chooseDeployment( request.withAllowedDevices( Device::Cuda( 0 ) ),
                []( const Request& asked ) { return GemmaBf16::planDeployment( weights26BPath(), asked ); }, {}, draft );
        }

        static std::string describe( const Plan& plan )
        {
            return std::format( "context {}, chunk {}, {} cache, {}, {}, {} MiB pinned", plan.contextLength(), plan.prefillChunkRows(),
                plan.kvCacheCompression() == KvCacheCompression::FP8 ? "FP8" : "uncompressed",
                plan.speculativeDecode() ? "draft model" : "no draft model",
                plan.imageWeights() ? std::format( "image weights in {}", imageWeightsPlacementName( plan.imageWeightsPlacement() ) ) : "no image weights",
                plan.pinnedHostBytes() >> 20 );
        }
    };

    // Held as the 12B's is: to twice HuggingFace's own BF16 distance from its FP32, and to its choice of every token.
    TEST_F( GemmaVisionTowerHuggingFaceCudaTests, LogitsAlongTheReply_26B )
    {
        using Routed = GemmaTransformer<DeviceType::Cuda, TensorDataType::BF16, PerGroupInt4<32>, GemmaBf16::GemmaSlidingKvPolicy,
            GemmaFeedForward::Routed>;

        const fs::path capture = imageReference26BPath();
        const auto reply = HuggingFaceReference::valuesIn<std::int32_t>( capture, "reply" );
        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( capture, "chat.prompt" );
        const auto fp32 = HuggingFaceReference::valuesIn<float>( capture, "chat.fp32.logits" );
        const auto bf16 = HuggingFaceReference::valuesIn<float>( capture, "chat.bf16.logits" );

        Serialization::WeightsReader reader( weights26BPath() );
        Serialization::WeightsReader image_reader( imageWeights26BPath() );
        const GemmaConfig config = capturedConfig<DeviceType::Cuda, TensorDataType::BF16>( weights26BPath() );

        Routed network( "gemma", config, Device::Cuda( 0 ) );
        network.addVisionTower( GemmaVisionTowerConfig::fromMetadata( image_reader.getWeightsMetadata() ) );
        network.build( BuildContext( shape_t{ 1, 1024 }, RuntimeMode::Inference, false ).withPrefillSize( 512 ) );
        network.loadParameters( reader );
        network.loadImageParameters( image_reader );

        const std::vector<float> actual = logitsAlong( network, prompt, referenceImage( capture ), reply );
        const LogitsResult result = HuggingFaceReference::compareSteps( "26B picture", actual, fp32, bf16, config.getVocabSize() );
        const double reference_mean =
            HuggingFaceReference::compareSteps( "26B HF BF16", bf16, fp32, bf16, config.getVocabSize() ).mean_relative_l2;

        EXPECT_EQ( result.non_finite, 0 );
        EXPECT_TRUE( result.argmax_disagreements.empty() );
        EXPECT_LE( result.mean_relative_l2, 2.0 * reference_mean );
    }

    // As an application loads it: planned with its image weights, whose metadata says they are a tower's.
    TEST_F( GemmaVisionTowerHuggingFaceCudaTests, RepliesAsHuggingFace_26B )
    {
        const fs::path capture = imageReference26BPath();
        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( capture, "chat.prompt" );
        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( capture, "reply" );

        // The end of the turn stops a generation and is not given.
        std::erase( expected, 106 );

        // Planned as the library chooses, which on a 16 GB card keeps the tower in host memory.
        const ChosenDeployment chosen = choose( Request().withImageWeights( imageWeights26BPath() ) );
        ASSERT_TRUE( chosen.plan.has_value() ) << chosen.account;
        std::cout << describe( *chosen.plan ) << "\n";

        EXPECT_GE( chosen.plan->contextLength(), kAgenticContextLength );
        EXPECT_EQ( chosen.plan->largestImageTokens(), Mila::Dnn::Gemma::kMaximumImageTokens );

        auto model = GemmaBf16::load( weights26BPath(), *chosen.plan );

        EXPECT_TRUE( model->readsImages() );

        const auto reply = replyTo( *model, prompt, std::vector{ referenceImage( capture ) }, 40 );
        const auto [ours, theirs] = std::ranges::mismatch( reply, expected );

        // HuggingFace's reply, up to a token its own BF16 run also chooses otherwise: there the two are nearly tied, and
        // what follows is another sentence.
        if ( ours != reply.end() || theirs != expected.end() )
        {
            const auto bf16 = HuggingFaceReference::valuesIn<float>( capture, "chat.bf16.logits" );
            const auto vocabulary = static_cast<std::ptrdiff_t>( bf16.size() / ( expected.size() + 1 ) );
            const std::ptrdiff_t step = ours - reply.begin();
            const auto row = bf16.begin() + step * vocabulary;

            ASSERT_NE( ours, reply.end() ) << "the reply ends early";
            std::cout << std::format( "the reply leaves HuggingFace's FP32 one at token {} of {}\n", step, expected.size() );
            EXPECT_EQ( *ours, std::max_element( row, row + vocabulary ) - row ) << "at token " << step;
        }
    }

    // MilaTests --gtest_also_run_disabled_tests --gtest_filter=*FirstToken_26B
    // Reports only: a picture and a question to the first token, and text of the same length, nothing reused. Gemma4Modality.md 4.2.
    TEST_F( GemmaVisionTowerHuggingFaceCudaTests, DISABLED_FirstToken_26B )
    {
        constexpr int kRuns = 7;

        const fs::path capture = imageReference26BPath();
        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( capture, "chat.prompt" );
        const PreparedImage image = referenceImage( capture );

        for ( const ImageWeightsPlacement placement : { ImageWeightsPlacement::Device, ImageWeightsPlacement::Host } )
        {
            // With the tower on the device, a 16 GB card has room for little more than the picture and its question.
            const auto planned = GemmaBf16::planDeployment( weights26BPath(), Request().withContextLength( 512 )
                .withWeightQuantization( WeightQuantization::Q4_0 ).withAllowedDevices( Device::Cuda( 0 ) )
                .withImageWeights( imageWeights26BPath() ).withImageWeightsPlacement( placement ) );

            if ( !planned )
            {
                std::cout << imageWeightsPlacementName( placement ) << ": " << planned.error().toString() << "\n";
                continue;
            }

            auto model = GemmaBf16::load( weights26BPath(), planned->best() );
            std::vector<double> with_picture;
            std::vector<double> text;

            for ( int run = 0; run <= kRuns; ++run )
            {
                // Another first pixel and another first word each run, so that no run finds the one before it in the caches.
                std::vector<std::uint8_t> pixels( image.pixels().begin(), image.pixels().end() );
                pixels.front() = static_cast<std::uint8_t>( run );
                auto words = prompt;
                std::ranges::replace( words, 258880, 236776 );
                words[ 1 ] = 1000 + run;

                const auto time = [&]( const std::vector<std::int32_t>& tokens, std::span<const PreparedImage> images )
                    {
                        dim_t reused = 0;
                        const auto start = std::chrono::steady_clock::now();
                        ( void )replyTo( *model, tokens, images, 1, &reused );
                        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
                        EXPECT_LE( reused, 6 );

                        return elapsed.count();
                    };

                const double picture_ms = time( prompt, std::vector{ PreparedImage( image.columns(), image.rows(), std::move( pixels ) ) } );
                const double text_ms = time( words, {} );

                // The first run makes what the later ones reuse.
                if ( run > 0 )
                {
                    with_picture.push_back( picture_ms );
                    text.push_back( text_ms );
                }
            }

            std::ranges::sort( with_picture );
            std::ranges::sort( text );
            std::cout << std::format( "image weights in {}: {} tokens to the first token, medians of {}: a {} x {} picture and a question {:.1f} ms, "
                "text {:.1f} ms\n", imageWeightsPlacementName( placement ), prompt.size(), kRuns, image.columns(), image.rows(),
                with_picture[ kRuns / 2 ], text[ kRuns / 2 ] );
        }
    }

    // Deployment.md 2.2: planned ready for pictures, the model writes text as it does planned for text alone, before it has read
    // a picture and after.
    TEST_F( GemmaVisionTowerHuggingFaceCudaTests, TextIsWrittenAsWithoutTheTower_26B )
    {
        const fs::path capture = imageReference26BPath();
        const auto question = HuggingFaceReference::valuesIn<std::int32_t>( capture, "chat.prompt" );

        // Text of the picture's own prompt, long enough to be read in chunks.
        std::vector<std::int32_t> words = question;
        std::ranges::replace( words, 258880, 236776 );
        std::vector<std::int32_t> prompt = words;

        while ( prompt.size() < 1500 )
            prompt.insert( prompt.end(), words.begin() + 1, words.end() );

        const ChosenDeployment text_only = choose( Request() );
        const ChosenDeployment with_images = choose( Request().withImageWeights( imageWeights26BPath() ) );
        ASSERT_TRUE( text_only.plan.has_value() ) << text_only.account;
        ASSERT_TRUE( with_images.plan.has_value() ) << with_images.account;
        std::cout << "for text alone: " << describe( *text_only.plan ) << "\nwith pictures: " << describe( *with_images.plan ) << "\n";

        ASSERT_EQ( with_images.plan->prefillChunkRows(), text_only.plan->prefillChunkRows() );
        EXPECT_EQ( with_images.plan->contextLength(), text_only.plan->contextLength() );
        EXPECT_EQ( with_images.plan->kvCacheCompression(), text_only.plan->kvCacheCompression() );
        EXPECT_EQ( with_images.plan->speculativeDecode().has_value(), text_only.plan->speculativeDecode().has_value() );

        std::vector<std::int32_t> alone;

        {
            auto model = GemmaBf16::load( weights26BPath(), *text_only.plan );
            alone = replyTo( *model, prompt, {}, 96 );
        }

        auto model = GemmaBf16::load( weights26BPath(), *with_images.plan );
        EXPECT_EQ( replyTo( *model, prompt, {}, 96 ), alone );
        EXPECT_FALSE( replyTo( *model, question, std::vector{ referenceImage( capture ) }, 8 ).empty() );
        EXPECT_EQ( replyTo( *model, prompt, {}, 96 ), alone ) << "after a picture";
    }

    // Deployment.md 2.2: before it is installed, the package in Data/Hub is planned from its files' headers alone as it is
    // from the files, its pictures among them.
    TEST_F( GemmaVisionTowerHuggingFaceCudaTests, APublishedPackageIsPlannedWithItsPictures_26B )
    {
        const LocalDirectoryHub hub( weights26BPath().parent_path().parent_path() );
        const auto published = PublishedModel::list( hub, "mila-llm" );
        const auto model = std::ranges::find( published, "gemma-4-26b-a4b-it-q4_0", &PublishedModel::name );
        ASSERT_NE( model, published.end() );
        ASSERT_TRUE( model->manifest().has_value() );

        if ( model->manifest()->file( kImageRole ) == nullptr )
            GTEST_SKIP() << "The package carries no image weights.";

        const fs::path store = fs::path( ::testing::TempDir() ) / "mila-published-pictures-26b";
        fs::remove_all( store );

        // The whole device, so that both plans are made against the same memory.
        const Request asked = Request().withAllowedDevices( Device::Cuda( 0 ) ).withWholeDeviceMemory()
            .withKvCacheCompression( KvCacheCompression::FP8 );
        const auto from_headers = ModelHandle::planFor( *model, asked, hub, ModelStore( store ) );
        const auto from_files = GemmaBf16::planDeployment( weights26BPath(), Request( asked ).withImageWeights( imageWeights26BPath() ) );
        ASSERT_TRUE( from_headers && from_files );

        EXPECT_EQ( from_headers->best().largestImageTokens(), Mila::Dnn::Gemma::kMaximumImageTokens );
        EXPECT_EQ( from_headers->best().imageWeightsPlacement(), from_files->best().imageWeightsPlacement() );
        EXPECT_EQ( from_headers->best().contextLength(), from_files->best().contextLength() );
        EXPECT_EQ( from_headers->best().prefillChunkRows(), from_files->best().prefillChunkRows() );

        fs::remove_all( store );
    }
}
