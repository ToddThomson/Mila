/**
 * @file GemmaImageChecks.h
 * @brief A picture in Gemma 4's prompt, checked the same way on every device: what a tiny network must hold whatever its weights
 *        are, and the 12B against HuggingFace's runs on the same weights (Gemma4Modality.md 6).
 *
 * Include after `import Mila;`.
 */

#pragma once

#include "Common/TinyDecodeNetworks.h"
#include "Gemma12bReference.h"

namespace Mila::Tests::Dnn::Models::Gemma12b
{
    using namespace Mila::Deployment;

    inline constexpr dim_t kTinyContext = 256;
    inline constexpr dim_t kTinyChunk = 64;
    inline constexpr dim_t kTinyMaxPatches = 24;

    inline GemmaImageEmbedderConfig tinyImageConfig()
    {
        return GemmaImageEmbedderConfig().withPatchSize( 4 ).withEmbeddingDim( 64 ).withPositionCount( 16 )
            .withModelDim( Common::tinyGemmaConfig( kTinyContext ).getModelDim() ).withMaxPatches( kTinyMaxPatches );
    }

    inline PreparedImage tinyImage( dim_t columns, dim_t rows, int seed )
    {
        std::vector<std::uint8_t> pixels( static_cast<std::size_t>( columns * rows * tinyImageConfig().getPatchDim() ) );

        for ( std::size_t i = 0; i < pixels.size(); ++i )
            pixels[ i ] = static_cast<std::uint8_t>( ( i * static_cast<std::size_t>( 37 + 2 * seed ) + i / 48 * 11 ) % 256 );

        return PreparedImage( columns, rows, std::move( pixels ) );
    }

    template<typename TNetwork>
    std::unique_ptr<TNetwork> buildTinyGemma( DeviceId device, dim_t chunk, bool with_images = true )
    {
        auto& generator = Core::RandomGenerator::getInstance();
        const unsigned int previous = generator.getSeed();
        generator.setSeed( Common::kTinyDecodeSeed );

        auto network = std::make_unique<TNetwork>( "tiny", Common::tinyGemmaConfig( kTinyContext ), device );

        if ( with_images )
            network->addImageEmbedder( tinyImageConfig() );

        network->build( BuildContext( shape_t{ 1, kTinyContext }, RuntimeMode::Inference, true ).withPrefillSize( chunk ) );
        network->synchronize();
        generator.setSeed( previous );

        return network;
    }

    inline std::vector<std::int32_t> tinyTokens( dim_t count )
    {
        std::vector<std::int32_t> tokens( static_cast<std::size_t>( count ) );

        for ( std::size_t i = 0; i < tokens.size(); ++i )
            tokens[ i ] = static_cast<std::int32_t>( ( 7 + 31 * i ) % Common::kTinyVocabulary );

        return tokens;
    }

    inline double relativeL2( const std::vector<float>& got, const std::vector<float>& want )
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

    template<typename TNetwork>
    std::vector<float> prefillLogits( TNetwork& network, const std::vector<std::int32_t>& tokens, dim_t start,
        std::span<const PlacedImage> images )
    {
        return Measurement::hostLogits( network,
            network.prefillWithImages( Measurement::deviceTokens( network, tokens ), start, images ) );
    }

    inline fs::path imageWeightsPath()
    {
        return weightsPath().parent_path() / "gemma4_12b_it_qat_image_bf16.safetensors";
    }

    inline fs::path imageReferencePath()
    {
        return weightsPath().parent_path() / "gemma4_12b_it_q4_0_image_prompt_reference.safetensors";
    }

    inline PreparedImage referenceImage( const fs::path& reference = imageReferencePath() )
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

    template<typename TModel>
    std::vector<std::int32_t> replyTo( TModel& model, const std::vector<std::int32_t>& prompt,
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

    /// A network with an embedder is priced as it is built, and takes chunks no shorter than its largest image.
    template<typename TNetwork>
    void expectPricedAsBuilt( DeviceId device )
    {
        const BuildContext context = BuildContext( shape_t{ 1, kTinyContext }, RuntimeMode::Inference, false )
            .withAllocationGranularity( allocationGranularity( device ) )
            .withPrefillSize( kTinyChunk );

        TNetwork network( "tiny", Common::tinyGemmaConfig( kTinyContext ), device );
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

    /// Every image shows in the logits after it, and a text prompt reads as it does without an embedder.
    template<typename TNetwork>
    void expectThePictureDecidesTheLogits( DeviceId device )
    {
        auto network = buildTinyGemma<TNetwork>( device, kTinyChunk );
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
        auto plain = buildTinyGemma<TNetwork>( device, kTinyChunk, false );
        EXPECT_NE( text, first );
        EXPECT_EQ( Measurement::hostLogits( *plain, plain->prefill( Measurement::deviceTokens( *plain, tokens ) ) ), text )
            << "bounds or soft tokens of the prompt before are left behind";
    }

    /// The pieces a prompt with images is prefilled in change only the rounding.
    template<typename TNetwork>
    void expectTheChunksNotToShow( DeviceId device )
    {
        const auto tokens = tinyTokens( 90 );
        const std::vector images{ PlacedImage{ 5, tinyImage( 4, 3, 1 ) }, PlacedImage{ 40, tinyImage( 6, 4, 2 ) } };

        auto whole = buildTinyGemma<TNetwork>( device, 96 );
        const auto text = prefillLogits( *whole, tokens, 0, {} );
        const auto reference = prefillLogits( *whole, tokens, 0, images );
        const double without_images = relativeL2( text, reference );

        auto pieces = buildTinyGemma<TNetwork>( device, 48 );
        const double in_pieces = relativeL2( prefillLogits( *pieces, tokens, 0, images ), reference );

        // From the end of the first image, its rows and those before it in the caches.
        ASSERT_TRUE( whole->rewindKvCache( 17 ) );
        const double resumed = relativeL2( prefillLogits( *whole, tokens, 17, images ), reference );

        std::cout << std::format( "relative L2 to one chunk: in pieces {:.3e}, resumed {:.3e}; without the images {:.3e}\n",
            in_pieces, resumed, without_images );

        EXPECT_LT( in_pieces, 0.1 * without_images );
        EXPECT_LT( resumed, 0.1 * without_images );
    }

    /// Images with no embedder, a start inside one, too large a one, and an embedder made for another model.
    template<typename TNetwork>
    void expectRefusalsOfWhatItCannotRead( DeviceId device )
    {
        const auto tokens = tinyTokens( 60 );
        const std::vector images{ PlacedImage{ 5, tinyImage( 4, 3, 1 ) } };

        auto plain = buildTinyGemma<TNetwork>( device, kTinyChunk, false );
        EXPECT_THROW( prefillLogits( *plain, tokens, 0, images ), std::logic_error ) << "no embedder";

        auto network = buildTinyGemma<TNetwork>( device, kTinyChunk );
        const auto reference = prefillLogits( *network, tokens, 0, {} );

        EXPECT_THROW( prefillLogits( *network, tokens, 8, images ), std::invalid_argument ) << "starts inside the image";
        EXPECT_THROW( prefillLogits( *network, tokens, 0, std::vector{ PlacedImage{ 5, tinyImage( 7, 4, 1 ) } } ),
            std::invalid_argument ) << "more patches than the build holds";
        EXPECT_EQ( prefillLogits( *network, tokens, 0, {} ), reference ) << "a refusal leaves no bounds";

        TNetwork unbuilt( "tiny", Common::tinyGemmaConfig( kTinyContext ), device );
        EXPECT_THROW( unbuilt.addImageEmbedder( tinyImageConfig().withModelDim( 8 ) ), std::invalid_argument );
        EXPECT_THROW( unbuilt.addImageEmbedder( tinyImageConfig().withMaxPatches( unbuilt.getConfig().getWindow() + 1 ) ),
            std::invalid_argument );
    }

    /// The logits along HuggingFace's reply, held to HuggingFace's own BF16 distance from its FP32.
    template<DeviceType TDeviceType, TensorDataType TPrecision>
    void expectLogitsAlongTheReply( DeviceId device )
    {
        using Reference = Network<TDeviceType, TPrecision>;

        const PreparedImage image = referenceImage();
        const auto reply = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "reply" );

        Serialization::WeightsReader reader( weightsPath() );
        Serialization::WeightsReader image_reader( imageWeightsPath() );
        const GemmaConfig config = capturedConfig<TDeviceType, TPrecision>();
        const std::int64_t vocabulary = config.getVocabSize();

        Reference network( "gemma", config, device );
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

    /// The model as an application loads it: planned with its image weights, and asked about the picture.
    template<typename TModel>
    void expectHuggingFacesReplyAndReuse( DeviceId device )
    {
        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );
        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "reply" );
        const PreparedImage image = referenceImage();
        const std::vector images{ image };

        // The end of the turn stops a generation and is not given.
        std::erase( expected, 106 );

        Request request;
        request.withContextLength( kContext ).withWeightQuantization( WeightQuantization::Q4_0 )
            .withAllowedDevices( device );

        auto text_only = TModel::planDeployment( weightsPath(), request );
        auto with_images = TModel::planDeployment( weightsPath(), request.withImageWeights( imageWeightsPath() ) );

        ASSERT_TRUE( text_only && with_images );
        std::cout << std::format( "the image weights add {:.1f} MiB to the plan\n",
            ( static_cast<double>( with_images->best().footprint().totalDeviceBytes() )
                - static_cast<double>( text_only->best().footprint().totalDeviceBytes() ) ) / ( 1024.0 * 1024.0 ) );
        EXPECT_GE( with_images->best().prefillChunkRows(), 280 );

        EXPECT_EQ( with_images->best().largestImageTokens(), Mila::Dnn::Gemma::kMaximumImageTokens );

        auto model = TModel::load( weightsPath(), with_images->best() );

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

    /**
     * @brief Planned as an application plans it, with its draft model where there is room: the picture is answered as HuggingFace
     *        answers it, and text is written as by the model planned for text alone, before a picture and after.
     *
     * The image weights are the plan's to pay for, so it prints both plans and holds only the chunk, which must take a whole image.
     */
    template<typename TModel>
    void expectPicturesToLeaveTextAlone( DeviceId device )
    {
        const auto question = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );
        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "reply" );
        std::erase( expected, 106 );

        // Text of the picture's own prompt, long enough to be read in chunks.
        std::vector<std::int32_t> words = question;
        std::ranges::replace( words, 258880, 236776 );
        std::vector<std::int32_t> prompt = words;

        while ( prompt.size() < 1500 )
            prompt.insert( prompt.end(), words.begin() + 1, words.end() );

        const auto choose = [&]( const Request& request )
        {
            const SpeculativeDecode draft{ weightsPath().parent_path() / "gemma4_12b_it_qat_drafter_int6_head.safetensors", 2 };

            return chooseDeployment( Request( request ).withAllowedDevices( device ).withWeightQuantization( WeightQuantization::Q4_0 ),
                []( const Request& asked ) { return TModel::planDeployment( weightsPath(), asked ); }, {}, draft );
        };

        const auto describe = []( const Plan& plan )
        {
            return std::format( "context {}, chunk {}, {} cache, {}, {:.3f} GiB", plan.contextLength(), plan.prefillChunkRows(),
                plan.kvCacheCompression() == KvCacheCompression::FP8 ? "FP8" : "uncompressed",
                plan.speculativeDecode() ? "draft model" : "no draft model",
                static_cast<double>( plan.footprint().totalDeviceBytes() ) / ( 1024.0 * 1024.0 * 1024.0 ) );
        };

        const ChosenDeployment text_only = choose( Request() );
        const ChosenDeployment with_images = choose( Request().withImageWeights( imageWeightsPath() ) );
        ASSERT_TRUE( text_only.plan.has_value() ) << text_only.account;
        ASSERT_TRUE( with_images.plan.has_value() ) << with_images.account;
        std::cout << "for text alone: " << describe( *text_only.plan ) << "\nwith pictures: " << describe( *with_images.plan ) << "\n";

        EXPECT_GE( with_images.plan->prefillChunkRows(), Mila::Dnn::Gemma::kMaximumImageTokens );

        std::vector<std::int32_t> alone;

        {
            auto model = TModel::load( weightsPath(), *text_only.plan );
            alone = replyTo( *model, prompt, {}, 48 );
        }

        auto model = TModel::load( weightsPath(), *with_images.plan );
        EXPECT_EQ( replyTo( *model, prompt, {}, 48 ), alone );
        EXPECT_EQ( replyTo( *model, question, std::vector{ referenceImage() }, 40 ), expected );
        EXPECT_EQ( replyTo( *model, prompt, {}, 48 ), alone ) << "after a picture";
    }

    /// A model loaded without its image weights.
    template<typename TModel>
    void expectATextModelToRefuseAPicture( DeviceId device )
    {
        GemmaModelConfig config( kContext );
        config.withWeightQuantization( WeightQuantization::Q4_0 );
        auto model = TModel::load( weightsPath(), config, device );

        const auto prompt = HuggingFaceReference::valuesIn<std::int32_t>( imageReferencePath(), "chat.prompt" );

        EXPECT_THROW( ( void )replyTo( *model, prompt, std::vector{ referenceImage() }, 4 ), std::invalid_argument );
    }

    /// The picture as an application gives it, a file: opened, decoded, resized and asked about, against HuggingFace's processor and
    /// reply for the same file (hf_gemma4_12b_image_prompt_reference.py --whole).
    template<typename TModel>
    void expectAFilesReplyToBeHuggingFaces( DeviceId device )
    {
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
            .withAllowedDevices( device ).withImageWeights( imageWeightsPath() );
        auto planned = TModel::planDeployment( weightsPath(), request );
        ASSERT_TRUE( planned );
        auto model = TModel::load( weightsPath(), planned->best() );

        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( reference, "reply" );
        std::erase( expected, 106 );
        EXPECT_EQ( replyTo( *model, HuggingFaceReference::valuesIn<std::int32_t>( reference, "chat.prompt" ), std::vector{ image }, 40 ), expected );
    }
}
