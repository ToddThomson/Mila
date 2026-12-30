/**
 * @file Qwen4Model.Image.Cuda.cpp
 * @brief A picture file in Qwen 4 35B-A3B's prompt, through the model as an application loads it: planned with its vision
 *        tower and draft head, asked what the picture shows and where, and asked again.
 *
 * Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md 2.1. The network is held to HuggingFace's by the tiny model's tests and the tower
 * by its own; this needs the package in Data/Hub and the tower's converted weights, so it never runs in CI.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models::Qwen4Images
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Deployment;
    using namespace Mila::Distribution;

    namespace
    {
        namespace fs = std::filesystem;

        using ModelType = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;

        constexpr std::int32_t kImageToken = 248056;
        constexpr dim_t kContext = 16384;

        fs::path packageDirectory()
        {
            return fs::path( TEST_DATA_DIR ) / "Hub" / "qwen4-35b-a3b-q4_0-q8_0";
        }

        fs::path weightsPath()
        {
            return packageDirectory() / "qwen4_35b_a3b_q4_0-q8_0.safetensors";
        }

        fs::path imageWeightsPath()
        {
            return fs::path( TEST_DATA_DIR ) / "Models" / "Qwen4" / "qwen4_35b_a3b" / "qwen4_35b_a3b_image_bf16.safetensors";
        }

        fs::path picturePath()
        {
            return fs::path( TEST_DATA_DIR ).parent_path() / "Apps" / "Assistant" / "Ui" / "mock" / "harbour-at-dusk.png";
        }

        /// The picture with its left and right exchanged when @p mirrored, each pixel drawn @p scale times each way.
        DecodedImage drawnAgain( const DecodedImage& image, bool mirrored, dim_t scale )
        {
            const dim_t width = image.width() * scale;
            const dim_t height = image.height() * scale;
            std::vector<std::uint8_t> pixels;
            pixels.reserve( static_cast<std::size_t>( width * height * 3 ) );

            for ( dim_t y = 0; y < height; ++y )
            {
                for ( dim_t x = 0; x < width; ++x )
                {
                    const dim_t column = mirrored ? image.width() - 1 - x / scale : x / scale;
                    const auto from = image.pixels().begin() + ( y / scale * image.width() + column ) * 3;
                    pixels.insert( pixels.end(), from, from + 3 );
                }
            }

            return DecodedImage( width, height, std::move( pixels ) );
        }
    }

    /// A pause point between chunks that is never taken.
    class NobodyWaits : public GenerationPause
    {
    public:
        [[nodiscard]] bool asked() const noexcept override
        {
            return false;
        }

        void pause() override
        {
        }
    };

    class Qwen4ModelImageCudaTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
#ifndef _WIN32
            GTEST_SKIP() << "This system decodes no pictures yet.";
#endif
            if ( getDeviceCount( DeviceType::Cuda ) == 0 || !fs::exists( weightsPath() ) || !fs::exists( imageWeightsPath() ) )
            {
                GTEST_SKIP() << "Needs a CUDA device, " << weightsPath().string() << " and " << imageWeightsPath().string();
            }

            tokenizer_ = Mila::Data::BpeTokenizer::loadQwen4( packageDirectory() / "qwen38_tokenizer.bin" );
        }

        static Request request()
        {
            Request request;
            request.withContextLength( kContext ).withWeightQuantization( WeightQuantization::Q4_0Q8_0 )
                .withAllowedDevices( Device::Cuda( 0 ) )
                .withSpeculativeDecode( packageDirectory() / "qwen4_35b_a3b_drafter_q4_0-q8_0.safetensors", 7 );

            return request;
        }

        /// A conversation of question and reply in turn, whose first question has the picture after @p before.
        std::vector<std::int32_t> promptOf( const ModelType& model, const DecodedImage& picture, const std::vector<std::string>& turns,
            const std::string& before = "" )
        {
            Conversation::ImageContent image;
            image.width = picture.width();
            image.height = picture.height();

            std::vector<Conversation::Turn> history{ { Conversation::Role::User, Conversation::Content{ before, image, turns.front() } } };

            for ( const std::string& turn : turns | std::views::drop( 1 ) )
                history.push_back( { history.size() % 2 == 0 ? Conversation::Role::User : Conversation::Role::Assistant, turn } );

            Conversation::PromptOptions options;
            options.template_variables[ "enable_thinking" ] = "false";
            options.largest_image_tokens = model.getDeploymentPlan().largestImageTokens();

            const Conversation::Prompt prompt = Mila::Dnn::Qwen4::Qwen4ChatProtocol{}.formatPrompt( history, options );

            return tokenizer_->encodeSegments( prompt.text, prompt.segments );
        }

        std::string ask( ModelType& model, const std::vector<std::int32_t>& prompt, const PreparedImage& picture, GenerationPause* pause = nullptr )
        {
            const std::vector pictures{ picture };
            GenerateParams params;
            params.max_new_tokens = 96;
            params.sampling.temperature = 0.0f;
            params.images = pictures;
            params.pause = pause;

            std::vector<std::int32_t> reply;
            std::chrono::steady_clock::time_point first;
            const auto begun = std::chrono::steady_clock::now();
            reused_ = model.generate( prompt, [&]( std::int32_t token )
                {
                    if ( reply.empty() )
                        first = std::chrono::steady_clock::now();

                    reply.push_back( token );
                }, params ).reused_prompt_tokens;

            const std::string text = tokenizer_->decode( reply );
            std::cout << std::format( "{} tokens, {} reused, first of the reply after {:.0f} ms: {}\n", prompt.size(), reused_,
                std::chrono::duration<double, std::milli>( first - begun ).count(), text );

            return text;
        }

        static bool says( std::string text, std::string_view word )
        {
            std::ranges::transform( text, text.begin(), []( unsigned char c ) { return static_cast<char>( c < 128 ? std::tolower( c ) : c ); } );

            return text.find( word ) != std::string::npos;
        }

        std::shared_ptr<Mila::Data::BpeTokenizer> tokenizer_;
        dim_t reused_{ 0 };
    };

    TEST_F( Qwen4ModelImageCudaTests, SaysWhatAPictureShowsAndWhere )
    {
        const auto text_only = ModelType::planDeployment( weightsPath(), request() );
        const auto planned = ModelType::planDeployment( weightsPath(), request().withImageWeights( imageWeightsPath() ) );
        ASSERT_TRUE( text_only && planned );
        EXPECT_FALSE( text_only->best().imageWeights().has_value() );
        EXPECT_EQ( text_only->best().largestImageTokens(), 0 );
        EXPECT_EQ( planned->best().largestImageTokens(), Mila::Dnn::Qwen4::kNormalImageTokens );

        std::cout << std::format( "chunk {}, experts on the device {} of 256 a layer, {} without the tower, whose weights are in {}\n",
            planned->best().prefillChunkRows(), planned->best().expertsOnDevice().value_or( -1 ),
            text_only->best().expertsOnDevice().value_or( -1 ), imageWeightsPlacementName( planned->best().imageWeightsPlacement() ) );

        // On a card that does not hold every expert, the pictures cost the text nothing.
        if ( text_only->best().expertsOnDevice() < 256 )
        {
            EXPECT_EQ( planned->best().imageWeightsPlacement(), ImageWeightsPlacement::Host );
            EXPECT_EQ( planned->best().prefillChunkRows(), text_only->best().prefillChunkRows() );
            EXPECT_EQ( planned->best().expertsOnDevice(), text_only->best().expertsOnDevice() );
        }

        auto model = ModelType::load( weightsPath(), planned->best() );
        EXPECT_EQ( model->getMemoryStats().totalDeviceBytes(), planned->best().footprint().totalDeviceBytes() );
        EXPECT_EQ( model->getMemoryStats().totalHostBytes(), planned->best().footprint().totalHostBytes() );
        ASSERT_TRUE( model->readsImages() );

        const DecodedImage file = Mila::Agents::decodeImage( Mila::Agents::openImage( picturePath() ) );
        const PreparedImage harbour = model->prepareImage( file );
        const DecodedImage mirrored_file = drawnAgain( file, true, 1 );
        const PreparedImage mirrored = model->prepareImage( mirrored_file );
        EXPECT_EQ( harbour.tokens(), 30 * 20 );

        const std::string what = "Describe this picture in one sentence.";
        const auto prompt = promptOf( *model, file, { what } );
        const std::string description = ask( *model, prompt, harbour );
        EXPECT_EQ( reused_, 0 );
        EXPECT_TRUE( says( description, "sail" ) );
        EXPECT_TRUE( says( description, "lighthouse" ) );
        EXPECT_TRUE( says( description, "sun" ) );

        // The next turn goes on from the state, the picture in it.
        const std::string where = "Is the lighthouse to the left or to the right of the boat? Answer with one word.";
        const auto follow_up = promptOf( *model, file, { what, description, where } );
        EXPECT_TRUE( says( ask( *model, follow_up, harbour ), "right" ) );
        EXPECT_GE( reused_, std::ssize( prompt ) - 8 );

        // Another picture under the same tokens is read, not taken for the last.
        EXPECT_TRUE( says( ask( *model, follow_up, mirrored ), "left" ) );
        EXPECT_EQ( reused_, 0 );

        // A picture that a chunk ends inside, prefilled a chunk at a time with a pause point between them.
        NobodyWaits pause;
        const DecodedImage large_file = drawnAgain( file, true, 3 );
        const PreparedImage large = model->prepareImage( large_file );
        std::string before;

        for ( int line = 0; line < 200; ++line )
            before += "The harbour is quiet this evening.\n";

        const auto cut = promptOf( *model, large_file, { where }, before );
        const dim_t chunk = planned->best().prefillChunkRows();
        const PlacedImage placed = placeImages( cut, kImageToken, std::vector{ large } ).front();
        ASSERT_LT( placed.position, chunk );
        ASSERT_GT( placed.end(), chunk );
        EXPECT_TRUE( says( ask( *model, cut, large, &pause ), "left" ) );

        // Text alone after pictures.
        GenerateParams params;
        params.max_new_tokens = 4;
        EXPECT_THROW( (void)model->generate( prompt, []( std::int32_t ) {}, params ), std::invalid_argument ) << "image tokens and no image";
    }

    // Deployment.md 2.2: before it is installed, the package in Data/Hub is planned from its files' headers alone as it is
    // from the files, its pictures among them.
    TEST_F( Qwen4ModelImageCudaTests, APublishedPackageIsPlannedWithItsPictures )
    {
        const auto published = PublishedModel::list( LocalDirectoryHub( packageDirectory().parent_path() ), "mila-llm" );
        const auto model = std::ranges::find( published, "qwen4-35b-a3b-q4_0-q8_0", &PublishedModel::name );
        ASSERT_NE( model, published.end() );
        ASSERT_TRUE( model->manifest().has_value() );

        if ( model->manifest()->file( kImageRole ) == nullptr )
            GTEST_SKIP() << "The package carries no image weights.";

        const fs::path store = fs::path( ::testing::TempDir() ) / "mila-published-pictures";
        fs::remove_all( store );

        // The whole device, so that both plans are made against the same memory.
        Request asked;
        asked.withAllowedDevices( Device::Cuda( 0 ) ).withWholeDeviceMemory().withKvCacheCompression( KvCacheCompression::FP8 );

        const auto from_headers = ModelHandle::planFor( *model, asked, LocalDirectoryHub( packageDirectory().parent_path() ), ModelStore( store ) );
        const auto from_files = ModelType::planDeployment( weightsPath(), Request( asked ).withImageWeights( imageWeightsPath() ) );
        ASSERT_TRUE( from_headers && from_files );

        EXPECT_EQ( from_headers->best().largestImageTokens(), Mila::Dnn::Qwen4::kNormalImageTokens );
        EXPECT_EQ( from_headers->best().imageWeightsPlacement(), from_files->best().imageWeightsPlacement() );
        EXPECT_EQ( from_headers->best().contextLength(), from_files->best().contextLength() );
        EXPECT_EQ( from_headers->best().prefillChunkRows(), from_files->best().prefillChunkRows() );
        EXPECT_EQ( from_headers->best().expertsOnDevice(), from_files->best().expertsOnDevice() );

        fs::remove_all( store );
    }

    // Deployment.md 2.2: a model loaded ready for pictures writes what one loaded for text alone writes, as the library chooses
    // to deploy each on this card, before it has read a picture and after. The rates are reported, not judged.
    TEST_F( Qwen4ModelImageCudaTests, TextIsWrittenAsWithoutTheTower )
    {
        const SpeculativeDecode draft = *request().getSpeculativeDecode();
        const auto choose = [&]( Request asked )
            {
                asked.withAllowedDevices( Device::Cuda( 0 ) );

                return chooseDeployment( asked, []( const Request& each ) { return ModelType::planDeployment( weightsPath(), each ); }, {}, draft );
            };

        const std::string question = "Explain in a short paragraph how a lighthouse helps a ship find its way at night.";
        const std::vector<Conversation::Turn> history{ { Conversation::Role::User, question } };
        Conversation::PromptOptions options;
        options.template_variables[ "enable_thinking" ] = "false";
        const Conversation::Prompt written = Mila::Dnn::Qwen4::Qwen4ChatProtocol{}.formatPrompt( history, options );
        const std::vector<std::int32_t> prompt = tokenizer_->encodeSegments( written.text, written.segments );

        const auto reply = [&]( ModelType& model, std::string_view when )
            {
                GenerateParams params;
                params.max_new_tokens = 128;
                params.reuse_kv_prefix = false;
                params.sampling.temperature = 0.0f;

                std::vector<std::int32_t> tokens;
                std::chrono::steady_clock::time_point first;
                const auto begun = std::chrono::steady_clock::now();
                (void)model.generate( prompt, [&]( std::int32_t token )
                    {
                        if ( tokens.empty() )
                            first = std::chrono::steady_clock::now();

                        tokens.push_back( token );
                    }, params );
                const auto ended = std::chrono::steady_clock::now();

                std::cout << std::format( "{}: first after {:.0f} ms, then {:.1f} tokens a second\n", when,
                    std::chrono::duration<double, std::milli>( first - begun ).count(),
                    static_cast<double>( tokens.size() - 1 ) / std::chrono::duration<double>( ended - first ).count() );

                return tokens;
            };

        const auto describe = []( const Plan& plan )
            {
                return std::format( "context {}, chunk {}, {} experts a layer, {}, {} MiB pinned", plan.contextLength(), plan.prefillChunkRows(),
                    plan.expertsOnDevice().value_or( -1 ), plan.speculativeDecode() ? "draft model" : "no draft model", plan.pinnedHostBytes() >> 20 );
            };

        std::vector<std::vector<std::int32_t>> alone;
        std::optional<Plan> text_plan;

        {
            const ChosenDeployment chosen = choose( Request() );
            ASSERT_TRUE( chosen.plan.has_value() ) << chosen.account;
            text_plan = chosen.plan;
            std::cout << "for text alone: " << describe( *text_plan ) << "\n";

            const auto begun = std::chrono::steady_clock::now();
            auto model = ModelType::load( weightsPath(), *text_plan );
            std::cout << std::format( "loaded in {:.1f} s\n", std::chrono::duration<double>( std::chrono::steady_clock::now() - begun ).count() );

            for ( int run = 0; run < 2; ++run )
                alone.push_back( reply( *model, "for text alone" ) );
        }

        const ChosenDeployment chosen = choose( Request().withImageWeights( imageWeightsPath() ) );
        ASSERT_TRUE( chosen.plan.has_value() ) << chosen.account;
        const Plan& planned = *chosen.plan;
        std::cout << "with pictures: " << describe( planned ) << ", image weights in "
            << imageWeightsPlacementName( planned.imageWeightsPlacement() ) << "\n";

        // At a shorter chunk the workspace is smaller than what the tower computes in, and the difference is paid.
        if ( text_plan->prefillChunkRows() >= 2048 )
        {
            EXPECT_EQ( planned.contextLength(), text_plan->contextLength() );
            EXPECT_EQ( planned.prefillChunkRows(), text_plan->prefillChunkRows() );
            EXPECT_EQ( planned.speculativeDecode().has_value(), text_plan->speculativeDecode().has_value() );
        }

        const auto begun = std::chrono::steady_clock::now();
        auto model = ModelType::load( weightsPath(), planned );
        std::cout << std::format( "loaded in {:.1f} s\n", std::chrono::duration<double>( std::chrono::steady_clock::now() - begun ).count() );

        EXPECT_EQ( reply( *model, "with pictures" ), alone[ 0 ] );
        EXPECT_EQ( reply( *model, "with pictures" ), alone[ 1 ] );

        const DecodedImage file = Mila::Agents::decodeImage( Mila::Agents::openImage( picturePath() ) );
        EXPECT_TRUE( says( ask( *model, promptOf( *model, file, { "Describe this picture in one sentence." } ), model->prepareImage( file ) ), "sail" ) );
        EXPECT_EQ( reply( *model, "after a picture" ), alone[ 1 ] );
    }
}
