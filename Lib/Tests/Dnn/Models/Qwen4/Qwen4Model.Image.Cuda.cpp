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

        std::cout << std::format( "chunk {}, experts on the device {} of 256 a layer, {} without the tower\n", planned->best().prefillChunkRows(),
            planned->best().expertsOnDevice().value_or( -1 ), text_only->best().expertsOnDevice().value_or( -1 ) );

        auto model = ModelType::load( weightsPath(), planned->best() );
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
}
