/**
 * @file Agent.Images.Cuda.cpp
 * @brief An agent answers about a picture file as HuggingFace does, goes on from it without reading it again, holds what
 *        the person brought in to asking, and keeps the newest picture through a compaction (Messages.md 5, 7).
 *
 * Reads the installed Gemma 4 12B, whose package carries its image weights, and the capture of
 * Lib/Tools/Converters/Gemma/gemma_4_BF16/hf_gemma4_12b_image_prompt_reference.py --whole; skips without them.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

import Mila;

#include "../Dnn/Models/HuggingFaceReference.h"

namespace Mila::Tests::AI
{
    using namespace Mila::Agents;
    using namespace Mila::Deployment;
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;

    using Conversation::Content;
    using Conversation::ContentSource;
    using Conversation::ImageContent;

    namespace HuggingFaceReference = Mila::Tests::Dnn::Models::HuggingFaceReference;

    namespace
    {
        constexpr const char* kModel = "gemma-4-12b-it-q4_0";
        constexpr const char* kQuestion = "What is in this picture? Answer in one sentence.";

        std::filesystem::path referencePath()
        {
            return std::filesystem::path( TEST_DATA_DIR ) / "models" / "gemma" / "gemma4_12b_it_q4_0_whole_picture_reference.safetensors";
        }

        std::filesystem::path picturePath()
        {
            return std::filesystem::path( TEST_DATA_DIR ).parent_path() / "Apps" / "Assistant" / "Ui" / "mock" / "harbour-at-dusk.png";
        }

        std::optional<Request> requestThatFits()
        {
            for ( int device = 0; device < getDeviceCount( DeviceType::Cuda ); ++device )
            {
                Request request;
                request.withContextLength( 8192 ).withAllowedDevices( Device::Cuda( device ) );

                if ( Agent::Handle::planFor( kModel, request ).has_value() )
                {
                    return request;
                }
            }

            return std::nullopt;
        }

        class AgentImagesCuda : public ::testing::Test
        {
        protected:

            static void SetUpTestSuite()
            {
#ifdef _WIN32
                const auto installed = InstalledModel::find( kModel );

                if ( !installed.has_value() || !std::ranges::any_of( installed->stored().record.files, []( const auto& file ) { return file.role == "image"; } ) )
                {
                    return;
                }

                if ( const auto request = requestThatFits() )
                {
                    agent_ = std::make_unique<Agent>( Agent::create( kModel, *request, Session{} ) );
                }
#endif
            }

            static void TearDownTestSuite()
            {
                agent_.reset();
            }

            void SetUp() override
            {
                if ( !agent_ )
                {
                    GTEST_SKIP() << kModel << " with its image weights is not installed, no CUDA device holds it, or this system decodes no pictures yet";
                }

                agent_->session().withoutTools();
                agent_->session().withoutCompaction();
                agent_->session().newConversation();
                agent_->session().withRules( {} );
                agent_->session().onAsk( {} );

                agent_->session().withSampling( SamplingOverride{ .top_k = 1 } );
                harbour_ = std::make_unique<ImageContent>( openImage( picturePath() ) );
            }

            Content asked( ContentSource source = ContentSource::Attached ) const
            {
                return Content{ Content::Image( *harbour_, source ), kQuestion };
            }

            static inline std::unique_ptr<Agent> agent_;
            std::unique_ptr<ImageContent> harbour_;
        };
    }

    TEST_F( AgentImagesCuda, RepliesAsHuggingFaceToTheSameFileAndQuestion )
    {
        if ( !std::filesystem::exists( referencePath() ) )
        {
            GTEST_SKIP() << "Needs " << referencePath().string();
        }

        ASSERT_TRUE( agent_->model().model().readsImages() );

        const Conversation::Prompt prompt = agent_->prompt( asked() );
        const std::vector<std::int32_t> ids = agent_->model().tokenizer().encodeSegments( prompt.text, prompt.segments );
        EXPECT_EQ( ids, HuggingFaceReference::valuesIn<std::int32_t>( referencePath(), "chat.prompt" ) );

        auto expected = HuggingFaceReference::valuesIn<std::int32_t>( referencePath(), "reply" );
        std::erase( expected, 106 );

        std::vector<std::int32_t> replied;
        const Response response = agent_->respond( asked(), [&replied]( const AgentEvent& event )
            {
                if ( event.kind == AgentEvent::Kind::Token && event.token.has_value() )
                {
                    replied.push_back( *event.token );
                }
            } );

        std::cout << "[ picture ] " << response.text << "\n";
        EXPECT_EQ( replied, expected );
    }

    TEST_F( AgentImagesCuda, TheNextQuestionReusesThePictureAndTheConversationHoldsIt )
    {
        const Response first = agent_->respond( asked() );
        ASSERT_EQ( first.status, GenerateStatus::Success );

        // Generated as a round is, for the count of what the caches already held.
        const Conversation::Prompt prompt = agent_->prompt( "What colour is the lighthouse? Answer in one sentence." );
        const std::vector<PreparedImage> images = agent_->preparedImages( prompt );
        GenerateParams params;
        params.max_new_tokens = 40;
        params.sampling.temperature = 0.0f;
        params.sampling.top_k = 0;
        params.images = images;

        std::vector<std::int32_t> tokens;
        const GenerateResult second = agent_->model().model().generate(
            agent_->model().tokenizer().encodeSegments( prompt.text, prompt.segments ), [&tokens]( std::int32_t token ) { tokens.push_back( token ); }, params );
        const std::string text = agent_->model().tokenizer().decode( tokens );
        std::cout << "[ picture ] then: " << text << "\n";

        EXPECT_NE( text.find( "red" ), std::string::npos ) << text;
        EXPECT_GT( second.reused_prompt_tokens, 260 ) << "the picture was read again";
        ASSERT_EQ( agent_->session().conversation().size(), 2u );
        EXPECT_EQ( agent_->session().conversation().front().content.images().size(), 1u );
    }

    TEST_F( AgentImagesCuda, APictureHoldsTheConversationToAskingAndTypedWordsDoNot )
    {
        ( void )agent_->respond( "Say hello." );
        EXPECT_TRUE( agent_->session().exposure().empty() );

        ( void )agent_->respond( asked( ContentSource::Pasted ) );
        ASSERT_EQ( agent_->session().exposure().size(), 1u );
        EXPECT_TRUE( agent_->session().exposure().front().picture );
        EXPECT_EQ( agent_->session().exposure().front().brought, ContentSource::Pasted );
    }

    TEST_F( AgentImagesCuda, ACompactionKeepsTheNewestPicture )
    {
        ASSERT_EQ( agent_->respond( asked() ).status, GenerateStatus::Success );

        CompactionPolicy policy;
        policy.trigger_tokens = 2000;
        policy.summary_tokens = 512;
        policy.summarizer = []( std::span<const Conversation::Turn>, std::stop_token )
            {
                return std::optional<std::string>( "The user showed a picture and asked what is in it." );
            };
        agent_->session().withCompaction( std::move( policy ) );
        ( void )agent_->compact();

        const auto turns = agent_->session().conversation();
        ASSERT_EQ( turns.size(), 3u );
        EXPECT_EQ( turns[ 0 ].role, Conversation::Role::Assistant ) << "the summary is the model's writing";
        EXPECT_EQ( turns[ 1 ].role, Conversation::Role::User ) << "the picture is the person's";
        ASSERT_EQ( turns[ 1 ].content.images().size(), 1u ) << turns[ 1 ].content.text();
        EXPECT_EQ( turns[ 1 ].content.images().front(), *harbour_ );
        EXPECT_EQ( turns[ 2 ].role, Conversation::Role::System ) << "what the picture is, the program says";
        EXPECT_FALSE( agent_->session().exposure().empty() );

        const Response after = agent_->respond( "What stands on the point to the right in the picture? Answer in one sentence." );
        std::cout << "[ picture ] after a compaction: " << after.text << "\n";
        EXPECT_NE( after.text.find( "lighthouse" ), std::string::npos ) << after.text;
    }
}
