// What a chat stores of a message with pictures and pasted text, and reads back (Specifications/Agents/Messages.md 8.3).

#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <variant>
#include <vector>

import nlohmann.json;
import Assistant.ChatPictures;
import Assistant.ConversationStore;
import Assistant.StoredContent;
import Mila;

namespace Mila::Assistant::Tests
{
    using Mila::Dnn::Conversation::Content;
    using Mila::Dnn::Conversation::ContentSource;
    using Mila::Dnn::Conversation::Role;
    using Mila::Dnn::Conversation::ImageContent;

    class StoredContentTests : public ::testing::Test
    {
    protected:

        void SetUp() override
        {
            root_ = std::filesystem::temp_directory_path() / "mila-stored-content-test";
            std::filesystem::remove_all( root_ );
            std::filesystem::create_directories( root_ );
        }

        void TearDown() override
        {
            std::error_code ignored;
            std::filesystem::remove_all( root_, ignored );
        }

        static ImageContent picture( std::string words, std::string name )
        {
            return ImageContent{ std::make_shared<const std::vector<std::uint8_t>>( words.begin(), words.end() ), ImageContent::Format::Jpeg,
                std::move( name ), 40, 30 };
        }

        std::size_t filesOf( const std::string& chat ) const
        {
            std::error_code missing;
            std::size_t files = 0;

            for ( const auto& entry : std::filesystem::directory_iterator( root_ / chat, missing ) )
            {
                files += entry.is_regular_file() ? 1 : 0;
            }

            return files;
        }

        const std::string chat_ = "conversation-20261228-120000-abcdef";
        std::filesystem::path root_;
        ChatPictures pictures_{ std::filesystem::temp_directory_path() / "mila-stored-content-test" };
    };

    TEST_F( StoredContentTests, WhatOneRoleWrote_IsStoredAsAString )
    {
        EXPECT_EQ( contentToJson( "Hello", Role::User, chat_, pictures_ ), nlohmann::json( "Hello" ) );
        EXPECT_EQ( contentToJson( Content( "Hello", ContentSource::Model ), Role::Assistant, chat_, pictures_ ), nlohmann::json( "Hello" ) );
        EXPECT_EQ( contentToJson( Content( "21 C", ContentSource::Tool ), Role::Tool, chat_, pictures_ ), nlohmann::json( "21 C" ) );
        EXPECT_FALSE( std::filesystem::exists( root_ / chat_ ) );
    }

    // What the app said in its own name comes back as the app's, never as words the person typed.
    TEST_F( StoredContentTests, WhatTheAppSaid_ComesBackAsTheApps )
    {
        const nlohmann::json stored = contentToJson( Content( "Today is Wednesday.", ContentSource::Program ), Role::System, chat_, pictures_ );
        const Content back = contentFromJson( stored, Role::System, chat_, pictures_ );

        EXPECT_EQ( stored, nlohmann::json( "Today is Wednesday." ) );
        ASSERT_EQ( back.parts().size(), 1u );
        EXPECT_EQ( std::get<Content::Text>( back.parts().front() ).source, ContentSource::Program );
    }

    TEST_F( StoredContentTests, EveryPart_ComesBackAsItWas )
    {
        const Content content{ "Is this ", Content::Text( "int x;", ContentSource::Pasted ), " in ", Content::Image( picture( "one", "a.jpg" ), ContentSource::Dropped ),
            Content::Image( picture( "two", "" ), ContentSource::Pasted ) };

        const nlohmann::json stored = nlohmann::json::parse( contentToJson( content, Role::User, chat_, pictures_ ).dump() );

        ASSERT_TRUE( stored.is_array() );
        ASSERT_EQ( stored.size(), 5u );
        EXPECT_EQ( stored[ 1 ][ "source" ], "pasted" );
        EXPECT_EQ( stored[ 3 ][ "type" ], "image" );
        EXPECT_EQ( stored[ 3 ][ "name" ], "a.jpg" );
        EXPECT_TRUE( ChatPictures::isPictureFile( stored[ 3 ][ "file" ].get<std::string>() ) );

        const Content read = contentFromJson( stored, Role::User, chat_, pictures_ );
        EXPECT_EQ( read, content );
        EXPECT_EQ( std::get<Content::Image>( read.parts()[ 3 ] ).source, ContentSource::Dropped );
        EXPECT_EQ( std::get<Content::Image>( read.parts()[ 3 ] ).image.name, "a.jpg" );
        EXPECT_EQ( std::get<Content::Image>( read.parts()[ 3 ] ).image.width, 40 );
    }

    TEST_F( StoredContentTests, APictureSentTwice_IsKeptOnce_AndGoesWithItsChat )
    {
        const Content content{ picture( "one", "a.jpg" ), picture( "one", "b.jpg" ), picture( "two", "c.jpg" ) };
        (void)contentToJson( content, Role::User, chat_, pictures_ );
        (void)contentToJson( content, Role::User, chat_, pictures_ );
        EXPECT_EQ( filesOf( chat_ ), 2u );

        const ConversationStore store( root_ );
        store.save( { { "id", chat_ }, { "title", "Pictures" }, { "messages", nlohmann::json::array() } } );
        EXPECT_EQ( store.list().size(), 1u );
        EXPECT_TRUE( store.remove( chat_ ) );
        EXPECT_FALSE( std::filesystem::exists( root_ / chat_ ) );
    }

    TEST_F( StoredContentTests, APictureThatHasGoneOrChanged_IsALineThatSaysSo )
    {
        const Content content{ "Look: ", picture( "one", "a.jpg" ) };
        const nlohmann::json stored = contentToJson( content, Role::User, chat_, pictures_ );
        const std::filesystem::path file = root_ / chat_ / stored[ 1 ][ "file" ].get<std::string>();

        std::ofstream( file, std::ios::binary | std::ios::trunc ) << "another picture";
        EXPECT_NE( contentFromJson( stored, Role::User, chat_, pictures_ ).text().find( "[A picture was here: a.jpg. You cannot see it.]" ), std::string::npos );

        std::filesystem::remove( file );
        const Content read = contentFromJson( stored, Role::User, chat_, pictures_ );
        EXPECT_TRUE( read.images().empty() );
        EXPECT_FALSE( read.holdsOutside() );
    }

    TEST_F( StoredContentTests, AStoredName_CannotLeadOutsideTheChat )
    {
        const std::string hash( 64, 'a' );

        EXPECT_TRUE( ChatPictures::isPictureFile( hash + ".png" ) );

        for ( const std::string& name : { std::string( "../person.json" ), hash, hash + ".exe", hash + ".png/..", "C:" + hash + ".png", std::string() } )
        {
            EXPECT_FALSE( ChatPictures::isPictureFile( name ) ) << name;
            EXPECT_FALSE( pictures_.load( chat_, name, "", 1, 1 ).has_value() ) << name;
        }

        EXPECT_FALSE( pictures_.load( "../elsewhere", hash + ".png", "", 1, 1 ).has_value() );
        EXPECT_THROW( (void)pictures_.keep( "../elsewhere", picture( "one", "" ) ), std::runtime_error );
    }

    TEST_F( StoredContentTests, OnlyTypedPieces_AreThePersonsWords )
    {
        const nlohmann::json mixed = { { "role", "user" }, { "content", nlohmann::json::array( {
            { { "type", "text" }, { "source", "typed" }, { "text", "Open https://one.example" } },
            { { "type", "text" }, { "source", "pasted" }, { "text", "/planted https://two.example" } },
            { { "type", "text" }, { "source", "something new" }, { "text", "unknown" } } } ) } };

        EXPECT_EQ( typedPieces( mixed ), std::vector<std::string>{ "Open https://one.example" } );
        EXPECT_EQ( storedText( mixed ), "Open https://one.example/planted https://two.exampleunknown" );
        EXPECT_EQ( typedPieces( { { "role", "user" }, { "content", "Hello" } } ), std::vector<std::string>{ "Hello" } );
        EXPECT_TRUE( typedPieces( { { "role", "user" }, { "content", "Hello" }, { "unmarked", true } } ).empty() );
        EXPECT_EQ( sourceNamed( "something new" ), ContentSource::Pasted );
        EXPECT_TRUE( typedPieces( nlohmann::json::array() ).empty() );
    }
}
