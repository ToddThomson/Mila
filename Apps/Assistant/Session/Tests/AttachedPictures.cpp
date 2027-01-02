// The pictures waiting in the message box (Specifications/Agents/Messages.md 8.1): opened, checked and cleaned as each is attached.

#include <gtest/gtest.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

import Assistant.AttachedPictures;
import Assistant.FilePlace;
import Mila;

namespace Mila::Assistant::Tests
{
    using Mila::Dnn::Conversation::ContentSource;

    namespace
    {
        // The library's test pictures, found from the repository's root, where these tests run.
        std::filesystem::path pathOf( std::string_view file )
        {
            return std::filesystem::path( MILA_TEST_PICTURES_DIR ) / file;
        }

        bool holds( const Mila::Dnn::Conversation::ImageContent& picture, std::string_view words )
        {
            return !std::ranges::search( picture.bytes(), words, {}, []( std::uint8_t byte ) { return static_cast<char>( byte ); } ).empty();
        }
    }

    TEST( AttachedPicturesTests, APictureIsHeldUntilItIsTakenOut )
    {
#if !defined( _WIN32 ) && !defined( __APPLE__ )
        GTEST_SKIP() << "This system takes no pictures yet.";
#endif
        AttachedPictures attached;
        const auto opened = attached.attach( "a1", pathOf( "photo.jpg" ), "Harbour.jpg", ContentSource::Attached );

        ASSERT_TRUE( opened.has_value() ) << opened.error();
        EXPECT_EQ( opened->name, "Harbour.jpg" );
        EXPECT_EQ( opened->width, 61 );
        EXPECT_FALSE( holds( *opened, "Planted" ) ) << "the photo's details were kept";

        ASSERT_TRUE( attached.find( "a1" ).has_value() );
        EXPECT_EQ( attached.find( "a1" )->source, ContentSource::Attached );
        EXPECT_FALSE( attached.find( "a2" ).has_value() );

        attached.remove( "a1" );
        EXPECT_FALSE( attached.find( "a1" ).has_value() );
    }

    TEST( AttachedPicturesTests, WhatThePageCallsTyped_CountsAsPasted )
    {
#if !defined( _WIN32 ) && !defined( __APPLE__ )
        GTEST_SKIP() << "This system takes no pictures yet.";
#endif
        AttachedPictures attached;
        ASSERT_TRUE( attached.attach( "a1", pathOf( "plain.png" ), "", ContentSource::Typed ).has_value() );
        EXPECT_EQ( attached.find( "a1" )->source, ContentSource::Pasted );
    }

    TEST( AttachedPicturesTests, ARefusal_SaysWhichPictureAndWhy )
    {
#if !defined( _WIN32 ) && !defined( __APPLE__ )
        GTEST_SKIP() << "This system takes no pictures yet.";
#endif
        AttachedPictures attached;
        const auto large = attached.attach( "a1", pathOf( "map.png" ), "map.png", ContentSource::Attached );
        ASSERT_FALSE( large.has_value() );
        EXPECT_EQ( large.error(), "map.png is 40,000 x 40,000 pixels, which is too large to open. Make it smaller and attach it again." );
        EXPECT_FALSE( attached.find( "a1" ).has_value() );

        const auto pasted = attached.attach( "a2", pathOf( "make_pictures.py" ), "", ContentSource::Pasted );
        ASSERT_FALSE( pasted.has_value() );
        EXPECT_NE( pasted.error().find( "The picture is not a picture Mila can open" ), std::string::npos ) << pasted.error();

        const auto missing = attached.attach( "a3", pathOf( "gone.png" ), "gone.png", ContentSource::Attached );
        ASSERT_FALSE( missing.has_value() );
        EXPECT_NE( missing.error().find( "gone.png could not be read" ), std::string::npos ) << missing.error();
    }

#ifdef _WIN32
    TEST( AttachedPicturesTests, AFileOnANetworkDrive_IsNotTouched )
    {
        const auto why = whyFileIsElsewhere( L"\\\\no-such-server.invalid\\share\\photo.jpg", "photo.jpg" );
        ASSERT_TRUE( why.has_value() );
        EXPECT_EQ( *why, "photo.jpg is on a network drive. Copy it to this computer, then attach it." );
        EXPECT_FALSE( whyFileIsElsewhere( pathOf( "plain.png" ), "plain.png" ).has_value() );
    }
#elif defined( __APPLE__ )
    // Where macOS mounts home folders from a network, which is there on a Mac with none and is not a drive of its own.
    TEST( AttachedPicturesTests, AFileOnANetworkDrive_IsNotOpened )
    {
        const auto why = whyFileIsElsewhere( "/System/Volumes/Data/home", "photo.jpg" );
        ASSERT_TRUE( why.has_value() );
        EXPECT_EQ( *why, "photo.jpg is on a network drive. Copy it to this computer, then attach it." );
        EXPECT_FALSE( whyFileIsElsewhere( pathOf( "plain.png" ), "plain.png" ).has_value() );
    }
#endif
}
