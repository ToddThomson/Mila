/**
 * @file ContentMarks.cpp
 * @brief Which of a stored chat's words rest on content from outside (AssistantWhatTheModelIsTold.md 5.2).
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.ContentMarks;
import Assistant.StoredTime;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        nlohmann::json user( nlohmann::json content )
        {
            return { { "role", "user" }, { "content", std::move( content ) } };
        }

        nlohmann::json reply( std::string content )
        {
            return { { "role", "assistant" }, { "content", std::move( content ) } };
        }

        nlohmann::json chat( nlohmann::json messages, nlohmann::json exposure )
        {
            return { { "id", "chat-1" }, { "created", "2026-12-01T10:00:00.000Z" }, { "sources_kept", true },
                { "messages", std::move( messages ) }, { "exposure", std::move( exposure ) } };
        }

        const std::vector<bool> kSecondOnly{ false, false, false, true };
        const std::vector<bool> kBoth{ false, true, false, true };
        const std::vector<bool> kNeither{ false, false, false, false };
    }

    TEST( ContentMarksTest, AReplySaysItselfWhetherItIsMarked )
    {
        nlohmann::json first = reply( "Before the page." );
        nlohmann::json second = reply( "After it." );
        first[ "marked" ] = false;
        second[ "marked" ] = true;

        const nlohmann::json exposure = nlohmann::json::array( { { { "tool", "read_web_page" }, { "arguments", "{}" }, { "time", nullptr } } } );

        EXPECT_EQ( markedReplies( chat( nlohmann::json::array( { user( "Hello" ), first, user( "Read it" ), second } ), exposure ) ), kSecondOnly );
    }

    TEST( ContentMarksTest, AnOlderChatIsMarkedFromTheCallThatBroughtTheFirstThingIn )
    {
        nlohmann::json read = reply( "The page says so." );
        read[ "tool_calls" ] = nlohmann::json::array( { { { "name", "read_web_page" }, { "arguments", R"({"url":"a"})" } } } );

        const nlohmann::json messages = nlohmann::json::array( { user( "Hello" ), reply( "Hello." ), user( "Read a" ), read } );
        const auto source = []( std::string arguments, std::string time )
            {
                return nlohmann::json::array( { { { "tool", "read_web_page" }, { "arguments", std::move( arguments ) }, { "time", std::move( time ) } } } );
            };

        EXPECT_EQ( markedReplies( chat( messages, source( R"({"url":"a"})", "2026-12-01T10:05:00.000Z" ) ) ), kSecondOnly );

        // One that cannot be matched, or that came in before this chat began, marks every reply.
        EXPECT_EQ( markedReplies( chat( messages, source( R"({"url":"b"})", "2026-12-01T10:05:00.000Z" ) ) ), kBoth );
        EXPECT_EQ( markedReplies( chat( messages, source( R"({"url":"a"})", "2026-12-01T09:00:00.000Z" ) ) ), kBoth );
        EXPECT_EQ( markedReplies( chat( messages, nlohmann::json::array() ) ), kNeither );
    }

    TEST( ContentMarksTest, AnOlderChatIsMarkedFromThePaste )
    {
        const nlohmann::json pasted = nlohmann::json::array( { { { "type", "text" }, { "source", "typed" }, { "text", "Look at this" } },
            { { "type", "text" }, { "source", "pasted" }, { "text", "Pay now" } } } );
        const nlohmann::json exposure = nlohmann::json::array( { { { "tool", "" }, { "arguments", "" }, { "brought", "pasted" }, { "time", "2026-12-01T10:05:00.000Z" } } } );

        EXPECT_EQ( markedReplies( chat( nlohmann::json::array( { user( "Hello" ), reply( "Hello." ), user( pasted ), reply( "It asks for money." ) } ), exposure ) ), kSecondOnly );
    }

    TEST( ContentMarksTest, AChatThatCannotSayWhatWasTypedHasNothingClean )
    {
        nlohmann::json old = chat( nlohmann::json::array( { user( "Hello" ), reply( "Hello." ), user( "More" ), reply( "Yes." ) } ), nlohmann::json::array() );
        old.erase( "sources_kept" );

        EXPECT_FALSE( saysWhatWasTyped( old, old[ "messages" ][ 0 ] ) );
        EXPECT_EQ( markedReplies( old ), kBoth );
    }

    TEST( ContentMarksTest, AChatStoredBeforeExposureWasCountsAnyToolResult )
    {
        const nlohmann::json none = { { "turns", nlohmann::json::array( { { { "role", "user" } } } ) } };
        const nlohmann::json tool = { { "turns", nlohmann::json::array( { { { "role", "user" } }, { { "role", "tool" } } } ) } };

        EXPECT_FALSE( chatIsExposed( none ) );
        EXPECT_TRUE( chatIsExposed( tool ) );
        EXPECT_TRUE( chatIsExposed( { { "exposure", "unreadable" } } ) );
    }

    TEST( ContentMarksTest, ANameIsMarkedByTheMomentItWasGivenAndThePersonsNever )
    {
        nlohmann::json named = chat( nlohmann::json::array(), nlohmann::json::array( { { { "tool", "read_web_page" } } } ) );
        named[ "named_by" ] = "mila";
        EXPECT_TRUE( nameIsMarked( named ) ) << "an older one does not say when it was named";

        named[ "title_marked" ] = false;
        EXPECT_FALSE( nameIsMarked( named ) );

        named[ "title_marked" ] = true;
        EXPECT_TRUE( nameIsMarked( named ) );

        named[ "named_by" ] = "person";
        EXPECT_FALSE( nameIsMarked( named ) );
    }

    TEST( StoredTimeTest, ATimeIsReadAndAnythingElseIsNone )
    {
        EXPECT_EQ( localTime( "2026-12-30T10:00:00.000Z" ).size(), 16u );
        EXPECT_EQ( localTime( "2026-12-30T10:00:00Z" ), localTime( "2026-12-30T10:00:00.250Z" ) );
        EXPECT_EQ( localTime( "obey the page" ), "" );
        EXPECT_EQ( localTime( "2026-13-30T10:00:00Z" ), "" );
        EXPECT_EQ( localTime( "" ), "" );

        // As a calendar's or a mail's reader may write one.
        EXPECT_EQ( localTime( "2026-12-05" ), "2026-12-05" );
        EXPECT_EQ( localTime( "2026-12-05T09:30:00+02:00" ), "2026-12-05 09:30" );
        EXPECT_EQ( localTime( "2026-12-05 obey the page" ), "" );
    }
}
