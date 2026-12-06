/**
 * @file PersonRecord.cpp
 * @brief What Mila knows of the person (AssistantPersonRecord.md): entries kept said or inferred, deleted whole, and the
 *        view every chat is given.
 */

#include <gtest/gtest.h>

import std;
import nlohmann.json;
import Assistant.PersonRecord;

namespace Mila::Assistant::Tests
{
    namespace
    {
        class PersonRecordTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                folder_ = std::filesystem::temp_directory_path() / std::format( "mila-person-{}",
                    std::chrono::steady_clock::now().time_since_epoch().count() );
                std::filesystem::create_directories( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            std::filesystem::path file() const { return folder_ / "person.json"; }

            const nlohmann::json chat = { { "conversation", "conversation-1" }, { "title", "Hello" } };

        private:

            std::filesystem::path folder_;
        };
    }

    TEST_F( PersonRecordTest, AnEmptyRecordIsNoEntriesAndNoView )
    {
        const PersonRecord record( file() );

        EXPECT_TRUE( record.entries().empty() );
        EXPECT_EQ( record.promptView(), "" );
    }

    TEST_F( PersonRecordTest, AnEntryKeepsItsKindWhereItCameFromAndWhoWroteIt )
    {
        PersonRecord record( file() );
        record.add( "  Is a retired\nsoftware engineer ", "said", chat, "gemma-4-26b-a4b-it-q4_0" );

        const std::vector<nlohmann::json> entries = PersonRecord( file() ).entries();

        ASSERT_EQ( entries.size(), 1u );
        EXPECT_EQ( entries[ 0 ][ "text" ], "Is a retired software engineer" ) << "one line, trimmed";
        EXPECT_EQ( entries[ 0 ][ "kind" ], "said" );
        EXPECT_EQ( entries[ 0 ][ "from" ], chat );
        EXPECT_EQ( entries[ 0 ][ "by" ], "gemma-4-26b-a4b-it-q4_0" );
        EXPECT_TRUE( entries[ 0 ][ "id" ].get<std::string>().starts_with( "person-" ) );
        EXPECT_FALSE( entries[ 0 ][ "time" ].get<std::string>().empty() );
    }

    TEST_F( PersonRecordTest, AStatementAlreadyKeptIsNotKeptTwice )
    {
        PersonRecord record( file() );
        const nlohmann::json first = record.add( "Likes short answers", "inferred", chat, "model" );
        const nlohmann::json again = record.add( "likes short answers.", "said", chat, "model" );

        EXPECT_EQ( again[ "id" ], first[ "id" ] );
        EXPECT_EQ( record.entries().size(), 1u );
    }

    TEST_F( PersonRecordTest, ANewestFirstViewMarksWhatWasSaidAndWhatWasConcluded )
    {
        PersonRecord record( file() );
        record.add( "Is a retired software engineer", "said", chat, "model" );
        record.add( "Prefers to see the commands Mila runs", "inferred", chat, "model" );

        const std::string view = record.promptView();

        EXPECT_NE( view.find( "- (you concluded) Prefers to see the commands Mila runs.\n- (they said) Is a retired software "
            "engineer." ), std::string::npos ) << view;
    }

    TEST_F( PersonRecordTest, TheViewStopsAtItsBudgetKeepingTheNewest )
    {
        PersonRecord record( file() );
        const std::string filler( 250, 'x' );

        for ( int index = 0; index < 30; ++index )
        {
            record.add( std::format( "{} {}", index, filler ), "said", chat, "model" );
        }

        const std::string view = record.promptView();

        EXPECT_LE( view.size(), PersonRecord::kViewCharacters + 200 );
        EXPECT_NE( view.find( "29 x" ), std::string::npos ) << "the newest is shown";
        EXPECT_EQ( view.find( "- (they said) 0 x" ), std::string::npos ) << "the oldest is past the budget";
    }

    TEST_F( PersonRecordTest, ADeletedEntryIsGoneFromTheFile )
    {
        PersonRecord record( file() );
        const nlohmann::json kept = record.add( "Lives in Calgary", "said", chat, "model" );
        record.add( "Has a dog", "said", chat, "model" );

        EXPECT_TRUE( record.remove( kept[ "id" ].get<std::string>() ) );
        EXPECT_FALSE( record.remove( kept[ "id" ].get<std::string>() ) );

        std::ifstream stream( file(), std::ios::binary );
        const std::string text( ( std::istreambuf_iterator<char>( stream ) ), std::istreambuf_iterator<char>() );

        EXPECT_EQ( text.find( "Calgary" ), std::string::npos ) << "deleted means gone, not marked";
        EXPECT_EQ( record.entries().size(), 1u );
    }

    TEST_F( PersonRecordTest, AnEntryWithNoTextATooLongOneOrAnotherKindIsRefused )
    {
        PersonRecord record( file() );

        EXPECT_THROW( record.add( "  ", "said", chat, "model" ), std::invalid_argument );
        EXPECT_THROW( record.add( std::string( PersonRecord::kMostEntryCharacters + 1, 'x' ), "said", chat, "model" ), std::invalid_argument );
        EXPECT_THROW( record.add( "Has a dog", "guessed", chat, "model" ), std::invalid_argument );
        EXPECT_TRUE( record.entries().empty() );
    }
}
