/**
 * @file Journal.cpp
 * @brief A node's journal keeps every entry in one envelope, brings older lines to it once, and a deletion forgets the
 *        name of what went while the entry keeps its kind and time (AssistantWorkspaceNodes.md 3,
 *        AssistantInterface.md 8, *Deleting is designed in*).
 */

#include <gtest/gtest.h>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

import nlohmann.json;
import Assistant.Journal;
import Assistant.StoreFile;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class JournalTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static std::atomic<int> counter{ 0 };

                folder_ = std::filesystem::temp_directory_path() / std::format( "mila_journal_test_{}", counter++ );
                std::filesystem::remove_all( folder_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( folder_, ignored );
            }

            Journal journal( const char* name = "history.jsonl" ) const
            {
                return Journal( folder_ / name );
            }

            std::filesystem::path folder_;
        };

        /// An event as the app records it, in the envelope.
        nlohmann::json fact( nlohmann::json event )
        {
            completeAsAppFact( event );

            return event;
        }

        const nlohmann::json kMadeEvent = { { "time", "2026-11-19T10:00:00.000Z" }, { "who", "you" }, { "kind", "project.made" },
            { "project", "project-a" }, { "name", "Kyoto in November" } };

        const nlohmann::json kFolderEvent = { { "time", "2026-11-19T10:01:00.000Z" }, { "who", "you" },
            { "kind", "project.folder_added" }, { "project", "project-a" }, { "path", "D:\\Trips" }, { "access", "read" } };

        const nlohmann::json kMovedEvent = { { "time", "2026-11-19T10:02:00.000Z" }, { "who", "you" }, { "kind", "chat.moved" },
            { "conversation", "conversation-c" }, { "name", "Plan a three-day trip" }, { "project", "project-a" },
            { "from", "project-b" } };
    }

    TEST_F( JournalTest, EntriesAreReadInTheOrderTheyHappened )
    {
        const nlohmann::json made = fact( kMadeEvent );
        const nlohmann::json moved = fact( kMovedEvent );

        journal().append( made );
        journal().append( moved );

        const auto entries = journal().read();

        ASSERT_EQ( entries.size(), 2u );
        EXPECT_EQ( entries[ 0 ], made );
        EXPECT_EQ( entries[ 1 ], moved );
    }

    TEST_F( JournalTest, AnAppsFactCarriesTheWholeEnvelopeAndKeepsWhatItHad )
    {
        nlohmann::json entry = kMadeEvent;
        entry[ "standing" ] = "said";
        completeAsAppFact( entry );

        EXPECT_FALSE( envelopeProblem( entry ).has_value() );
        EXPECT_TRUE( entry[ "id" ].get<std::string>().starts_with( "entry-" ) );
        EXPECT_TRUE( isStoreIdentifier( entry[ "id" ].get<std::string>() ) );
        EXPECT_EQ( entry[ "by" ], "app" );
        EXPECT_EQ( entry[ "standing" ], "said" ) << "a standing the entry had was replaced";
        EXPECT_EQ( entry[ "exposed" ], false );
        EXPECT_EQ( entry[ "rests_on" ], nlohmann::json::array() );
        EXPECT_EQ( entry[ "who" ], "you" ) << "the body was changed";
    }

    TEST_F( JournalTest, AnEntryOutsideTheEnvelopeIsRefusedAndNothingIsWritten )
    {
        const nlohmann::json whole = fact( kMadeEvent );

        for ( const char* field : { "id", "time", "by", "kind", "standing", "exposed", "rests_on" } )
        {
            nlohmann::json missing = whole;
            missing.erase( field );

            EXPECT_TRUE( envelopeProblem( missing ).has_value() ) << field;
            EXPECT_THROW( journal().append( missing ), std::invalid_argument ) << field;
        }

        nlohmann::json unknown = whole;
        unknown[ "standing" ] = "rumour";
        EXPECT_THROW( journal().append( unknown ), std::invalid_argument );

        nlohmann::json single = whole;
        single[ "rests_on" ] = "conversation-c";
        EXPECT_THROW( journal().append( single ), std::invalid_argument );

        EXPECT_FALSE( std::filesystem::exists( journal().path() ) );
    }

    TEST_F( JournalTest, AFreeKindNoOneDesignedIsKept )
    {
        const nlohmann::json entry = fact( { { "time", "2026-12-09T10:00:00.000Z" }, { "kind", "a kind of its own" },
            { "anything", { 1, 2, 3 } } } );

        journal().append( entry );

        EXPECT_EQ( journal().read().at( 0 ), entry );
    }

    TEST_F( JournalTest, ALineCutShortIsSkippedAndTheRestAreRead )
    {
        const nlohmann::json made = fact( kMadeEvent );

        journal().append( made );
        std::ofstream( journal().path(), std::ios::binary | std::ios::app ) << "{\"time\":\"2026-11";

        const auto entries = journal().read();

        ASSERT_EQ( entries.size(), 1u );
        EXPECT_EQ( entries[ 0 ], made );
    }

    TEST_F( JournalTest, LinesWrittenBeforeTheEnvelopeAreBroughtToItOnceAsTheAppsFacts )
    {
        appendStoreLine( journal().path(), kMadeEvent );
        appendStoreLine( journal().path(), kMovedEvent );

        ASSERT_TRUE( journal().upgrade() );

        const auto entries = journal().read();

        ASSERT_EQ( entries.size(), 2u );

        for ( const nlohmann::json& entry : entries )
        {
            EXPECT_FALSE( envelopeProblem( entry ).has_value() ) << entry.dump();
            EXPECT_EQ( entry[ "by" ], "app" );
            EXPECT_EQ( entry[ "standing" ], "fact" );
        }

        EXPECT_EQ( entries[ 0 ][ "name" ], "Kyoto in November" ) << "the body was changed";
        EXPECT_TRUE( entries[ 0 ][ "id" ].get<std::string>().starts_with( "entry-20261119100000-" ) );

        const auto written = std::filesystem::last_write_time( journal().path() );

        EXPECT_FALSE( journal().upgrade() ) << "a journal in the envelope was rewritten";
        EXPECT_EQ( std::filesystem::last_write_time( journal().path() ), written );
        EXPECT_EQ( journal().read(), entries );
    }

    TEST_F( JournalTest, AnEventKeptInTwoJournalsHasOneIdInBoth )
    {
        appendStoreLine( journal( "a.jsonl" ).path(), kMovedEvent );
        appendStoreLine( journal( "b.jsonl" ).path(), kMadeEvent );
        appendStoreLine( journal( "b.jsonl" ).path(), kMovedEvent );

        journal( "a.jsonl" ).upgrade();
        journal( "b.jsonl" ).upgrade();

        const nlohmann::json in_a = journal( "a.jsonl" ).read().at( 0 );
        const nlohmann::json in_b = journal( "b.jsonl" ).read().at( 1 );

        EXPECT_EQ( in_a, in_b );
        EXPECT_NE( in_a[ "id" ], journal( "b.jsonl" ).read().at( 0 )[ "id" ] );
    }

    TEST_F( JournalTest, ADeletedChatLeavesItsEntriesWithoutItsIdOrTitle )
    {
        journal().append( fact( kMovedEvent ) );
        journal().forget( "conversation-c" );

        const nlohmann::json entry = journal().read().at( 0 );

        EXPECT_EQ( entry[ "kind" ], "chat.moved" );
        EXPECT_EQ( entry[ "time" ], kMovedEvent[ "time" ] );
        EXPECT_FALSE( entry.contains( "conversation" ) );
        EXPECT_FALSE( entry.contains( "name" ) );
        EXPECT_EQ( entry[ "project" ], "project-a" );
        EXPECT_FALSE( envelopeProblem( entry ).has_value() ) << "forgetting broke the envelope";
    }

    TEST_F( JournalTest, ADeletedProjectLeavesItsEntriesWithoutItsNameFolderOrRecord )
    {
        nlohmann::json made = kMadeEvent;
        made[ "record" ] = { { "id", "project-a" }, { "name", "Kyoto in November" } };

        nlohmann::json folder = kFolderEvent;
        folder[ "changes" ] = { { "root", { { "path", "D:\\Trips" } } } };

        journal().append( fact( made ) );
        journal().append( fact( folder ) );
        journal().append( fact( kMovedEvent ) );
        journal().forget( "project-a" );

        const auto entries = journal().read();

        ASSERT_EQ( entries.size(), 3u );
        EXPECT_FALSE( entries[ 0 ].contains( "project" ) );
        EXPECT_FALSE( entries[ 0 ].contains( "name" ) );
        EXPECT_FALSE( entries[ 0 ].contains( "record" ) );
        EXPECT_FALSE( entries[ 1 ].contains( "path" ) );
        EXPECT_FALSE( entries[ 1 ].contains( "changes" ) );
        EXPECT_EQ( entries[ 1 ][ "kind" ], "project.folder_added" );

        // The chat that moved is still there to name; only the project it moved into is forgotten.
        EXPECT_FALSE( entries[ 2 ].contains( "project" ) );
        EXPECT_EQ( entries[ 2 ][ "name" ], "Plan a three-day trip" );
        EXPECT_EQ( entries[ 2 ][ "from" ], "project-b" );
    }

    TEST_F( JournalTest, AProjectPlacedWithinADeletedOneNoLongerNamesIt )
    {
        const nlohmann::json placed = fact( { { "time", "2026-12-09T10:00:00.000Z" }, { "who", "you" }, { "kind", "project.placed" },
            { "project", "project-running" }, { "name", "Running" }, { "within", "project-health" }, { "within_name", "Health" },
            { "from_within", nullptr }, { "changes", { { "within", "project-health" } } } } );

        journal().append( placed );
        journal().forget( "project-health" );

        const nlohmann::json entry = journal().read().at( 0 );

        EXPECT_TRUE( entry[ "within" ].is_null() );
        EXPECT_FALSE( entry.contains( "within_name" ) );
        EXPECT_TRUE( entry[ "changes" ][ "within" ].is_null() );
        EXPECT_EQ( entry[ "project" ], "project-running" );
        EXPECT_EQ( entry[ "name" ], "Running" );
    }

    TEST_F( JournalTest, AProjectAChatCameFromIsForgottenAsWell )
    {
        journal().append( fact( kMovedEvent ) );
        journal().forget( "project-b" );

        const nlohmann::json entry = journal().read().at( 0 );

        EXPECT_FALSE( entry.contains( "from" ) );
        EXPECT_EQ( entry[ "project" ], "project-a" );
        EXPECT_EQ( entry[ "name" ], "Plan a three-day trip" );
    }

    TEST_F( JournalTest, ForgettingWhatNoEntryNamesLeavesTheFileAsItWas )
    {
        const nlohmann::json made = fact( kMadeEvent );

        journal().append( made );

        const auto written = std::filesystem::last_write_time( journal().path() );

        journal().forget( "conversation-other" );

        EXPECT_EQ( std::filesystem::last_write_time( journal().path() ), written );
        EXPECT_EQ( journal().read().at( 0 ), made );
    }
}
