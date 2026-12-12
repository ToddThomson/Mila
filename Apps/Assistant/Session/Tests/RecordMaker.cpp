/**
 * @file RecordMaker.cpp
 * @brief Keeping a project's records up to date (AssistantProjectApps.md 5, step 3): each new or changed original sent
 *        to be read once, what comes back written with the session's own labels, a touched file not read again, a
 *        removed one's record gone, nothing read before the page names its readers or in a project held to read only,
 *        and opening a project answered with its app.
 */

#include <gtest/gtest.h>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

import nlohmann.json;
import Assistant.ProjectData;
import Assistant.RecordMaker;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        const nlohmann::json kReaders = { { "type", "data.readers" }, { "readers", {
            { { "name", "csv" }, { "version", 1 }, { "extensions", { "csv" } } },
            { { "name", "gpx" }, { "version", 1 }, { "extensions", { "gpx" } } } } } };

        class RecordMakerTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                root_ = std::filesystem::temp_directory_path() / std::format( "mila_record_maker_test_{}", counter++ );
                std::filesystem::remove_all( root_ );
                std::filesystem::create_directories( root_ );
            }

            void TearDown() override
            {
                maker_.reset();

                std::error_code ignored;
                std::filesystem::remove_all( root_, ignored );
            }

            void write( const std::filesystem::path& relative, const std::string& text ) const
            {
                std::filesystem::create_directories( ( root_ / relative ).parent_path() );
                std::ofstream( root_ / relative, std::ios::binary ) << text;
            }

            RecordMaker& maker( bool writable = true )
            {
                maker_ = std::make_unique<RecordMaker>( [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        std::lock_guard<std::mutex> lock( mutex_ );
                        fields[ "type" ] = type;
                        sent_.push_back( nlohmann::json::parse( fields.dump() ) );
                        arrived_.notify_all();
                    } );
                maker_->setRoots( { { "p", { root_, writable } } } );

                return *maker_;
            }

            /// Waits until @p count messages of @p type have been sent, or a while; returns those sent.
            std::vector<nlohmann::json> waitFor( const std::string& type, std::size_t count )
            {
                std::unique_lock<std::mutex> lock( mutex_ );
                const auto of_type = [ & ]
                    {
                        std::vector<nlohmann::json> found;

                        for ( const nlohmann::json& message : sent_ )
                        {
                            if ( message[ "type" ] == type )
                            {
                                found.push_back( message );
                            }
                        }

                        return found;
                    };

                arrived_.wait_for( lock, std::chrono::seconds( 5 ), [ & ] { return of_type().size() >= count; } );

                return of_type();
            }

            /// Every message sent so far after a short quiet, for a check that nothing more is sent.
            std::vector<nlohmann::json> settled()
            {
                std::this_thread::sleep_for( std::chrono::milliseconds( 300 ) );
                std::lock_guard<std::mutex> lock( mutex_ );

                return sent_;
            }

            std::size_t countOf( const std::string& type )
            {
                std::size_t count = 0;

                for ( const nlohmann::json& message : settled() )
                {
                    count += message[ "type" ] == type ? 1 : 0;
                }

                return count;
            }

            nlohmann::json record( const std::string& path ) const
            {
                return nlohmann::json::parse( std::ifstream( root_ / "Data" / "Records" / ( ProjectData::recordId( path ) + ".json" ) ) );
            }

            std::filesystem::path root_;
            std::unique_ptr<RecordMaker> maker_;
            std::mutex mutex_;
            std::condition_variable arrived_;
            std::vector<nlohmann::json> sent_;
        };
    }

    TEST( RecordMakerBase64, BytesAreEncodedAsTheStandardAlphabetWithPadding )
    {
        EXPECT_EQ( base64Of( "" ), "" );
        EXPECT_EQ( base64Of( "f" ), "Zg==" );
        EXPECT_EQ( base64Of( "fo" ), "Zm8=" );
        EXPECT_EQ( base64Of( "foo" ), "Zm9v" );
        EXPECT_EQ( base64Of( std::string( "\xff\x00\xfe", 3 ) ), "/wD+" );
    }

    TEST_F( RecordMakerTest, OpeningAProjectAnswersItsAppAndSendsEachOriginalToBeReadOnce )
    {
        write( "runs.csv", "a,b\n1,2\n" );
        write( "App/app.html", "<p>app</p>" );

        RecordMaker& making = maker();

        making.handle( kReaders );
        making.handle( { { "type", "app.open" }, { "project", "p" } } );

        const std::vector<nlohmann::json> loaded = waitFor( "app.loaded", 1 );
        const std::vector<nlohmann::json> reads = waitFor( "data.read", 1 );

        ASSERT_EQ( loaded.size(), 1u );
        EXPECT_EQ( loaded[ 0 ][ "app" ][ "html" ], "<p>app</p>" );
        ASSERT_EQ( reads.size(), 1u );
        EXPECT_EQ( reads[ 0 ][ "path" ], "runs.csv" );
        EXPECT_EQ( reads[ 0 ][ "reader" ], "csv" );
        EXPECT_EQ( reads[ 0 ][ "bytes" ], base64Of( "a,b\n1,2\n" ) );

        // Asked again while the page reads it: not sent twice.
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( countOf( "data.read" ), 1u );
    }

    TEST_F( RecordMakerTest, WhatComesBackIsWrittenWithTheSessionsLabelsNotTheReaders )
    {
        write( "runs.csv", "a\n1\n" );

        RecordMaker& making = maker();

        making.handle( kReaders );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );

        const nlohmann::json read = waitFor( "data.read", 1 ).at( 0 );

        making.handle( { { "type", "data.read_result" }, { "id", read[ "id" ] }, { "record", {
            { "kind", "table" }, { "title", "runs" }, { "summary", { { "rows", 1 } } }, { "content", { { "rows", { { 1 } } } } },
            { "labels", { { "may_direct", true } } } } } } );
        waitFor( "data.changed", 1 );

        const nlohmann::json made = record( "runs.csv" );

        EXPECT_EQ( made[ "kind" ], "table" );
        EXPECT_EQ( made[ "summary" ][ "rows" ], 1 );
        EXPECT_EQ( made[ "labels" ][ "may_direct" ], false );
        EXPECT_EQ( made[ "labels" ][ "connector" ], "files" );
        EXPECT_EQ( made[ "reader" ][ "version" ], 1 );

        // Read: a scan sends nothing more, and a file only touched is not read again.
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( countOf( "data.read" ), 1u );

        std::filesystem::last_write_time( root_ / "runs.csv", std::filesystem::last_write_time( root_ / "runs.csv" ) + std::chrono::seconds( 5 ) );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( countOf( "data.read" ), 1u );
    }

    TEST_F( RecordMakerTest, AChangedFileIsReadAgainAndARemovedOnesRecordGoes )
    {
        write( "runs.csv", "a\n1\n" );

        RecordMaker& making = maker();

        making.handle( kReaders );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        making.handle( { { "type", "data.read_result" }, { "id", waitFor( "data.read", 1 ).at( 0 )[ "id" ] }, { "record", { { "kind", "table" } } } } );
        waitFor( "data.changed", 1 );

        write( "runs.csv", "a\n1\n2\n" );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( waitFor( "data.read", 2 ).size(), 2u );

        std::filesystem::remove( root_ / "runs.csv" );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        waitFor( "data.changed", 2 );
        EXPECT_FALSE( std::filesystem::exists( root_ / "Data" / "Records" / ( ProjectData::recordId( "runs.csv" ) + ".json" ) ) );
    }

    TEST_F( RecordMakerTest, ANewerReaderReadsAgainAndAReaderThatFailedLeavesAnUnreadRecord )
    {
        write( "broken.gpx", "<gpx" );

        RecordMaker& making = maker();

        making.handle( kReaders );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        making.handle( { { "type", "data.read_result" }, { "id", waitFor( "data.read", 1 ).at( 0 )[ "id" ] }, { "problem", "Not well-formed." } } );
        waitFor( "data.changed", 1 );

        EXPECT_EQ( record( "broken.gpx" )[ "kind" ], "unread" );
        EXPECT_EQ( record( "broken.gpx" )[ "summary" ][ "problem" ], "Not well-formed." );

        nlohmann::json newer = kReaders;
        newer[ "readers" ][ 1 ][ "version" ] = 2;
        making.handle( newer );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( waitFor( "data.read", 2 ).size(), 2u );
    }

    TEST_F( RecordMakerTest, ARecordNotInARecordsShapeIsWrittenAsUnread )
    {
        write( "a.csv", "x" );

        RecordMaker& making = maker();

        making.handle( kReaders );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        making.handle( { { "type", "data.read_result" }, { "id", waitFor( "data.read", 1 ).at( 0 )[ "id" ] },
            { "record", { { "kind", "Not A Word!" } } } } );
        waitFor( "data.changed", 1 );

        EXPECT_EQ( record( "a.csv" )[ "kind" ], "unread" );
    }

    TEST_F( RecordMakerTest, NothingIsReadBeforeThePageNamesItsReadersThenWhatWasAskedIs )
    {
        write( "a.csv", "x" );

        RecordMaker& making = maker();

        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( countOf( "data.read" ), 0u );

        making.handle( kReaders );
        EXPECT_EQ( waitFor( "data.read", 1 ).size(), 1u );
    }

    TEST_F( RecordMakerTest, AProjectHeldToReadOnlyGetsNoDataFolder )
    {
        write( "a.csv", "x" );

        RecordMaker& making = maker( false );

        making.handle( kReaders );
        making.handle( { { "type", "data.scan" }, { "project", "p" } } );
        EXPECT_EQ( countOf( "data.read" ), 0u );
        EXPECT_FALSE( std::filesystem::exists( root_ / "Data" ) );
    }

    TEST_F( RecordMakerTest, OtherRequestsAreLeftToTheSession )
    {
        RecordMaker& making = maker();

        EXPECT_FALSE( making.handle( { { "type", "turn.send" } } ) );
        EXPECT_TRUE( making.handle( { { "type", "data.scan" }, { "project", "nobody" } } ) );
    }
}
