/**
 * @file DataTools.cpp
 * @brief The project's data tools (AssistantProjectApps.md 5, step 3b): records listed newest first and filtered, a
 *        record described without its content, read whole by an app and in parts by the model, searched over a project
 *        or the workspace, and an app answered only for the tools its `app.json` names.
 */

#include <gtest/gtest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

import nlohmann.json;
import Assistant.DataTools;
import Assistant.ProjectData;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class DataToolsTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                base_ = std::filesystem::temp_directory_path() / std::format( "mila_data_tools_test_{}", counter++ );
                std::filesystem::remove_all( base_ );
                running_ = base_ / "Running";
                kitchen_ = base_ / "Kitchen";
                std::filesystem::create_directories( running_ );
                std::filesystem::create_directories( kitchen_ );
                tools_.setProjects( { { "project-run", { "Running", running_ } }, { "project-kitchen", { "Kitchen", kitchen_ } } } );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( base_, ignored );
            }

            static void record( const std::filesystem::path& root, const std::string& path, nlohmann::json made, bool outside = false )
            {
                const ProjectData::Source source{ path, "abc", 10, 1, "gpx", 1 };

                ProjectData( root ).write( source, nlohmann::ordered_json{ { "from_outside", outside } }, made );
            }

            static nlohmann::json activity( const std::string& title, const std::string& start, double kilometres, nlohmann::json content = nullptr )
            {
                return { { "kind", "activity" }, { "title", title }, { "when", { { "start", start }, { "end", start } } },
                    { "summary", { { "kilometres", kilometres } } }, { "content", std::move( content ) } };
            }

            nlohmann::ordered_json ask( std::string_view project, std::string_view tool, const nlohmann::json& arguments,
                DataTools::Caller caller = DataTools::Caller::Model ) const
            {
                return tools_.answer( project, tool, arguments, caller );
            }

            void writeAppJson( const std::string& text ) const
            {
                std::filesystem::create_directories( running_ / "App" );
                std::ofstream( running_ / "App" / "app.json", std::ios::binary ) << text;
            }

            std::filesystem::path base_;
            std::filesystem::path running_;
            std::filesystem::path kitchen_;
            std::vector<std::pair<std::string, nlohmann::ordered_json>> sent_;
            DataTools tools_{ [this]( std::string_view type, nlohmann::ordered_json fields ) { sent_.emplace_back( std::string( type ), std::move( fields ) ); } };
        };

        std::vector<std::string> titles( const nlohmann::ordered_json& listed )
        {
            std::vector<std::string> found;

            for ( const auto& entry : listed[ "records" ] )
                found.push_back( entry[ "title" ].get<std::string>() );

            return found;
        }
    }

    TEST_F( DataToolsTest, RecordsAreListedNewestFirstAndFilteredByKindTimeAndWords )
    {
        record( running_, "a.gpx", activity( "Seawall loop", "2026-12-01T07:00:00.000Z", 8.2 ) );
        record( running_, "b.gpx", activity( "Long run", "2026-12-06T07:00:00.000Z", 18.0 ) );
        record( running_, "c.gpx", activity( "Hill repeats", "2026-12-04T07:00:00.000Z", 6.0 ) );
        record( running_, "family.ics", { { "kind", "calendar" }, { "title", "Family" }, { "when", { { "start", "2026-12-05" } } } } );
        record( running_, "notes.gpx", { { "kind", "route" }, { "title", "Planned route" } } );

        const nlohmann::ordered_json all = ask( "project-run", DataTools::kListName, nlohmann::json::object() );

        EXPECT_EQ( all[ "project" ], "Running" );
        EXPECT_EQ( titles( all ), ( std::vector<std::string>{ "Long run", "Family", "Hill repeats", "Seawall loop", "Planned route" } ) );
        EXPECT_EQ( all[ "records" ][ 0 ][ "summary" ][ "kilometres" ], 18.0 );
        EXPECT_EQ( all[ "records" ][ 0 ][ "id" ], ProjectData::recordId( "b.gpx" ) );

        EXPECT_EQ( titles( ask( "project-run", DataTools::kListName, { { "kind", "activity" } } ) ),
            ( std::vector<std::string>{ "Long run", "Hill repeats", "Seawall loop" } ) );

        // A date alone as `to` takes in the whole of that day; a record with no time is left out of a range.
        EXPECT_EQ( titles( ask( "project-run", DataTools::kListName, { { "from", "2026-12-02" }, { "to", "2026-12-04" } } ) ),
            ( std::vector<std::string>{ "Hill repeats" } ) );

        EXPECT_EQ( titles( ask( "project-run", DataTools::kListName, { { "words", "LOOP seawall" } } ) ), ( std::vector<std::string>{ "Seawall loop" } ) );
        EXPECT_TRUE( titles( ask( "project-run", DataTools::kListName, { { "words", "seawall run" } } ) ).empty() ) << "every word, not any";

        const nlohmann::ordered_json first = ask( "project-run", DataTools::kListName, { { "limit", 2 } } );

        EXPECT_EQ( first[ "records" ].size(), 2u );
        EXPECT_EQ( first[ "more" ], 3 );
    }

    TEST_F( DataToolsTest, ARecordIsDescribedWithoutItsContentAndSaysHowLargeThatIs )
    {
        record( running_, "a.gpx", activity( "Seawall loop", "2026-12-01T07:00:00.000Z", 8.2, { { "tracks", { 1, 2, 3 } } } ), true );

        const nlohmann::ordered_json described = ask( "project-run", DataTools::kDescribeName, { { "id", ProjectData::recordId( "a.gpx" ) } } );

        EXPECT_EQ( described[ "title" ], "Seawall loop" );
        EXPECT_EQ( described[ "original" ][ "path" ], "a.gpx" );
        EXPECT_EQ( described[ "labels" ][ "from_outside" ], true );
        EXPECT_FALSE( described.contains( "content" ) );
        EXPECT_EQ( described[ "content_characters" ], nlohmann::json( { { "tracks", { 1, 2, 3 } } } ).dump().size() );
    }

    TEST_F( DataToolsTest, AnAppReadsContentWholeAndTheModelInPartsThatJoinBackExactly )
    {
        // Large enough for several parts, with characters of two and three bytes so a cut could land inside one.
        std::string text;

        for ( int index = 0; index < 4000; ++index )
            text += std::format( "\xC3\xA9{}\xE2\x82\xAC ", index );

        record( running_, "a.gpx", activity( "Long run", "2026-12-06T07:00:00.000Z", 18.0, { { "text", text } } ) );

        const std::string id = ProjectData::recordId( "a.gpx" );
        const nlohmann::ordered_json whole = ask( "project-run", DataTools::kReadName, { { "id", id } }, DataTools::Caller::App );

        EXPECT_EQ( whole[ "content" ][ "text" ], text );

        const nlohmann::ordered_json first = ask( "project-run", DataTools::kReadName, { { "id", id } } );
        const std::size_t parts = first[ "parts" ].get<std::size_t>();
        std::string joined;

        ASSERT_GT( parts, 1u );

        for ( std::size_t part = 1; part <= parts; ++part )
        {
            const nlohmann::ordered_json read = ask( "project-run", DataTools::kReadName, { { "id", id }, { "part", part } } );
            const std::string piece = read[ "text" ].get<std::string>();

            EXPECT_LE( piece.size(), DataTools::kModelPart );
            EXPECT_NO_THROW( (void)read.dump() ) << "part " << part << " cuts a character in two";
            joined += piece;
        }

        EXPECT_EQ( nlohmann::json::parse( joined )[ "text" ], text );
        EXPECT_THROW( (void)ask( "project-run", DataTools::kReadName, { { "id", id }, { "part", parts + 1 } } ), std::invalid_argument );
    }

    TEST_F( DataToolsTest, SearchFindsWordsInContentInTheProjectOrAcrossTheWorkspace )
    {
        record( running_, "a.gpx", activity( "Long run", "2026-12-06T07:00:00.000Z", 18.0, { { "note", "Felt strong past the lighthouse at Prospect Point." } } ) );
        record( running_, "b.gpx", activity( "Easy run", "2026-12-04T07:00:00.000Z", 6.0 ) );
        record( kitchen_, "soup.csv", { { "kind", "table" }, { "title", "Soup" }, { "content", { { "rows", "lighthouse chowder" } } } } );

        const nlohmann::ordered_json here = ask( "project-run", DataTools::kSearchName, { { "words", "Lighthouse prospect" } } );

        ASSERT_EQ( here[ "matches" ].size(), 1u );
        EXPECT_EQ( here[ "matches" ][ 0 ][ "title" ], "Long run" );
        EXPECT_EQ( here[ "matches" ][ 0 ][ "project" ], "Running" );
        EXPECT_NE( here[ "matches" ][ 0 ][ "passage" ].get<std::string>().find( "lighthouse" ), std::string::npos );

        const nlohmann::ordered_json everywhere = ask( "project-run", DataTools::kSearchName, { { "words", "lighthouse" }, { "scope", "workspace" } } );

        EXPECT_EQ( everywhere[ "matches" ].size(), 2u );
        EXPECT_THROW( (void)ask( "project-run", DataTools::kSearchName, { { "words", "" } } ), std::invalid_argument );
        EXPECT_THROW( (void)ask( "project-run", DataTools::kSearchName, { { "words", "x" }, { "scope", "galaxy" } } ), std::invalid_argument );
    }

    TEST_F( DataToolsTest, ARecordIsNamedOnlyByItsIdSoNoPathLeavesTheRecords )
    {
        std::ofstream( base_ / "secret.json", std::ios::binary ) << R"({"mila_record":1,"title":"not a record"})";

        EXPECT_THROW( (void)ask( "project-run", DataTools::kDescribeName, { { "id", "../../secret" } } ), std::invalid_argument );
        EXPECT_THROW( (void)ask( "project-run", DataTools::kDescribeName, { { "id", ProjectData::recordId( "gone.gpx" ) } } ), std::invalid_argument );
        EXPECT_THROW( (void)ask( "project-none", DataTools::kListName, nlohmann::json::object() ), std::invalid_argument );
        EXPECT_THROW( (void)ask( "project-run", "delete_record", nlohmann::json::object() ), std::invalid_argument );
    }

    TEST_F( DataToolsTest, AnAppIsAnsweredOnlyForTheToolsItsAppJsonNames )
    {
        record( running_, "a.gpx", activity( "Long run", "2026-12-06T07:00:00.000Z", 18.0 ) );

        const auto call = [ & ]( std::string_view tool, std::string project = "project-run" )
            {
                sent_.clear();
                EXPECT_TRUE( tools_.handle( { { "type", "app.call" }, { "id", "c1" }, { "project", project }, { "tool", tool },
                    { "arguments", nlohmann::json::object() } } ) );
                EXPECT_EQ( sent_.size(), 1u );

                return sent_.empty() ? nlohmann::ordered_json() : sent_.front().second;
            };

        // No app.json, or one naming other tools: refused in words.
        EXPECT_TRUE( call( DataTools::kListName ).contains( "problem" ) );

        writeAppJson( R"({"name":"Running","kit":1,"tools":["list_records"]})" );

        const nlohmann::ordered_json listed = call( DataTools::kListName );

        EXPECT_EQ( listed[ "id" ], "c1" );
        ASSERT_TRUE( listed.contains( "result" ) );
        EXPECT_EQ( listed[ "result" ][ "records" ].size(), 1u );
        EXPECT_TRUE( call( DataTools::kSearchName ).contains( "problem" ) );
        EXPECT_TRUE( call( "run_command" ).contains( "problem" ) );
        EXPECT_TRUE( call( DataTools::kListName, "project-none" ).contains( "problem" ) );

        EXPECT_FALSE( tools_.handle( { { "type", "app.open" }, { "project", "project-run" } } ) );
    }
}
