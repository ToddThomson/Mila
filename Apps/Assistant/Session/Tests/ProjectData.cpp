/**
 * @file ProjectData.cpp
 * @brief A project's data on disk (AssistantProjectApps.md 4.2, 5, 6): the files connector's walk -- only files a
 *        reader takes, never Mila's own folders, `.git`, `.mila` or what the ignore rules leave out -- a record written,
 *        read back, brought up to date and removed, and the project's app read from its `App/`.
 */

#include <gtest/gtest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <set>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.Connector;
import Assistant.FilesConnector;
import Assistant.ProjectApp;
import Assistant.ProjectData;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        class ProjectDataTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                root_ = std::filesystem::temp_directory_path() / std::format( "mila_project_data_test_{}", counter++ );
                std::filesystem::remove_all( root_ );
                std::filesystem::create_directories( root_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( root_, ignored );
            }

            void write( const std::filesystem::path& relative, const std::string& text = "x" ) const
            {
                std::filesystem::create_directories( ( root_ / relative ).parent_path() );
                std::ofstream( root_ / relative, std::ios::binary ) << text;
            }

            std::vector<std::string> walked( const std::set<std::string, std::less<>>& extensions ) const
            {
                std::vector<std::string> paths;

                for ( const Connector::Original& original : FilesConnector( root_ ).originals( extensions ) )
                {
                    paths.push_back( original.path );
                }

                return paths;
            }

            std::filesystem::path root_;
        };
    }

    TEST_F( ProjectDataTest, TheWalkFindsOnlyFilesAReaderTakesAndNeverMilasOwnFolders )
    {
        write( "runs/one.gpx" );
        write( "runs/TWO.GPX" );
        write( "notes.txt" );
        write( "calendar.ics" );
        write( "Data/Records/old.gpx" );
        write( "App/app.gpx" );
        write( "Sessions/s.gpx" );
        write( ".mila/x.gpx" );
        write( ".git/y.gpx" );
        write( "build/z.gpx" );
        write( ".gitignore", "build/\n" );
        write( "deep/Data/kept.gpx" );

        EXPECT_EQ( walked( { "gpx", "ics" } ), ( std::vector<std::string>{ "calendar.ics", "deep/Data/kept.gpx", "runs/TWO.GPX", "runs/one.gpx" } ) );
        EXPECT_EQ( walked( { "csv" } ), std::vector<std::string>{} );
    }

    TEST_F( ProjectDataTest, AFileLargerThanAnOriginalMayBeIsLeftOut )
    {
        write( "big.csv", std::string( kLargestOriginal + 1, 'a' ) );
        write( "small.csv", "a,b\n1,2\n" );

        EXPECT_EQ( walked( { "csv" } ), std::vector<std::string>{ "small.csv" } );
    }

    TEST_F( ProjectDataTest, AnOriginalsBytesAreReadWholeAndNothingOutsideTheRootIs )
    {
        write( "a.csv", std::string( "x\0y", 3 ) );

        const FilesConnector files( root_ );

        EXPECT_EQ( files.bytesOf( "a.csv" ), std::string( "x\0y", 3 ) );
        EXPECT_FALSE( files.bytesOf( "../outside.csv" ).has_value() );
        EXPECT_FALSE( files.bytesOf( ".mila/x.csv" ).has_value() );
        EXPECT_FALSE( files.bytesOf( "missing.csv" ).has_value() );
    }

    TEST_F( ProjectDataTest, ARecordsLabelsAreTheConnectorsAndMailIsSomeoneElsesWriting )
    {
        const FilesConnector files( root_ );

        EXPECT_EQ( files.labelsFor( "table" ).dump(), R"({"connector":"files","from_outside":false,"may_direct":false})" );
        EXPECT_EQ( files.labelsFor( "mail" )[ "from_outside" ], true );
    }

    TEST_F( ProjectDataTest, ARecordIsWrittenWithItsContentBesideItAndReadBack )
    {
        const ProjectData data( root_ );
        const ProjectData::Source source{ "runs/one.gpx", "abc", 42, 1000, "gpx", 1 };

        data.write( source, { { "connector", "files" } }, { { "kind", "activity" }, { "title", "Seawall" },
            { "summary", { { "kilometres", 5.2 } } }, { "content", { { "points", { 1, 2, 3 } } } } } );

        const std::string id = ProjectData::recordId( "runs/one.gpx" );
        const nlohmann::json record = nlohmann::json::parse( std::ifstream( root_ / "Data" / "Records" / ( id + ".json" ) ) );
        const nlohmann::json content = nlohmann::json::parse( std::ifstream( root_ / "Data" / "Records" / ( id + ".content.json" ) ) );

        EXPECT_EQ( id.size(), 32u );
        EXPECT_EQ( record[ "original" ][ "path" ], "runs/one.gpx" );
        EXPECT_EQ( record[ "reader" ][ "name" ], "gpx" );
        EXPECT_EQ( record[ "labels" ][ "connector" ], "files" );
        EXPECT_EQ( record[ "kind" ], "activity" );
        EXPECT_EQ( record[ "content" ], id + ".content.json" );
        EXPECT_EQ( content[ "points" ].size(), 3u );

        const auto held = data.held();

        ASSERT_EQ( held.size(), 1u );
        EXPECT_EQ( held.at( "runs/one.gpx" ).sha256, "abc" );
        EXPECT_EQ( held.at( "runs/one.gpx" ).version, 1 );

        data.touch( "runs/one.gpx", 2000 );
        EXPECT_EQ( data.held().at( "runs/one.gpx" ).modified, 2000 );

        data.remove( "runs/one.gpx" );
        EXPECT_TRUE( data.held().empty() );
        EXPECT_FALSE( std::filesystem::exists( root_ / "Data" / "Records" / ( id + ".content.json" ) ) );
    }

    TEST_F( ProjectDataTest, AReaderCannotWriteTheHeaderAndAFileNotNamedForItsOriginalIsNotARecord )
    {
        const ProjectData data( root_ );

        data.write( { "a.csv", "abc", 1, 1, "csv", 1 }, { { "connector", "files" } },
            { { "kind", "table" }, { "labels", { { "may_direct", true } } }, { "original", { { "path", "elsewhere" } } } } );

        const nlohmann::json record = nlohmann::json::parse( std::ifstream( root_ / "Data" / "Records" / ( ProjectData::recordId( "a.csv" ) + ".json" ) ) );

        EXPECT_EQ( record[ "labels" ].dump(), R"({"connector":"files"})" );
        EXPECT_EQ( record[ "original" ][ "path" ], "a.csv" );

        write( "Data/Records/planted.json", R"({"mila_record":1,"original":{"path":"b.csv"}})" );
        EXPECT_EQ( data.held().size(), 1u );
    }

    TEST_F( ProjectDataTest, AProjectsAppIsItsAppFolderNamedByAppJsonOrItsFolder )
    {
        EXPECT_TRUE( readProjectApp( root_ ).is_null() );
        EXPECT_TRUE( projectAppName( root_ ).is_null() );
        write( "App/app.json", R"({"name":"Running","kit":1})" );
        EXPECT_TRUE( projectAppName( root_ ).is_null() ) << "an app.json with no document is no app";
        std::filesystem::remove( root_ / "App" / "app.json" );

        write( "App/app.html", "<p>hi</p>" );
        EXPECT_EQ( projectAppName( root_ ), root_.filename().string() );

        const nlohmann::json unnamed = readProjectApp( root_ );

        EXPECT_EQ( unnamed[ "html" ], "<p>hi</p>" );
        EXPECT_EQ( unnamed[ "name" ], root_.filename().string() );
        EXPECT_TRUE( unnamed[ "kit" ].is_null() );

        write( "App/app.json", R"({"name":"Running","kit":1})" );
        EXPECT_EQ( readProjectApp( root_ )[ "name" ], "Running" );
        EXPECT_EQ( projectAppName( root_ ), "Running" );
        EXPECT_EQ( readProjectApp( root_ )[ "kit" ], 1 );

        write( "App/app.json", R"({"name":42,"kit":"one"})" );
        EXPECT_EQ( readProjectApp( root_ )[ "name" ], root_.filename().string() );
        EXPECT_TRUE( readProjectApp( root_ )[ "kit" ].is_null() );
    }
}
