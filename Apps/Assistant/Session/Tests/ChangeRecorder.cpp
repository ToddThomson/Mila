/**
 * @file ChangeRecorder.cpp
 * @brief Mila's changes to a project between two versions of it: the person's own first, a failed command's too, and the
 *        person told when a change cannot be undone (AssistantProjects.md 3.1).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

import Assistant.ChangeRecorder;
import Assistant.HistoryVersion;
import Assistant.ProjectHistory;
import Assistant.VersionOrigin;
import Mila;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using Mila::Agents::ResultOrigin;
    using Mila::Agents::ToolResult;

    namespace
    {
        namespace fs = std::filesystem;

        void write( const fs::path& path, const std::string& bytes )
        {
            fs::create_directories( path.parent_path() );
            std::ofstream( path, std::ios::binary ) << bytes;
        }

        std::string read( const fs::path& path )
        {
            std::ifstream in( path, std::ios::binary );

            return std::string( std::istreambuf_iterator<char>( in ), {} );
        }

        VersionOrigin callOf( std::string call )
        {
            return { .by_mila = true, .chat = "chat-1", .call = std::move( call ), .model = "a-model", .step = "2" };
        }

        class ChangeRecorderTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                root = fs::temp_directory_path() / std::format( "mila-change-{}", std::chrono::steady_clock::now().time_since_epoch().count() );
                fs::create_directories( root );
            }

            void TearDown() override
            {
                std::error_code error;
                fs::remove_all( root, error );
            }

            /// A tool that writes one file.
            ChangeRecorder::Change writing( const std::string& name, const std::string& bytes )
            {
                return [this, name, bytes]
                    {
                        write( root / name, bytes );

                        return ToolResult( "written", ResultOrigin::Application );
                    };
            }

            fs::path root;
            std::vector<std::string> said;
            ChangeRecorder recorder{ [this]( std::string text ) { said.push_back( std::move( text ) ); } };
        };
    }

    TEST_F( ChangeRecorderTest, ThePersonsChangesAreTheirOwnVersionBeforeEachOfMilas )
    {
        write( root / "notes.txt", "one" );
        EXPECT_EQ( recorder.run( root, callOf( "call-1" ), {}, writing( "notes.txt", "Mila's" ) ).content.text(), "written" );

        write( root / "notes.txt", "the person's again" );
        (void)recorder.run( root, callOf( "call-2" ), {}, writing( "notes.txt", "Mila's again" ) );

        ProjectHistory& history = recorder.historyOf( root );
        const std::vector<HistoryVersion> versions = history.versions( 10 );

        ASSERT_EQ( versions.size(), 4u );
        EXPECT_EQ( versions[ 0 ].origin.call, "call-2" );
        EXPECT_FALSE( versions[ 1 ].origin.by_mila );
        EXPECT_EQ( versions[ 2 ].origin.call, "call-1" );
        EXPECT_EQ( versions[ 2 ].origin.chat, "chat-1" );
        EXPECT_EQ( versions[ 2 ].origin.step, "2" );
        EXPECT_FALSE( versions[ 3 ].origin.by_mila );

        (void)history.restore( versions[ 1 ].id, {}, callOf( "call-3" ) );
        EXPECT_EQ( read( root / "notes.txt" ), "the person's again" );
        EXPECT_TRUE( said.empty() );
    }

    TEST_F( ChangeRecorderTest, AToolThatChangesNothingMakesNoVersionOfItsOwn )
    {
        write( root / "notes.txt", "one" );
        (void)recorder.run( root, callOf( "call-1" ), {}, [] { return ToolResult( "nothing to do", ResultOrigin::Application ); } );

        const std::vector<HistoryVersion> versions = recorder.historyOf( root ).versions( 10 );
        ASSERT_EQ( versions.size(), 1u );
        EXPECT_FALSE( versions[ 0 ].origin.by_mila );
    }

    TEST_F( ChangeRecorderTest, WhatAFailedToolChangedIsRecordedAndItsFailureGoesOn )
    {
        write( root / "notes.txt", "one" );

        const auto failing = [this]() -> ToolResult
            {
                fs::remove( root / "notes.txt" );

                throw std::runtime_error( "the command failed" );
            };

        try
        {
            (void)recorder.run( root, callOf( "call-1" ), {}, failing );
            ADD_FAILURE() << "the failure was lost";
        }
        catch ( const std::runtime_error& error )
        {
            EXPECT_STREQ( error.what(), "the command failed" );
        }

        const std::vector<HistoryVersion> versions = recorder.historyOf( root ).versions( 10 );
        ASSERT_EQ( versions.size(), 2u );
        EXPECT_EQ( versions[ 0 ].origin.call, "call-1" );

        (void)recorder.historyOf( root ).restore( versions[ 1 ].id, {}, {} );
        EXPECT_EQ( read( root / "notes.txt" ), "one" );
    }

    TEST_F( ChangeRecorderTest, StoppedBeforeTheChangeNothingIsChanged )
    {
        write( root / "notes.txt", "one" );
        std::stop_source stop;
        stop.request_stop();
        bool ran = false;

        EXPECT_THROW( (void)recorder.run( root, callOf( "call-1" ), stop.get_token(), [ &ran ]
            {
                ran = true;

                return ToolResult( "ran", ResultOrigin::Application );
            } ), std::runtime_error );
        EXPECT_FALSE( ran );
        EXPECT_TRUE( said.empty() ) << "stopping is what the person asked";
    }

    TEST_F( ChangeRecorderTest, AStopDuringTheChangeStillRecordsIt )
    {
        write( root / "notes.txt", "one" );
        std::stop_source stop;

        (void)recorder.run( root, callOf( "call-1" ), stop.get_token(), [ this, &stop ]
            {
                write( root / "notes.txt", "half done" );
                stop.request_stop();

                return ToolResult( "stopped", ResultOrigin::Application );
            } );

        ASSERT_EQ( recorder.historyOf( root ).versions( 10 ).size(), 2u );
    }

    TEST_F( ChangeRecorderTest, AProjectThatCannotBeSavedIsChangedAndThePersonToldOnceUntilItCanBe )
    {
        write( root / ".mila", "a file where Mila's folder goes" );

        (void)recorder.run( root, callOf( "call-1" ), {}, writing( "notes.txt", "one" ) );
        (void)recorder.run( root, callOf( "call-2" ), {}, writing( "notes.txt", "two" ) );
        EXPECT_EQ( read( root / "notes.txt" ), "two" );
        ASSERT_EQ( said.size(), 1u );
        EXPECT_NE( said[ 0 ].find( "cannot be undone" ), std::string::npos ) << said[ 0 ];

        fs::remove( root / ".mila" );
        (void)recorder.run( root, callOf( "call-3" ), {}, writing( "notes.txt", "three" ) );
        EXPECT_EQ( said.size(), 1u );
        EXPECT_EQ( recorder.historyOf( root ).versions( 10 ).size(), 2u );

        fs::remove_all( root / ".mila" );
        write( root / ".mila", "again" );
        (void)recorder.run( root, callOf( "call-4" ), {}, writing( "notes.txt", "four" ) );
        EXPECT_EQ( said.size(), 2u ) << "said again, since a version was saved in between";
    }
}
