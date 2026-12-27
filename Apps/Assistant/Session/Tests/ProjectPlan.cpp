/**
 * @file ProjectPlan.cpp
 * @brief A project's one plan in its `.mila`: found again as it stood, replaced whole, moved with the project, and never
 *        read through a link or taken for Mila's when it is not (AssistantMasterSession.md 4.4).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>

import nlohmann.json;
import Assistant.ConversationSummary;
import Assistant.MilaFolder;
import Assistant.ProjectPlan;
import Assistant.TaskPlan;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        namespace fs = std::filesystem;

        class ProjectPlanTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                base = fs::temp_directory_path() / std::format( "project-plan-{}", std::chrono::steady_clock::now().time_since_epoch().count() );
                root = base / "Shed";
                fs::create_directories( root );
            }

            void TearDown() override
            {
                std::error_code error;
                fs::remove_all( base, error );
            }

            fs::path file() const
            {
                return root / ".mila" / "Plan.json";
            }

            void writeFile( const std::string& text ) const
            {
                fs::create_directories( file().parent_path() );
                std::ofstream( file(), std::ios::binary ) << text;
            }

            static ProjectPlan plan()
            {
                ProjectPlan made{ .id = "plan-1", .made = "2026-12-26T10:00:00.000Z", .updated = "2026-12-26T11:00:00.000Z",
                    .conversation = "conversation-1" };
                (void)made.steps.make( R"({"steps":"Measure the wall\nCut the boards\nPut up the shelf"})" );
                (void)made.steps.update( R"({"step":1,"status":"done"})" );

                return made;
            }

            fs::path base;
            fs::path root;
        };
    }

    TEST_F( ProjectPlanTest, IsFoundAgainAsItStood )
    {
        EXPECT_FALSE( ProjectPlan::read( root ).has_value() );
        EXPECT_FALSE( fs::exists( root / ".mila" ) ) << "looking for a plan makes nothing in the project";

        plan().write( root );
        const std::optional<ProjectPlan> found = ProjectPlan::read( root );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->id, "plan-1" );
        EXPECT_EQ( found->made, "2026-12-26T10:00:00.000Z" );
        EXPECT_EQ( found->updated, "2026-12-26T11:00:00.000Z" );
        EXPECT_EQ( found->conversation, "conversation-1" );
        EXPECT_FALSE( found->exposed );
        EXPECT_EQ( found->steps.words(), "1. [done] Measure the wall\n2. [in progress] Cut the boards\n3. [to do] Put up the shelf" );
        EXPECT_TRUE( fs::exists( root / ".mila" / ".gitignore" ) ) << "a plan stays out of the person's own repository";
    }

    TEST_F( ProjectPlanTest, IsReplacedWholeAndGoesWhenNothingIsLeftOfIt )
    {
        plan().write( root );

        ProjectPlan other{ .id = "plan-2", .exposed = true };
        (void)other.steps.make( R"({"steps":"Sand\nPaint"})" );
        other.write( root );

        ASSERT_TRUE( ProjectPlan::read( root ).has_value() );
        EXPECT_EQ( ProjectPlan::read( root )->id, "plan-2" );
        EXPECT_TRUE( ProjectPlan::read( root )->exposed );
        EXPECT_EQ( ProjectPlan::read( root )->steps.size(), 2u );
        EXPECT_EQ( std::distance( fs::directory_iterator( root / ".mila" ), fs::directory_iterator() ), 2 ) << "no file of an earlier write stays";

        (void)other.steps.change( R"({"steps":""})" );
        other.write( root );

        EXPECT_FALSE( fs::exists( file() ) );
        EXPECT_FALSE( ProjectPlan::remove( root ) );
    }

    // The folder may have come from somewhere else, or been edited by hand.
    TEST_F( ProjectPlanTest, WhatIsNotAPlanIsNoneAndOneThatDoesNotSayIsFromOutside )
    {
        for ( const char* text : { "", "not json", "[]", "{}", R"({"id":"plan-1"})", R"({"id":"plan-1","steps":[]})", R"({"id":7,"steps":[{"text":"a"}]})" } )
        {
            writeFile( text );
            EXPECT_FALSE( ProjectPlan::read( root ).has_value() ) << text;
        }

        writeFile( R"({"id":"plan-1","steps":[{"text":"a","status":"whatever"},{"status":"done"},7,{"text":"b","status":"done"}]})" );
        const std::optional<ProjectPlan> found = ProjectPlan::read( root );

        ASSERT_TRUE( found.has_value() );
        EXPECT_TRUE( found->exposed );
        EXPECT_EQ( found->steps.words(), "1. [to do] a\n2. [done] b" );
    }

    TEST_F( ProjectPlanTest, IsNeverReadThroughALink )
    {
        const fs::path other = base / "Other";
        fs::create_directories( other );
        plan().write( other );

        std::error_code refused;
        fs::create_directory_symlink( other / ".mila", root / ".mila", refused );

        if ( refused )
        {
            GTEST_SKIP() << "this account may not make links: " << refused.message();
        }

        EXPECT_FALSE( ProjectPlan::read( root ).has_value() );
        EXPECT_THROW( plan().write( root ), std::runtime_error );
        EXPECT_FALSE( ProjectPlan::remove( root ) );
        EXPECT_TRUE( ProjectPlan::read( other ).has_value() );
    }

    TEST_F( ProjectPlanTest, GoesWithTheProjectToAnotherFolder )
    {
        const fs::path other = base / "Garage";
        fs::create_directories( other );
        plan().write( root );

        EXPECT_TRUE( MilaFolder::isUnused( root ) ) << "a plan is not work put in the folder";
        EXPECT_FALSE( MilaFolder::removeUnused( root ) ) << "and is never removed with it";
        EXPECT_TRUE( ProjectPlan::read( root ).has_value() );

        ProjectPlan::move( root, other );

        EXPECT_FALSE( ProjectPlan::read( root ).has_value() );
        ASSERT_TRUE( ProjectPlan::read( other ).has_value() );
        EXPECT_EQ( ProjectPlan::read( other )->steps.finishedSteps(), 1u );
        EXPECT_TRUE( MilaFolder::removeUnused( root ) );

        ProjectPlan::move( base / "Nowhere", other );
        EXPECT_TRUE( ProjectPlan::read( other ).has_value() ) << "no plan to move leaves the one there";
    }

    TEST_F( ProjectPlanTest, IsShownWithTheChatThatLastWorkedOnIt )
    {
        const nlohmann::json own = { { "steps", 2 }, { "finished", 0 }, { "current", "Old work" } };
        const auto chat = [&own]( const char* id, const char* project )
            {
                return nlohmann::json{ { "id", id }, { "project", project }, { "progress", own }, { "plan", nlohmann::json::array() },
                    { "sessions", nlohmann::json::array( { { { "project", project }, { "progress", own } } } ) } };
            };
        nlohmann::json chats = nlohmann::json::array( { chat( "conversation-1", "shed" ), chat( "conversation-2", "shed" ), chat( "conversation-3", "garden" ) } );

        givePlan( chats, "shed", "conversation-1", plan().steps );

        EXPECT_EQ( chats[ 0 ][ "progress" ], ( nlohmann::json{ { "steps", 3 }, { "finished", 1 }, { "current", "Cut the boards" } } ) );
        EXPECT_EQ( chats[ 0 ][ "plan" ].size(), 3u );
        EXPECT_EQ( chats[ 0 ][ "sessions" ][ 0 ][ "progress" ][ "steps" ], 3 );
        EXPECT_TRUE( chats[ 1 ][ "progress" ].is_null() ) << "a project has one plan, and it is another chat's work";
        EXPECT_TRUE( chats[ 1 ][ "sessions" ][ 0 ][ "progress" ].is_null() );
        EXPECT_EQ( chats[ 2 ][ "progress" ], own ) << "another project's chat is as it was";
    }
}
