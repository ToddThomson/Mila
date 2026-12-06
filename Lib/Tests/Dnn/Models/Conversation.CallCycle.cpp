// Contract tests for finding the same calls made round after round with nothing changing
// (Dnn.Models.Conversation.CallCycle, Specifications/Agents/RepetitionGuard.md 4.2).

#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Models
{
    namespace Conversation = Mila::Dnn::Conversation;

    using Conversation::Role;
    using Conversation::Turn;
    using Conversation::repeatedCallRun;

    namespace
    {
        void round( std::vector<Turn>& turns, std::string name, std::string arguments, std::string result )
        {
            turns.push_back( { Role::Assistant, {}, { { name, std::move( arguments ) } } } );
            turns.push_back( { Role::Tool, std::move( result ), {}, std::move( name ) } );
        }

        std::vector<Turn> asked()
        {
            return { { Role::User, "Make a HelloWorld project." } };
        }

        const std::string kWrite = R"({"path":"hello.cppm","content":"export module hello;"})";
    }

    // Replay 28: the same write, the same result, three times.
    TEST( CallCycle, FindsTheSameCallAndResultThreeTimes )
    {
        std::vector<Turn> turns = asked();

        round( turns, "write_file", kWrite, "Replaced 'hello.cppm' (20 bytes)." );
        round( turns, "write_file", kWrite, "Replaced 'hello.cppm' (20 bytes)." );
        EXPECT_FALSE( repeatedCallRun( turns ).has_value() ) << "twice is not a loop";

        round( turns, "write_file", kWrite, "Replaced 'hello.cppm' (20 bytes)." );
        const auto found = repeatedCallRun( turns );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->rounds, 1u );
        EXPECT_EQ( found->repeats, 3u );
        EXPECT_EQ( found->tool, "write_file" );
    }

    TEST( CallCycle, ComparesArgumentsAsParsedJson )
    {
        std::vector<Turn> turns = asked();

        round( turns, "write_file", R"({"path":"a","content":"x"})", "ok" );
        round( turns, "write_file", R"({"content":"x","path":"a"})", "ok" );
        round( turns, "write_file", R"({ "path": "a", "content": "x" })", "ok" );

        EXPECT_TRUE( repeatedCallRun( turns ).has_value() );
    }

    // Polling: the same call, its result changing.
    TEST( CallCycle, AChangingResultIsProgress )
    {
        std::vector<Turn> turns = asked();

        round( turns, "run_command", R"({"command":"cmake --build build"})", "[1/3] Building" );
        round( turns, "run_command", R"({"command":"cmake --build build"})", "[2/3] Building" );
        round( turns, "run_command", R"({"command":"cmake --build build"})", "[3/3] Linking" );

        EXPECT_FALSE( repeatedCallRun( turns ).has_value() );
    }

    // Walk 11: three rounds a cycle, the commit's hash new each time and the other two results the same.
    TEST( CallCycle, FindsACycleOfThreeRoundsWithOneResultUnchanged )
    {
        std::vector<Turn> turns = asked();

        for ( const std::string hash : { "8cc1e17", "09a16a6", "4b2f0c3" } )
        {
            round( turns, "update_step", R"({"status":"done","step":5})", "Step 5 is done; 5 of 6 steps are finished." );
            round( turns, "write_file", R"({"path":".git/COMMIT_EDITMSG","content":"First commit"})", "Replaced '.git/COMMIT_EDITMSG' (12 bytes)." );
            round( turns, "run_command", R"({"command":"git commit --amend --no-edit"})", "[master " + hash + "] First commit" );
        }

        const auto found = repeatedCallRun( turns );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->rounds, 3u );
        EXPECT_EQ( found->tool, "run_command" );
    }

    // rec-1: builds between edits are not a cycle.
    TEST( CallCycle, RebuildsBetweenDifferentEditsAreNot )
    {
        std::vector<Turn> turns = asked();

        for ( int edit = 0; edit < 3; ++edit )
        {
            round( turns, "edit_file", R"({"path":"main.cpp","new_text":"version )" + std::to_string( edit ) + R"("})", "Edited 'main.cpp'." );
            round( turns, "run_command", R"({"command":"cmake --build build"})", "Exit code: 1" );
        }

        EXPECT_FALSE( repeatedCallRun( turns ).has_value() );
    }

    TEST( CallCycle, OnlyTheCurrentResponseCounts )
    {
        std::vector<Turn> turns = asked();

        round( turns, "list_folder", R"({"path":"."})", "main.cpp" );
        round( turns, "list_folder", R"({"path":"."})", "main.cpp" );
        turns.push_back( { Role::Assistant, "Here are the files." } );
        turns.push_back( { Role::User, "And again?" } );
        round( turns, "list_folder", R"({"path":"."})", "main.cpp" );

        EXPECT_FALSE( repeatedCallRun( turns ).has_value() );
    }

    TEST( CallCycle, OnlyACycleEndingAtTheLastRoundCounts )
    {
        std::vector<Turn> turns = asked();

        for ( int time = 0; time < 3; ++time )
            round( turns, "write_file", kWrite, "Replaced 'hello.cppm' (20 bytes)." );

        round( turns, "run_command", R"({"command":"cmake --build build"})", "Exit code: 0" );

        EXPECT_FALSE( repeatedCallRun( turns ).has_value() ) << "the model left the loop";
    }

    TEST( CallCycle, CyclesOfMoreThanFourRoundsAreNotWatched )
    {
        std::vector<Turn> turns = asked();

        for ( int time = 0; time < 3; ++time )
        {
            for ( int step = 0; step < 5; ++step )
                round( turns, "update_step", R"({"step":)" + std::to_string( step ) + "}", "ok" );
        }

        EXPECT_FALSE( repeatedCallRun( turns ).has_value() );
    }
}
