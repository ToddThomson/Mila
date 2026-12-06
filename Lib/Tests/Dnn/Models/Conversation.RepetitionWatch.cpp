// Contract tests for the watch that finds a reply saying the same lines over (Dnn.Models.Conversation.RepetitionWatch,
// Specifications/Agents/RepetitionGuard.md 4.1).

#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <string_view>

import Mila;

namespace Mila::Tests::Dnn::Models
{
    namespace Conversation = Mila::Dnn::Conversation;

    using Conversation::ReplyEvent;
    using Conversation::Repetition;
    using Conversation::RepetitionWatch;

    namespace
    {
        std::string times( std::string_view block, int count )
        {
            std::string text;

            for ( int index = 0; index < count; ++index )
            {
                text += block;
            }

            return text;
        }

        /// Feed text on one channel, cut into pieces of `piece` bytes; the first repetition found, if any.
        std::optional<Repetition> watch( std::string_view text, ReplyEvent::Kind channel = ReplyEvent::Kind::Reasoning,
            std::size_t piece = 0 )
        {
            RepetitionWatch watcher;
            std::optional<Repetition> first;
            const std::size_t step = piece == 0 ? text.size() : piece;

            for ( std::size_t offset = 0; offset < text.size(); offset += step )
            {
                auto found = watcher.feed( { channel, text.substr( offset, step ) } );

                if ( found && !first )
                {
                    first = std::move( found );
                }
            }

            return first;
        }

        // The block Todd's run of 2026-12-01 repeated in its thinking until he stopped it.
        constexpr std::string_view kLoopBlock =
            "Wait, I'll use `write_file` for `hello.cppm`.\n"
            "`write_file` for `main.cpp`.\n"
            "`write_file` for `CMakeLists.txt`.\n"
            "`update_step` for 1.\n";
    }

    TEST( RepetitionWatch, FindsABlockSaidThreeTimes )
    {
        const std::string text = "Let me plan the files.\n" + times( kLoopBlock, 3 );
        const auto found = watch( text );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->channel, ReplyEvent::Kind::Reasoning );
        EXPECT_EQ( found->block_lines, 4u );
        EXPECT_EQ( found->repeats, 3u );
        EXPECT_EQ( found->line, "`update_step` for 1." );
        EXPECT_EQ( found->channel_bytes, text.size() );

        // The first time ends at its last line, before the newline: the rest is the block said again.
        EXPECT_EQ( found->first_time_bytes, std::string_view( "Let me plan the files.\n" ).size() + kLoopBlock.size() - 1 );
        EXPECT_EQ( text.substr( 0, found->first_time_bytes ).back(), '.' );
    }

    TEST( RepetitionWatch, TwiceIsNotALoop )
    {
        EXPECT_FALSE( watch( "Let me plan the files.\n" + times( kLoopBlock, 2 ) ).has_value() );
    }

    TEST( RepetitionWatch, ReadsTheSameHoweverTheTextIsCut )
    {
        const std::string text = "Plan.\n" + times( kLoopBlock, 3 ) + "more";
        const auto whole = watch( text );

        for ( std::size_t piece : { 1u, 3u, 17u } )
        {
            const auto cut = watch( text, ReplyEvent::Kind::Reasoning, piece );

            ASSERT_TRUE( cut.has_value() ) << piece;
            EXPECT_EQ( cut->channel_bytes, whole->channel_bytes ) << piece;
            EXPECT_EQ( cut->block_lines, whole->block_lines ) << piece;
        }
    }

    TEST( RepetitionWatch, ALineCountsOnlyOnceItEnds )
    {
        // The third time is not yet a line: its newline has not arrived.
        const std::string text = times( "I'll mark 6 as done, then 7 as done.\n", 2 ) + "I'll mark 6 as done, then 7 as done.";

        EXPECT_FALSE( watch( text ).has_value() );
    }

    TEST( RepetitionWatch, TrimsLinesAndSkipsBlankOnes )
    {
        const std::string text = "  Actually, I'll do it now.\n\n\tActually, I'll do it now.  \r\n\nActually, I'll do it now.\n";
        const auto found = watch( text );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->block_lines, 1u );
    }

    TEST( RepetitionWatch, AShortLineMustRepeatSixteenTimes )
    {
        // Fewer than 16 characters: a run of closing braces in drafted code is not a loop; "thought" a line is.
        EXPECT_FALSE( watch( times( "}\n", 15 ) ).has_value() );
        EXPECT_FALSE( watch( times( "thought\n", 15 ) ).has_value() );

        const auto found = watch( times( "thought\n", 16 ) );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->repeats, 16u );
    }

    TEST( RepetitionWatch, BlocksOfMoreThanSixteenLinesAreNotWatched )
    {
        std::string block;

        for ( int line = 0; line < 17; ++line )
        {
            block += "Step " + std::to_string( line ) + " of the plan is written now.\n";
        }

        EXPECT_FALSE( watch( times( block, 3 ) ).has_value() );
    }

    // Phase 1, run 48: two wordings of one line taking turns make a cycle of ten lines.
    TEST( RepetitionWatch, FindsTwoWordingsTakingTurns )
    {
        const std::string shared = "Actually, I'll just do it.\nActually, I'll do:\n1. `update_step(step=1, status=\"done\")`\n"
            "2. `write_file(path=\"main.cpp\", content=\"import hello;\")`\n";
        const std::string cycle = shared + "Wait, I'll also `list_folder` to check.\n"
            + shared + "Wait, I'll also `list_folder` in my response.\n";

        const auto found = watch( times( cycle, 3 ) );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->block_lines, 10u );
    }

    TEST( RepetitionWatch, WatchesTheAnswerApartFromTheReasoning )
    {
        RepetitionWatch watcher;
        const std::string line = "I have written the following files for you.\n";

        // Two in the reasoning and one in the answer are not three in a row on either.
        EXPECT_FALSE( watcher.feed( { ReplyEvent::Kind::Reasoning, times( line, 2 ) } ).has_value() );
        EXPECT_FALSE( watcher.feed( { ReplyEvent::Kind::Answer, line } ).has_value() );

        const auto found = watcher.feed( { ReplyEvent::Kind::Answer, times( line, 2 ) } );

        ASSERT_TRUE( found.has_value() );
        EXPECT_EQ( found->channel, ReplyEvent::Kind::Answer );
    }

    TEST( RepetitionWatch, FindsEachChannelOnce )
    {
        RepetitionWatch watcher;

        EXPECT_TRUE( watcher.feed( { ReplyEvent::Kind::Reasoning, times( kLoopBlock, 3 ) } ).has_value() );
        EXPECT_FALSE( watcher.feed( { ReplyEvent::Kind::Reasoning, times( kLoopBlock, 3 ) } ).has_value() );
        EXPECT_TRUE( watcher.feed( { ReplyEvent::Kind::Answer, times( kLoopBlock, 3 ) } ).has_value() );
    }

    TEST( RepetitionWatch, IgnoresEveryOtherEvent )
    {
        RepetitionWatch watcher;

        for ( int time = 0; time < 20; ++time )
        {
            EXPECT_FALSE( watcher.feed( { ReplyEvent::Kind::ToolCallOpened, {} } ).has_value() );
            EXPECT_FALSE( watcher.feed( { ReplyEvent::Kind::ReasoningClosed, {} } ).has_value() );
        }
    }
}
