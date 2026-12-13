/**
 * @file TaskPlan.cpp
 * @brief A plan's steps as update_step marks them, one call a step: finishing a step starts the next, marking a later
 *        one closes those before it, and the plan says when every step is finished (MilaAssistant.md 3.1).
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <string>

import nlohmann.json;
import Assistant.TaskPlan;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        std::string marking( int step, const char* status )
        {
            return std::string( R"({"step":)" ) + std::to_string( step ) + R"(,"status":")" + status + R"("})";
        }

        std::string statusOf( const TaskPlan& plan, std::size_t step )
        {
            return plan.toJson()[ step - 1 ][ "status" ].get<std::string>();
        }
    }

    // Todd, 2026-12-07: "Why does a plan even a grant?" -- no card; and 2026-12-12: "If the user asks for something then the
    // model should do it" -- no waiting either. The first step starts as the plan is shown: the model told to start it
    // itself had marked it done before any work.
    TEST( TaskPlan, APlanMadeStartsItsFirstStep )
    {
        TaskPlan plan;
        const std::string result = plan.make( R"({"steps":"Write main.cpp\nBuild it"})" );

        EXPECT_EQ( statusOf( plan, 1 ), "in_progress" );
        EXPECT_EQ( statusOf( plan, 2 ), "pending" );
        EXPECT_NE( result.find( "step 1 is in progress: do its work now" ), std::string::npos ) << result;
        EXPECT_EQ( result.find( "whether to start" ), std::string::npos ) << result;
    }

    // Todd's household spending run, 2026-12-13: a plan of one step showed the work twice and was never marked.
    TEST( TaskPlan, APlanOfOneStepIsRefused )
    {
        TaskPlan plan;

        EXPECT_THROW( (void)plan.make( R"({"steps":"Design and build a spending analysis app."})" ), std::runtime_error );
        EXPECT_TRUE( plan.toJson().is_null() );
    }

    // The same run: the reply ended on a refused try with its step never marked, and the step showed as under way.
    TEST( TaskPlan, AnOpenStepIsClosedAsFailed )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"Write the app\nShow it"})" );

        EXPECT_TRUE( plan.failOpenStep() );
        EXPECT_EQ( statusOf( plan, 1 ), "failed" );
        EXPECT_EQ( statusOf( plan, 2 ), "pending" );
        EXPECT_TRUE( plan.finished() );
        EXPECT_FALSE( plan.failOpenStep() ) << "no step is open now";
    }

    TEST( TaskPlan, AFailedStepStartsNothingAfterItAndEndsThePlan )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"Write main.cpp\nBuild it"})" );

        EXPECT_EQ( plan.update( marking( 1, "failed" ) ), "Step 1 is failed; 0 of 2 steps are finished." );
        EXPECT_EQ( statusOf( plan, 2 ), "pending" );
        EXPECT_TRUE( plan.finished() );
        EXPECT_THROW( (void)plan.update( marking( 1, "broken" ) ), std::runtime_error );
    }

    TEST( TaskPlan, FinishingAStepStartsTheNext )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"One\nTwo\nThree"})" );

        const std::string result = plan.update( marking( 1, "done" ) );

        EXPECT_EQ( statusOf( plan, 1 ), "done" );
        EXPECT_EQ( statusOf( plan, 2 ), "in_progress" );
        EXPECT_EQ( result, "Step 1 is done; step 2 is now in progress; 1 of 3 steps are finished." );
    }

    // Todd's tenth walk (2026-11-28): steps 6 to 8 worked through unmarked, then 16,000 tokens of "I'll mark 6 as done.
    // Then 7 as done." One call for the last step closes them.
    TEST( TaskPlan, MarkingALaterStepClosesTheOnesBeforeIt )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"One\nTwo\nThree\nFour"})" );

        const std::string result = plan.update( marking( 4, "done" ) );

        EXPECT_EQ( result, "Step 4 is done, and steps 1, 2 and 3 before it are now done too; 4 of 4 steps are finished." );
        EXPECT_TRUE( plan.finished() );
    }

    // A replay of Todd's walk 11 (2026-11-28): step 3 marked done twice started step 5 beside step 4, and the model
    // marked step 4 done for 873 rounds. One step is in progress at a time.
    TEST( TaskPlan, AStepMarkedDoneAgainStartsNothingWhileTheNextIsUnderWay )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"One\nTwo\nThree\nFour"})" );
        (void)plan.update( marking( 1, "done" ) );

        const std::string result = plan.update( marking( 1, "done" ) );

        EXPECT_EQ( statusOf( plan, 2 ), "in_progress" );
        EXPECT_EQ( statusOf( plan, 3 ), "pending" );
        EXPECT_EQ( result, "Step 1 is done; 1 of 4 steps are finished." );

        const auto under_way = std::ranges::count_if( plan.toJson(), []( const nlohmann::json& step ) { return step[ "status" ] == "in_progress"; } );
        EXPECT_EQ( under_way, 1 );
    }

    TEST( TaskPlan, StartingAStepOutOfOrderClosesOnlyTheOnesBeforeIt )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"One\nTwo\nThree"})" );

        const std::string result = plan.update( marking( 2, "in_progress" ) );

        EXPECT_EQ( statusOf( plan, 1 ), "done" );
        EXPECT_EQ( statusOf( plan, 2 ), "in_progress" );
        EXPECT_EQ( statusOf( plan, 3 ), "pending" );
        EXPECT_EQ( result, "Step 2 is in_progress, and step 1 before it is now done too; 1 of 3 steps are finished." );
    }

    TEST( TaskPlan, ASkippedStepIsKeptSkippedWhenALaterOneIsMarked )
    {
        TaskPlan plan;
        (void)plan.make( R"({"steps":"One\nTwo\nThree"})" );
        (void)plan.update( marking( 1, "skipped" ) );

        EXPECT_EQ( statusOf( plan, 2 ), "in_progress" );

        (void)plan.update( marking( 3, "done" ) );

        EXPECT_EQ( statusOf( plan, 1 ), "skipped" );
        EXPECT_EQ( statusOf( plan, 2 ), "done" );
        EXPECT_TRUE( plan.finished() );
    }

    TEST( TaskPlan, APlanIsFinishedWhenEveryStepIsDoneOrSkipped )
    {
        TaskPlan plan;
        EXPECT_FALSE( plan.finished() );

        (void)plan.make( R"({"steps":"One\nTwo"})" );
        (void)plan.update( marking( 1, "done" ) );
        EXPECT_FALSE( plan.finished() );

        (void)plan.update( marking( 2, "skipped" ) );
        EXPECT_TRUE( plan.finished() );
    }
}
