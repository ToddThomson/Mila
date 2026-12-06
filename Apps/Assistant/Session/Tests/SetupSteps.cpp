/**
 * @file SetupSteps.cpp
 * @brief What the setup has to accomplish is the app's: kept with its chat and never as a plan, read by the workspace for
 *        an unfinished setup, and finished once its one question is answered or skipped (AssistantOnboarding.md 4.4,
 *        AssistantPersonRecord.md 6).
 */

#include <gtest/gtest.h>
#include <string>

import nlohmann.json;
import Assistant.SetupSteps;
import Assistant.ConversationSummary;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using Step = SetupSteps::Step;

    TEST( SetupStepsTest, AFreshSetupHasItsQuestionPending )
    {
        const SetupSteps steps = SetupSteps::fresh();

        EXPECT_TRUE( steps.pending( Step::Name ) );
        EXPECT_FALSE( steps.finished() );
    }

    // The greeting asks only the name (Todd, 2026-12-06): what Mila knows of the person beyond it is learned in chats.
    TEST( SetupStepsTest, TheSetupIsFinishedOnceTheNameIsAnsweredOrSkipped )
    {
        SetupSteps answered = SetupSteps::fresh();
        answered.done( Step::Name, "Sam" );
        EXPECT_TRUE( answered.finished() );

        SetupSteps skipped = SetupSteps::fresh();
        skipped.skip( Step::Name );
        EXPECT_TRUE( skipped.finished() ) << "a skip is an answer";
    }

    TEST( SetupStepsTest, ObjectivesSurviveBeingStoredWithWhatWasSaid )
    {
        SetupSteps steps = SetupSteps::fresh();
        steps.done( Step::Name, "Sam" );

        const nlohmann::json stored = steps.toJson();
        ASSERT_EQ( stored.size(), 1u );
        EXPECT_EQ( stored[ 0 ][ "objective" ], "What to call you" );
        EXPECT_EQ( stored[ 0 ][ "status" ], "done" );
        EXPECT_EQ( stored[ 0 ][ "said" ], "Sam" );

        const SetupSteps read = SetupSteps::fromJson( stored );
        EXPECT_FALSE( read.pending( Step::Name ) );
        EXPECT_EQ( read.toJson(), stored );
    }

    TEST( SetupStepsTest, AnythingElseStoredIsAFreshStart )
    {
        const nlohmann::json plan = nlohmann::json::array( { { { "text", "Write the parser" }, { "status", "done" } } } );

        EXPECT_EQ( SetupSteps::fromJson( plan ).toJson(), SetupSteps::fresh().toJson() );
        EXPECT_EQ( SetupSteps::fromJson( nullptr ).toJson(), SetupSteps::fresh().toJson() );
        EXPECT_TRUE( SetupSteps::outstandingIn( nullptr ).is_null() ) << "a chat that is not the setup's has none";

        // Until 2026-12-06 the setup also asked about the person and what they wanted help with.
        nlohmann::json earlier = SetupSteps::fresh().toJson();
        earlier.push_back( { { "objective", "About you, and what you would like help with" }, { "status", "pending" }, { "said", "" } } );
        EXPECT_TRUE( SetupSteps::outstandingIn( earlier ).is_null() ) << "an earlier build's objectives are not flagged";
    }

    // What the workspace reads of the setup's chat: what is still to accomplish, for its Needs you card, and nothing of a
    // plan, since the setup is not one.
    TEST( SetupStepsTest, TheWorkspaceReadsWhatTheSetupHasStillToAccomplishAndNoPlan )
    {
        SetupSteps steps = SetupSteps::fresh();

        const nlohmann::json unfinished = summarizeConversation( { { "setup", steps.toJson() }, { "messages", nlohmann::json::array() } } );
        EXPECT_EQ( unfinished[ "setup" ], nlohmann::json::array( { "What to call you" } ) );
        EXPECT_TRUE( unfinished[ "progress" ].is_null() );

        steps.done( Step::Name, "Sam" );

        const nlohmann::json finished = summarizeConversation( { { "setup", steps.toJson() }, { "messages", nlohmann::json::array() } } );
        EXPECT_EQ( finished[ "setup" ], nlohmann::json::array() );

        const nlohmann::json other = summarizeConversation( { { "messages", nlohmann::json::array() } } );
        EXPECT_TRUE( other[ "setup" ].is_null() );
    }
}
