/**
 * @file ChatNaming.cpp
 * @brief A chat is named from the person's own words, and the model's answer is read as a name whatever it put around it.
 */

#include <gtest/gtest.h>
#include <string>

import Assistant.ChatNaming;
import nlohmann.json;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    TEST( ChatNaming, TheQuestionQuotesOnlyWhatThePersonWrote )
    {
        const nlohmann::json messages = nlohmann::json::array( {
            { { "role", "user" }, { "content", "hi" } },
            { { "role", "assistant" }, { "content", "Hello, what can I do?" } },
            { { "role", "user" }, { "content", "The calculator closed" }, { "app", true } },
            { { "role", "user" }, { "content", "Plan a week in Lisbon" } } } );

        const std::string question = chatNamingQuestion( messages );

        EXPECT_NE( question.find( "\n---\nhi\n\nPlan a week in Lisbon\n---" ), std::string::npos ) << question;
        EXPECT_EQ( question.find( "Hello, what can I do?" ), std::string::npos );
        EXPECT_EQ( question.find( "The calculator closed" ), std::string::npos );
    }

    TEST( ChatNaming, AChatWithNothingWrittenIsAskedNothing )
    {
        EXPECT_TRUE( chatNamingQuestion( nlohmann::json::array() ).empty() );
        EXPECT_TRUE( chatNamingQuestion( nlohmann::json::array( { { { "role", "user" }, { "content", " \n" } } } ) ).empty() );
        EXPECT_TRUE( chatNamingQuestion( nlohmann::json::array( { { { "role", "user" }, { "content", nullptr } } } ) ).empty() );
    }

    TEST( ChatNaming, ALongMessageIsCutBetweenCharacters )
    {
        // Three bytes a character, which kMostNamingCharacters does not divide by.
        std::string text;

        while ( text.size() < 2 * kMostNamingCharacters )
        {
            text += "\xE2\x82\xAC";
        }

        const std::string question = chatNamingQuestion( nlohmann::json::array( { { { "role", "user" }, { "content", text } } } ) );
        const std::size_t first = question.find( "\n---\n" ) + 5;
        const std::string quoted = question.substr( first, question.rfind( "\n---" ) - first );

        EXPECT_LE( quoted.size(), kMostNamingCharacters );
        EXPECT_GT( quoted.size(), kMostNamingCharacters - 3 );
        EXPECT_EQ( quoted.size() % 3, 0u );
    }

    TEST( ChatNaming, ANameIsReadWithoutWhatAModelPutsAroundIt )
    {
        EXPECT_EQ( chatName( "Lisbon Trip Dates" ), "Lisbon Trip Dates" );
        EXPECT_EQ( chatName( "  \"Lisbon Trip Dates.\"\n" ), "Lisbon Trip Dates" );
        EXPECT_EQ( chatName( "Title: Best Budget Espresso Machines" ), "Best Budget Espresso Machines" );
        EXPECT_EQ( chatName( "**Chat title: Git Status**\nIt is about git." ), "Git Status" );
        EXPECT_EQ( chatName( "Hello World C++" ), "Hello World C++" );
        EXPECT_EQ( chatName( "None." ), kNoNameYet );
        EXPECT_EQ( chatName( " \n" ), "" );
    }
}
