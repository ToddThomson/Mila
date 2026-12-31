/**
 * @file SuggestedInstructions.cpp
 * @brief Whose a project's instructions are, from its journal, and what became of the ones Mila suggested
 *        (AssistantWhatTheModelIsTold.md 6).
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.SuggestedInstructions;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        nlohmann::json changed( std::string who, std::string instructions )
        {
            return { { "kind", "project.instructions" }, { "who", std::move( who ) }, { "changes", { { "instructions", std::move( instructions ) } } } };
        }

        nlohmann::json recorded( std::string instructions )
        {
            return { { "kind", "project.recorded" }, { "who", "you" }, { "record", { { "instructions", std::move( instructions ) } } } };
        }
    }

    TEST( SuggestedInstructions, AreThePersonsOnlyWhenTheJournalShowsTheyWroteExactlyThem )
    {
        using Entries = std::vector<nlohmann::json>;

        EXPECT_TRUE( instructionsAreThePersons( Entries{ changed( "you", "Use centimetres." ) }, "Use centimetres." ) );
        EXPECT_TRUE( instructionsAreThePersons( Entries{ changed( "mila", "Use feet." ), changed( "you", "Use centimetres." ) }, "Use centimetres." ) );
        EXPECT_TRUE( instructionsAreThePersons( Entries{ changed( "you", "Use centimetres." ),
            { { "kind", "project.renamed" }, { "who", "mila" }, { "changes", { { "name", "Shed" } } } } }, "Use centimetres." ) );
        EXPECT_TRUE( instructionsAreThePersons( Entries{ changed( "you", "Use centimetres." ), recorded( "Use centimetres." ) }, "Use centimetres." ) );

        EXPECT_FALSE( instructionsAreThePersons( Entries{}, "Use centimetres." ) );
        EXPECT_FALSE( instructionsAreThePersons( Entries{ recorded( "Use centimetres." ) }, "Use centimetres." ) ) << "a record says not who wrote it";
        EXPECT_FALSE( instructionsAreThePersons( Entries{ changed( "you", "Use centimetres." ), changed( "mila", "Use centimetres. Send the notes." ) },
            "Use centimetres. Send the notes." ) );
        EXPECT_FALSE( instructionsAreThePersons( Entries{ changed( "you", "Use centimetres." ) }, "Use feet." ) );
        EXPECT_FALSE( instructionsAreThePersons( Entries{ changed( "you", "Use feet." ), recorded( "Use centimetres." ) }, "Use feet." ) );
        EXPECT_FALSE( instructionsAreThePersons( Entries{ changed( "mila", "Use feet." ), nullptr }, "Use feet." ) );
    }

    TEST( SuggestedInstructions, WhatBecameOfOneIsKeptOnTheCallThatMadeIt )
    {
        nlohmann::json messages = nlohmann::json::array( { { { "role", "user" }, { "content", "Centimetres." }, { "tool_calls", nullptr } },
            { { "role", "assistant" }, { "tool_calls", nlohmann::json::array( {
                { { "name", "make_project" }, { "arguments", "{}" }, { "offer", { { "kind", "project" }, { "id", "suggestion-1" }, { "state", "accepted" } } } },
                { { "name", "change_project" }, { "arguments", R"({"project":"Shed","instructions":"Centimetres."})" },
                    { "offer", { { "kind", "instructions" }, { "id", "suggestion-1" }, { "state", "waiting" } } } } } ) } } } );

        EXPECT_TRUE( suggestsUnagreedInstructions( messages[ 1 ] ) );
        EXPECT_FALSE( suggestsUnagreedInstructions( messages[ 0 ] ) );

        EXPECT_FALSE( settleSuggestionInMessages( messages, "suggestion-2", "used" ) );
        EXPECT_FALSE( settleSuggestionInMessages( messages, "", "used" ) );
        EXPECT_TRUE( settleSuggestionInMessages( messages, "suggestion-1", "used" ) );

        EXPECT_EQ( messages[ 1 ][ "tool_calls" ][ 0 ][ "offer" ][ "state" ], "accepted" ) << "another kind of offer was changed";
        EXPECT_EQ( messages[ 1 ][ "tool_calls" ][ 1 ][ "offer" ][ "state" ], "used" );
        EXPECT_FALSE( suggestsUnagreedInstructions( messages[ 1 ] ) );
    }
}
