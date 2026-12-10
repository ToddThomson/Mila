/**
 * @file WorkspaceChanges.cpp
 * @brief The project or chat Mila's workspace tools name, found as open_place finds a place (Todd, 2026-12-10: "Mila
 *        must be able to do whatever manual project can be done in the UI").
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.WorkspaceChanges;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        std::vector<nlohmann::json> projects()
        {
            return {
                { { "id", "project-health" }, { "name", "Health" }, { "updated", "2026-12-10T10:00:00.000Z" } },
                { { "id", "project-running" }, { "name", "Running" }, { "updated", "2026-12-09T10:00:00.000Z" } },
                { { "id", "project-trail" }, { "name", "Trail running" }, { "updated", "2026-12-08T10:00:00.000Z" } },
                { { "id", "project-calc" }, { "name", "Calculator app" }, { "updated", "2026-12-07T10:00:00.000Z" } } };
        }

        nlohmann::json chats()
        {
            const auto chat = []( std::string id, std::string title, nlohmann::json project )
                {
                    return nlohmann::json{ { "id", std::move( id ) }, { "title", std::move( title ) },
                        { "updated", "2026-12-10T10:00:00.000Z" }, { "project", std::move( project ) } };
                };

            return nlohmann::json::array( { chat( "chat-asking", "Tidy my workspace", nullptr ),
                chat( "chat-kyoto", "Kyoto in November", nullptr ), chat( "chat-10k", "Plan a 10K", "project-running" ),
                chat( "chat-lisbon-1", "Lisbon dates", nullptr ), chat( "chat-lisbon-2", "Lisbon hotels", nullptr ) } );
        }
    }

    // The example of the decision: "create a "Health" project and move the "Running" project into it". An exact name is
    // the one project, though Trail running holds the word too.
    TEST( WorkspaceChanges, AnExactNameIsTheOneProject )
    {
        const nlohmann::json found = projectNamed( "Running", projects(), "nothing was changed", true );

        ASSERT_TRUE( found.contains( "project" ) );
        EXPECT_EQ( found[ "project" ][ "id" ], "project-running" );
        EXPECT_EQ( projectNamed( "\"health\"", projects(), "nothing was changed", true )[ "project" ][ "id" ], "project-health" );
    }

    TEST( WorkspaceChanges, NoneOrSeveralIsToldAndNothingIsDone )
    {
        const nlohmann::json none = projectNamed( "Gardening", projects(), "nothing was changed", true );

        ASSERT_TRUE( none.contains( "result" ) );
        EXPECT_NE( none[ "result" ].get<std::string>().find( "No project is called that, and nothing was changed" ), std::string::npos );

        const nlohmann::json several = chatNamedBy( "Lisbon", chats(), "chat-asking", "nothing was moved", true );

        ASSERT_TRUE( several.contains( "result" ) );
        EXPECT_NE( several[ "result" ].get<std::string>().find( "Lisbon dates" ), std::string::npos );

        // In a chat that has read from outside the person's names stay out of the model's context.
        const nlohmann::json counted = chatNamedBy( "Lisbon", chats(), "chat-asking", "nothing was moved", false );

        EXPECT_EQ( counted[ "result" ].get<std::string>().find( "Lisbon dates" ), std::string::npos );
        EXPECT_NE( counted[ "result" ].get<std::string>().find( "2 chats fit" ), std::string::npos );
    }

    TEST( WorkspaceChanges, AChatIsFoundInAProjectOrNoneButNeverTheOneAsking )
    {
        const nlohmann::json found = chatNamedBy( "Plan a 10K", chats(), "chat-asking", "nothing was moved", true );

        ASSERT_TRUE( found.contains( "chat" ) );
        EXPECT_EQ( found[ "chat" ][ "id" ], "chat-10k" );
        EXPECT_EQ( found[ "chat" ][ "project" ], "project-running" );

        EXPECT_TRUE( chatNamedBy( "Tidy my workspace", chats(), "chat-asking", "nothing was moved", true ).contains( "result" ) );
    }

    TEST( WorkspaceChanges, TheWorkspaceAndNoProjectAreNamedInWords )
    {
        for ( const char* words : { "workspace", "The Workspace", "none", "" } )
        {
            EXPECT_TRUE( namesWorkspace( words ) ) << words;
        }

        EXPECT_FALSE( namesWorkspace( "Health" ) );
        EXPECT_TRUE( namesNoProject( "no project" ) );
        EXPECT_FALSE( namesNoProject( "Running" ) );
    }
}
