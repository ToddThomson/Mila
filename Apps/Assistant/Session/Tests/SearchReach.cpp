/**
 * @file SearchReach.cpp
 * @brief What a search covers, and whether that is beyond the place in focus (AssistantWhatTheModelIsTold.md 5.4).
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.SearchReach;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using Ids = std::vector<std::string>;

    namespace
    {
        /// Garden holds Shed, which holds Roof; Garden Party and House stand by themselves.
        std::vector<nlohmann::json> projects()
        {
            return { { { "id", "garden" }, { "name", "Garden" } }, { { "id", "shed" }, { "name", "Shed" }, { "within", "garden" } },
                { { "id", "roof" }, { "name", "Roof" }, { "within", "shed" } }, { { "id", "party" }, { "name", "Summer Party" } },
                { { "id", "winter" }, { "name", "Winter Party" } } };
        }
    }

    TEST( SearchReachTest, NoPlaceIsTheWholeWorkspace )
    {
        for ( const std::string where : { "", "workspace", "The Workspace" } )
        {
            for ( const bool marked : { false, true } )
            {
                const SearchReach reach = searchReach( where, "shed", projects(), marked );

                EXPECT_TRUE( reach.whole ) << where;
                EXPECT_TRUE( reach.workspace ) << where;
                EXPECT_TRUE( reach.beyond_focus ) << where;
                EXPECT_EQ( reach.projects.size(), 5u ) << where;
            }
        }
    }

    TEST( SearchReachTest, AProjectIsLookedInWithAllItHolds )
    {
        const SearchReach reach = searchReach( "garden", "", projects(), false );

        EXPECT_EQ( reach.projects, ( Ids{ "garden", "shed", "roof" } ) );
        EXPECT_FALSE( reach.workspace );
        EXPECT_FALSE( reach.whole );
        EXPECT_EQ( reach.place, "the project \"Garden\" and the 2 projects in it" );
    }

    TEST( SearchReachTest, InAMarkedChatTheProjectInFocusIsLookedInAlone )
    {
        for ( const std::string where : { "here", "Garden", "this project" } )
        {
            const SearchReach reach = searchReach( where, "garden", projects(), true );

            EXPECT_EQ( reach.projects, Ids{ "garden" } ) << where;
            EXPECT_FALSE( reach.beyond_focus ) << where;
            EXPECT_EQ( reach.left_aside, 2u ) << where;
        }

        EXPECT_EQ( searchReach( "here", "garden", projects(), false ).projects.size(), 3u );
    }

    // What it holds and what holds it are both beyond the focus.
    TEST( SearchReachTest, InAMarkedChatEveryOtherProjectIsBeyondTheFocus )
    {
        EXPECT_TRUE( searchReach( "Roof", "shed", projects(), true ).beyond_focus );
        EXPECT_TRUE( searchReach( "Garden", "shed", projects(), true ).beyond_focus );
        EXPECT_TRUE( searchReach( "Summer Party", "shed", projects(), true ).beyond_focus );
        EXPECT_TRUE( searchReach( "Garden", "", projects(), true ).beyond_focus );
    }

    TEST( SearchReachTest, InAMarkedChatTheWorkspaceInFocusIsWhatWasSaidThere )
    {
        const SearchReach reach = searchReach( "here", "", projects(), true );

        EXPECT_TRUE( reach.workspace );
        EXPECT_TRUE( reach.projects.empty() );
        EXPECT_FALSE( reach.beyond_focus );
        EXPECT_FALSE( reach.whole );
        EXPECT_EQ( reach.left_aside, 5u );
    }

    TEST( SearchReachTest, ANameThatFitsNoneOrSeveralReachesNothingAndIsToldNoNamesInAMarkedChat )
    {
        const SearchReach several = searchReach( "party", "", projects(), true );
        const SearchReach none = searchReach( "boat", "", projects(), true );

        for ( const SearchReach& reach : { several, none } )
        {
            EXPECT_FALSE( reach.problem.empty() );
            EXPECT_FALSE( reach.beyond_focus );
            EXPECT_TRUE( reach.projects.empty() );
            EXPECT_FALSE( reach.workspace );
            EXPECT_FALSE( reach.problem.contains( "Summer" ) ) << reach.problem;
        }

        EXPECT_TRUE( searchReach( "party", "", projects(), false ).problem.contains( "Summer" ) );
    }
}
