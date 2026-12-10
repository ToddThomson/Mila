/**
 * @file ProjectPlacement.cpp
 * @brief The projects form a tree by each one's `within`, with the Workspace at its root, and a project is never placed
 *        within itself or within a project it holds (AssistantWorkspaceNodes.md 2, 5).
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>

import nlohmann.json;
import Assistant.ProjectPlacement;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        nlohmann::json project( const std::string& id, const std::string& name, const nlohmann::json& within )
        {
            return { { "id", id }, { "name", name }, { "within", within } };
        }

        /// Health holds Running and Sleep; Running holds Marathon; Garden is in the Workspace.
        std::vector<nlohmann::json> workspace()
        {
            return { project( "health", "Health", nullptr ), project( "running", "Running", "health" ),
                project( "sleep", "Sleep", "health" ), project( "marathon", "Marathon", "running" ),
                { { "id", "garden" }, { "name", "Garden" } } };
        }
    }

    TEST( ProjectPlacementTest, EachProjectNamesWhatHoldsItAndWhatItHolds )
    {
        const std::vector<nlohmann::json> projects = workspace();

        EXPECT_EQ( holderOf( projects[ 1 ], projects ), "health" );
        EXPECT_EQ( holderOf( projects[ 0 ], projects ), "" );
        EXPECT_EQ( holderOf( projects[ 4 ], projects ), "" ) << "a project with no within is in the Workspace";
        EXPECT_EQ( holdersOf( "marathon", projects ), ( std::vector<std::string>{ "running", "health" } ) );
        EXPECT_TRUE( holdersOf( "garden", projects ).empty() );
        EXPECT_EQ( heldBy( "health", projects ), ( std::vector<std::string>{ "running", "sleep" } ) );
        EXPECT_EQ( heldBy( "", projects ), ( std::vector<std::string>{ "health", "garden" } ) ) << "the Workspace's own";
    }

    TEST( ProjectPlacementTest, AWithinNamingNoStoredProjectIsTheWorkspace )
    {
        const std::vector<nlohmann::json> projects = { project( "orphan", "Orphan", "project-deleted" ), project( "bad", "Bad", 7 ) };

        EXPECT_EQ( holderOf( projects[ 0 ], projects ), "" );
        EXPECT_EQ( holderOf( projects[ 1 ], projects ), "" );
        EXPECT_EQ( heldBy( "", projects ).size(), 2u );
    }

    TEST( ProjectPlacementTest, AProjectIsNeverWithinItselfOrAProjectItHolds )
    {
        const std::vector<nlohmann::json> projects = workspace();

        EXPECT_FALSE( placementProblem( "running", "sleep", projects ).has_value() );
        EXPECT_FALSE( placementProblem( "marathon", "", projects ).has_value() ) << "the Workspace refused a project";
        EXPECT_FALSE( placementProblem( "garden", "marathon", projects ).has_value() );

        EXPECT_TRUE( placementProblem( "health", "health", projects ).has_value() );
        EXPECT_TRUE( placementProblem( "health", "running", projects ).has_value() );
        EXPECT_TRUE( placementProblem( "health", "marathon", projects ).has_value() ) << "a loop two deep was allowed";
        EXPECT_TRUE( placementProblem( "health", "project-unknown", projects ).has_value() );
        EXPECT_TRUE( placementProblem( "project-unknown", "", projects ).has_value() );

        EXPECT_EQ( placementProblem( "health", "marathon", projects ).value(),
            "The project Marathon is within this one, so this one cannot be within it." );
    }

    TEST( ProjectPlacementTest, ALoopLeftInTheRecordsByHandEndsTheChain )
    {
        const std::vector<nlohmann::json> projects = { project( "a", "A", "b" ), project( "b", "B", "a" ) };

        EXPECT_EQ( holdersOf( "a", projects ), ( std::vector<std::string>{ "b" } ) );
        EXPECT_TRUE( placementProblem( "a", "b", projects ).has_value() );
    }
}
