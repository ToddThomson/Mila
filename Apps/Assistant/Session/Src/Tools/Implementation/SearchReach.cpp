/**
 * @file SearchReach.cpp
 * @brief Assistant.SearchReach's body.
 */

module Assistant.SearchReach;

import std;
import nlohmann.json;
import Assistant.ProjectPlacement;
import Assistant.WorkspaceChanges;

namespace Mila::Assistant
{
    namespace
    {
        bool namesTheFocus( std::string_view words )
        {
            std::string lower( words );
            std::ranges::transform( lower, lower.begin(), []( unsigned char character ) { return static_cast<char>( std::tolower( character ) ); } );

            constexpr std::array<std::string_view, 5> kNames = { "here", "this project", "the current project", "current project", "the project in focus" };

            return std::ranges::contains( kNames, std::string_view( lower ) );
        }

        std::string nameOf( std::string_view id, const std::vector<nlohmann::json>& projects )
        {
            for ( const nlohmann::json& project : projects )
            {
                if ( project.value( "id", std::string{} ) == id )
                {
                    return project.value( "name", std::string{} );
                }
            }

            return {};
        }

        std::string heldWords( std::size_t held )
        {
            return held == 0 ? std::string{} : held == 1 ? std::string( " and the project in it" ) : std::format( " and the {} projects in it", held );
        }
    }

    SearchReach searchReach( std::string_view where, std::string_view focus, const std::vector<nlohmann::json>& projects, bool marked )
    {
        SearchReach reach;
        std::string id;
        bool here = namesTheFocus( where );

        if ( here )
        {
            id = focus;
        }
        else if ( !namesWorkspace( where ) )
        {
            const nlohmann::json named = projectNamed( where, projects, "nothing was searched", !marked );

            if ( !named.contains( "project" ) )
            {
                reach.problem = named[ "result" ].get<std::string>();
                reach.beyond_focus = false;

                return reach;
            }

            id = named[ "project" ][ "id" ].get<std::string>();
            here = id == focus;
        }

        // In a marked chat the focus is the place alone, so that no page can have Mila search what it holds unasked.
        const bool alone = here && marked;
        reach.beyond_focus = !alone;

        if ( id.empty() )
        {
            reach.workspace = true;
            reach.whole = !alone;
            reach.place = alone ? "the conversations in the Workspace, outside every project" : "the whole workspace";

            for ( const nlohmann::json& project : projects )
            {
                if ( !alone )
                {
                    reach.projects.push_back( project.value( "id", std::string{} ) );
                }
            }

            reach.left_aside = alone ? projects.size() : 0;

            return reach;
        }

        reach.projects.push_back( id );

        for ( const nlohmann::json& project : projects )
        {
            const std::string other = project.value( "id", std::string{} );

            if ( other == id || !std::ranges::contains( holdersOf( other, projects ), id ) )
            {
                continue;
            }

            if ( alone )
            {
                ++reach.left_aside;
            }
            else
            {
                reach.projects.push_back( other );
            }
        }

        reach.place = std::format( "the project \"{}\"{}", nameOf( id, projects ), heldWords( reach.projects.size() - 1 ) );

        return reach;
    }
}
