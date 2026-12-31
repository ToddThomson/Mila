/**
 * @file SessionProcess.Search.cpp
 * @brief search_workspace and read_found in the open chat (AssistantWhatTheModelIsTold.md 5).
 *        Part of SessionProcess's bodies; the interface is Assistant.SessionProcess.ixx.
 */

module Assistant.SessionProcess;

import std;
import nlohmann.json;
import Assistant.SearchedFrom;
import Assistant.WorkspaceSearch;
import Assistant.WorkspaceTools;
import Mila;

namespace Mila::Assistant
{
    SearchedFrom SessionProcess::searchedFrom() const
    {
        return { .focus = conversation_project_, .open_chat = conversation_id_, .marked = !session().exposure().empty() };
    }

    Mila::Agents::ToolResult SessionProcess::searchWorkspace( std::string_view tool, const std::string& arguments )
    {
        // A call allowed without a question has not been announced yet, and what it gives is stored with it.
        if ( announced_call_id_.empty() )
        {
            announceCall( tool, arguments );
        }

        const nlohmann::json answer = tool == WorkspaceTools::kSearchWorkspaceName ? workspace_search_.search( arguments, searchedFrom() )
            : workspace_search_.open( arguments, searchedFrom() );

        if ( answer[ "given" ].is_object() )
        {
            storedCall( announced_call_id_ )[ "given" ] = answer[ "given" ];
        }

        return Mila::Agents::ToolResult( answer[ "text" ].get<std::string>(),
            answer[ "outside" ].get<bool>() ? Mila::Agents::ResultOrigin::Outside : Mila::Agents::ResultOrigin::Application );
    }

    std::string SessionProcess::searchLine( std::string_view tool, std::string_view arguments ) const
    {
        const bool searches = tool == WorkspaceTools::kSearchWorkspaceName;

        if ( !searches && tool != WorkspaceTools::kReadFoundName )
        {
            return {};
        }

        const nlohmann::json asked = workspace_search_.asked( tool, arguments, searchedFrom() );

        if ( searches )
        {
            const std::string words = asked[ "words" ].get<std::string>();

            return words.empty() ? std::string( "Looking through your workspace" ) : std::format( "Looking through your workspace for {}", words );
        }

        const nlohmann::json& opens = asked[ "opens" ];

        if ( !opens.is_object() )
        {
            return {};
        }

        const std::string kind = opens[ "kind" ].get<std::string>();
        const std::string project = opens[ "project" ].get<std::string>();

        if ( kind == "conversation" )
        {
            return std::format( "Reading from the chat {}", opens[ "name" ].get<std::string>() );
        }

        return kind == "notes" ? std::format( "Reading what Mila understands of {}", project )
            : kind == "plan" ? std::format( "Reading the plan of {}", project )
            : kind == "record" ? std::format( "Reading one of the files of {}", project )
            : std::format( "Looking at the project {}", project );
    }
}
