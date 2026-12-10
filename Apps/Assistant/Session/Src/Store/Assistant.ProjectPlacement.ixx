/**
 * @file Assistant.ProjectPlacement.ixx
 * @brief The tree the projects form: each project's `within`, the project that holds it, or none for the Workspace
 *        (AssistantWorkspaceNodes.md 5).
 */

export module Assistant.ProjectPlacement;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief The id of the project that holds @p project, or empty for the Workspace. A `within` that names no project
     *        in @p projects is read as the Workspace.
     */
    export std::string holderOf( const nlohmann::json& project, const std::vector<nlohmann::json>& projects );

    /**
     * @brief The ids of every project that holds the project @p id, nearest first; empty for one in the Workspace. A loop
     *        left in the records by hand ends the chain where it would repeat.
     */
    export std::vector<std::string> holdersOf( std::string_view id, const std::vector<nlohmann::json>& projects );

    /// The ids of the projects @p id holds directly, in the order of @p projects.
    export std::vector<std::string> heldBy( std::string_view id, const std::vector<nlohmann::json>& projects );

    /**
     * @brief Why the project @p id cannot be placed within @p within (empty for the Workspace), in words for the person,
     *        or nothing when it can: a project is never within itself or within a project it holds.
     */
    export std::optional<std::string> placementProblem( std::string_view id, std::string_view within,
        const std::vector<nlohmann::json>& projects );
}
