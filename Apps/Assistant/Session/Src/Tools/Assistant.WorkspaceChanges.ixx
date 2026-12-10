/**
 * @file Assistant.WorkspaceChanges.ixx
 * @brief The project or chat a call of Mila's workspace tools names, exactly one, found as open_place finds a place
 *        (AssistantWorkspaceNodes.md 5.2): Mila changes the workspace as the person can in the window.
 */

export module Assistant.WorkspaceChanges;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief The one project @p words name.
     *
     * @param nothing_done What the model is told was not done when none or several fit, such as *nothing was moved*.
     * @param names_allowed False in a chat that has read from outside: a refusal gives counts, never the person's names.
     * @return `project` ({`id`, `name`}), or `result`, what the model reads.
     */
    export nlohmann::json projectNamed( std::string_view words, std::span<const nlohmann::json> projects,
        std::string_view nothing_done, bool names_allowed );

    /**
     * @brief The one chat @p words name, in a project or none, never the chat asking (@p open_chat), whose own changes
     *        are its own tools'.
     *
     * @param chats `conversations.list`'s items.
     * @return `chat` ({`id`, `title`, `project`}), or `result`, what the model reads.
     */
    export nlohmann::json chatNamedBy( std::string_view words, const nlohmann::json& chats, std::string_view open_chat,
        std::string_view nothing_done, bool names_allowed );

    /// Whether @p words name the Workspace, the holder of a project held by no other: *workspace*, *the Workspace*, *none*.
    export bool namesWorkspace( std::string_view words );

    /// Whether @p words name no project, for a chat moved out of every project: *none*, *no project*, *workspace*.
    export bool namesNoProject( std::string_view words );
}
