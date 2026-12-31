/**
 * @file Assistant.CallSituation.ixx
 * @brief A tool call and where it was made, and whether it runs without asking the person (AssistantInterface.md 5.6).
 */

export module Assistant.CallSituation;

import std;

import Mila;
import Assistant.UnaskedRule;

namespace Mila::Assistant
{
    /// One call the gate asks the session about, and all the session's answer depends on.
    export struct CallSituation
    {
        std::string_view name;
        std::string_view arguments;
        Mila::Agents::ToolNeeds needs;

        /// The chat has read something from outside, which may have asked for the call.
        bool exposed{ false };

        /// The place in focus lacks what the call needs (SessionProcess::focusRefusal).
        bool cannot_run_here{ false };

        /// A project is in focus.
        bool in_project{ false };

        /// The chat works in a folder, and whether it is its project's own rather than one the person chose for the chat.
        bool has_folder{ false };
        bool folder_is_projects{ false };
        Mila::Agents::FolderAccess folder_access{ Mila::Agents::FolderAccess::Read };

        /// The project in focus has a folder of its own to give a chat that holds none.
        bool project_has_folder{ false };

        /// The person allowed commands with no network for the rest of this chat.
        bool commands_allowed{ false };

        /// The call searches, or opens, something kept anywhere but in the place in focus itself.
        bool beyond_focus{ true };

        /// How many places the person would have to choose between; none in a chat that is not exposed.
        std::size_t places{ 0 };

        /// Whether the call works in a folder.
        [[nodiscard]] bool worksInFolder() const noexcept
        {
            return needs.reads_files || needs.writes_files || needs.runs_programs;
        }

        /// Whether the call is a command with no network in the project's own folder at *Read and change*, the one kind the
        /// person may allow for the rest of the chat.
        [[nodiscard]] bool isOfflineProjectCommand() const;
    };

    /**
     * @brief The rule that lets a call run without asking the person, or nothing when they are asked.
     *
     * The one place the session answers for the person, so every row of AssistantInterface.md 5.6's table is decided here.
     */
    export [[nodiscard]] std::optional<UnaskedRule> unaskedRule( const CallSituation& call );
}
