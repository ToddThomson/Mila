/**
 * @file Assistant.SearchReach.ixx
 * @brief What a search of the workspace covers, worked out before anything is read (AssistantWhatTheModelIsTold.md 5.4).
 */

export module Assistant.SearchReach;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// The places one search looks in, from its words for where, the place in focus and the chat's mark.
    export struct SearchReach
    {
        /// The projects looked in, by id.
        std::vector<std::string> projects;

        /// Whether what was said in the Workspace, in no project, is looked through.
        bool workspace{ false };

        /// Whether that is the whole workspace.
        bool whole{ false };

        /// Whether it covers anything but the place in focus itself. What a project holds, and what holds it, is beyond it.
        bool beyond_focus{ true };

        /// What was looked in, as the answer names it: `the project "Garden Shed"`.
        std::string place;

        /// How many projects the place holds that are left out, because the chat is marked and they are beyond the focus.
        std::size_t left_aside{ 0 };

        /// What the model is told where the words name no place, or several: nothing is looked in then. Otherwise empty.
        std::string problem;
    };

    /**
     * @brief What a search told to look in @p where covers.
     *
     * @param where `workspace` or nothing for all of it, `here` for the place in focus, or a project by its name; each with
     *        all it holds. In a marked chat the place in focus is that place alone.
     * @param focus The project in focus, or empty for the Workspace.
     * @param marked Whether the chat has read from outside. It is then given no names where the words fit none or several.
     */
    export SearchReach searchReach( std::string_view where, std::string_view focus, const std::vector<nlohmann::json>& projects, bool marked );
}
