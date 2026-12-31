/**
 * @file Assistant.SearchedFrom.ixx
 * @brief Where a search of the workspace is asked from (AssistantWhatTheModelIsTold.md 5.4).
 */

export module Assistant.SearchedFrom;

import std;

namespace Mila::Assistant
{
    /// What of the asking chat decides what a search covers.
    export struct SearchedFrom
    {
        /// The project in focus, by id, or empty for the Workspace.
        std::string focus;

        /// The chat asking, whose own words the model already has.
        std::string open_chat;

        /// Whether the model's conversation holds something from outside.
        bool marked{ true };
    };
}
