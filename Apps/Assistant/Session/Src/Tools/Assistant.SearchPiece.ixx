/**
 * @file Assistant.SearchPiece.ixx
 * @brief One piece of something a search may find, in one voice (AssistantWhatTheModelIsTold.md 5 and 5.2).
 */

export module Assistant.SearchPiece;

import std;

namespace Mila::Assistant
{
    /// A piece with one author and one origin, so that what is clean is shown and what is not is only said to be there.
    export struct SearchPiece
    {
        std::string text;

        /// Whose words they are, before they are shown: *the user wrote*. Empty where the kind says it.
        std::string said;

        /// What it is, where it is not shown: *Mila's reply*.
        std::string named;

        /// Whether it is, or rests on, content from outside.
        bool marked{ true };
    };
}
