/**
 * @file Assistant.SearchItem.ixx
 * @brief One thing a search of the workspace may find: a project, a note, a plan, an exchange or a file's record.
 */

export module Assistant.SearchItem;

import std;
import nlohmann.json;
import Assistant.SearchPiece;

namespace Mila::Assistant
{
    /// Something a search looks through, with all it needs to name it, show it or say why it is left out.
    export struct SearchItem
    {
        /// What read_found opens it by: its `kind` and the ids it is stored under, and never a word it holds.
        nlohmann::json reference;

        /// What it is, as the answer names it: *Conversation*.
        std::string kind;

        /// The name of the project it is in, empty for the Workspace, or nothing where the answer is not to say.
        std::optional<std::string> project_name;

        /// Its own name, or empty where it has none or the name may hold words from outside.
        std::string name;

        /// When it was said, written or last changed, as stored; `time_is_the_chats` where only its chat has a time.
        std::string time;
        bool time_is_the_chats{ false };

        std::vector<SearchPiece> pieces;

        /// Opened, it says more than its pieces do, such as which steps of a plan are finished.
        bool opens_to_more{ false };

        /// Why it is left out, as the answer says it, *the user removed what came from it*, or empty for one that may be found.
        std::string left_out;

        /// The chats its words come from, which a note written after reading them rests on too.
        std::vector<std::string> rests_on;
    };
}
