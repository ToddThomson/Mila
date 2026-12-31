/**
 * @file Assistant.AppLines.ixx
 * @brief The lines the app says to the model before the person's message, in its own name, of what the person did in the
 *        window (AssistantWhatTheModelIsTold.md 7).
 */

export module Assistant.AppLines;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /// The longest a name or a path, and a purpose, is quoted at in what the app says.
    export constexpr std::size_t kQuotedNameCharacters = 120;
    export constexpr std::size_t kQuotedPurposeCharacters = 400;

    /// The most names of files and folders one message is told; the rest are counted.
    export constexpr std::size_t kMostNamesTold = 5;

    /// Words somebody chose, such as a name, as the app may quote them: one line, no longer than @p most bytes.
    export std::string quotable( std::string_view words, std::size_t most );

    /**
     * @brief What the person did in the project in focus since the model was last told, a line each, from its journal.
     *
     * Of a file or folder only the new name is said, which the person typed. A project's name, purpose and instructions are
     * not here: the app says them with the place, whole, once they differ.
     *
     * @param told The id of the last entry already told, or empty when the journal then had none. An id the journal does
     *        not hold tells nothing.
     * @param writable Whether Mila may now change the files in the project's folder.
     */
    export std::string projectLines( std::span<const nlohmann::json> entries, std::string_view told, bool writable );

    /// What the person kept and removed of what Mila remembered about them since @p told, from the Workspace's journal: how
    /// many, and none of the words. Empty for none.
    export std::string rememberedLines( std::span<const nlohmann::json> entries, std::string_view told );
}
