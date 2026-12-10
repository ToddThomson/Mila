/**
 * @file Assistant.Journal.ixx
 * @brief A node's journal: one entry a line, every entry in the same envelope (AssistantWorkspaceNodes.md 3). A
 *        project's is its `history.jsonl`, the Workspace's its `activity.jsonl`.
 */

export module Assistant.Journal;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief Entries are appended in ordinary work and never edited; a deletion rewrites the file to forget a name.
     *
     * Every entry has `id`, `time` (ISO 8601 UTC to the millisecond), `by` (who wrote it: `app` for what the app saw),
     * `standing` (`fact`, `belief` or `said`), `exposed` (whether it rests on content from outside), `rests_on` (an
     * array of what it rests on) and `kind`, free text. The fields beside them are its body: an event the app records
     * keeps `who` (`you` or `mila`, whose act it was) and any of `project` and `from` (project ids), `conversation`,
     * `name`, `path`, `access`, and a project's `record` or `changes` (section 4).
     */
    export class Journal
    {
    public:

        explicit Journal( std::filesystem::path path );

        const std::filesystem::path& path() const noexcept { return path_; }

        /**
         * @throws std::invalid_argument when the entry is not in the envelope (envelopeProblem).
         * @throws std::runtime_error when the file cannot be written.
         */
        void append( const nlohmann::json& entry ) const;

        /// Every readable entry, oldest first.
        std::vector<nlohmann::json> read() const;

        /**
         * @brief Bring every line written before the envelope to it, as an app's fact with an id made from its own text,
         *        so an event kept in two journals has one id in both. The file is rewritten only when a line changed.
         *
         * @return Whether the file was rewritten.
         * @throws std::runtime_error when the file cannot be written.
         */
        bool upgrade() const;

        /**
         * @brief Forget a deleted project or conversation in every entry that names it.
         *
         * The entry keeps its kind and time. It loses the id, and the name, folder and record it carried when the id
         * was the thing the entry was about: a chat's title in an entry about that chat, a project's name, folder,
         * record and changes in an entry about that project. A project placed within the deleted one, or moved out of
         * it, keeps neither its id nor its name (`within_name`, `from_within_name`). The file is rewritten only when an
         * entry changed.
         *
         * @throws std::runtime_error when the file cannot be written.
         */
        void forget( std::string_view id ) const;

    private:

        std::filesystem::path path_;
    };

    /// What is missing or wrong in an entry's envelope, or nothing when the envelope is whole.
    export std::optional<std::string> envelopeProblem( const nlohmann::json& entry );

    /**
     * @brief Complete an entry the app writes from what it saw: `by` app, a fact, not exposed, resting on nothing, and a
     *        new id. Fields the entry already has are kept.
     */
    export void completeAsAppFact( nlohmann::json& entry );
}
