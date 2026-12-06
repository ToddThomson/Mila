/**
 * @file Assistant.PersonRecord.ixx
 * @brief What Mila knows of the person, learned in chats and kept in the workspace's `person.json`, each entry said or
 *        inferred (AssistantPersonRecord.md).
 */

export module Assistant.PersonRecord;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief The workspace's record of the person: `{v, entries}`, each entry `{id, text, kind, from, by, time}`, kept in
     *        the order written.
     *
     * `kind` is `said`, the person said it, or `inferred`, Mila concluded it; `from` is where it came from (a chat's
     * `{conversation, title}`, or `{source}` naming `setup` or `settings`); `by` the model's name or `person`. An entry
     * deleted is gone from the file. Read and written whole on each change, as the workspace's other records are.
     */
    export class PersonRecord
    {
    public:

        /// The most one entry holds: a statement, not a document.
        static constexpr std::size_t kMostEntryCharacters = 300;

        /// The most of the record every chat's prompt carries, newest entries first (AssistantPersonRecord.md 4).
        static constexpr std::size_t kViewCharacters = 4000;

        explicit PersonRecord( std::filesystem::path file );

        [[nodiscard]] const std::filesystem::path& file() const noexcept { return file_; }

        /// Every entry, the newest first.
        [[nodiscard]] std::vector<nlohmann::json> entries() const;

        /**
         * @brief Keep an entry, its text on one line and trimmed; one whose text the record already holds, in any case,
         *        is not kept twice.
         *
         * @return The entry kept, or the one already there.
         * @throws std::invalid_argument for empty text, text past kMostEntryCharacters, or a kind other than said or
         *         inferred.
         * @throws std::runtime_error when the file cannot be written.
         */
        nlohmann::json add( std::string_view text, std::string_view kind, nlohmann::json from, std::string_view by );

        /// Delete an entry. @return False when the record holds no entry with that id.
        bool remove( std::string_view id );

        /// What every chat is told of the person, each entry marked said or concluded; empty for an empty record.
        [[nodiscard]] std::string promptView() const;

    private:

        [[nodiscard]] std::vector<nlohmann::json> stored() const;

        void save( const std::vector<nlohmann::json>& entries ) const;

        std::filesystem::path file_;
    };
}
