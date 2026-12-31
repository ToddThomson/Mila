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
     * @brief The workspace's record of the person: `{v, entries}`, each entry `{id, text, kind, from, by, time, state}`,
     *        kept in the order written.
     *
     * `kind` is `said`, the person said it, or `inferred`, Mila concluded it; `from` is where it came from (a chat's
     * `{conversation, title}`, or `{source}` naming `setup` or `settings`); `by` the model's name or `person`. `state` is
     * `kept`, or `waiting` for the person: outside words may have planted it, so it reaches no prompt until they keep it
     * (3.1). One that waits says in `had_read` what its chat had read, and in `name` that it is what to call them. An entry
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
         *        is not kept twice. One that waited is kept when the same comes from a chat with nothing from outside.
         *
         * @param had_read What the chat had read from outside, in the person's words. With any, the entry waits.
         * @param name What to call the person, for an entry that is that.
         * @return The entry kept, or the one already there.
         * @throws std::invalid_argument for empty text, text past kMostEntryCharacters, or a kind other than said or
         *         inferred.
         * @throws std::runtime_error when the file cannot be written.
         */
        nlohmann::json add( std::string_view text, std::string_view kind, nlohmann::json from, std::string_view by,
            const std::vector<std::string>& had_read = {}, std::string_view name = {} );

        /**
         * @brief The person keeps an entry that waits.
         *
         * One that is what to call them leaves the record, for the setting that holds it.
         *
         * @return The entry, or nullopt when none with that id waits.
         */
        std::optional<nlohmann::json> keep( std::string_view id );

        /**
         * @brief Give each entry written before entries could wait its state: kept when `is_trusted` says so, waiting otherwise.
         *
         * @return How many entries now wait.
         */
        std::size_t sortEarlier( const std::function<bool( const nlohmann::json& )>& is_trusted );

        /// Delete an entry. @return False when the record holds no entry with that id.
        bool remove( std::string_view id );

        /// What every chat is told of the person, each kept entry marked said or concluded; empty when none is kept.
        [[nodiscard]] std::string promptView() const;

    private:

        [[nodiscard]] std::vector<nlohmann::json> stored() const;

        void save( const std::vector<nlohmann::json>& entries ) const;

        std::filesystem::path file_;
    };

    /// How remember_about_user's answer begins when nothing was kept.
    export constexpr std::string_view kNothingKept = "Nothing was kept";

    /**
     * @brief Whether the person removed what a stored remember_about_user call kept (3.2).
     *
     * Told by the entry being gone, or being one written later than the call, so it holds for what was removed before this
     * was asked, and goes on holding when the same is kept again.
     *
     * @param call A stored call of a reply's; false for any other tool's, and for one that kept nothing.
     * @param entries The record's entries as they stand.
     */
    export bool rememberedWasRemoved( const nlohmann::json& call, const std::vector<nlohmann::json>& entries );

    /**
     * @brief Whether an entry from before entries could wait can be shown to come from the person alone (3.1).
     *
     * @param entry The entry; what the person wrote or told the setup is theirs.
     * @param chat The stored chat it came from, or nullopt when it is gone. One stored before a message said which words
     *        were typed cannot show it.
     */
    export bool isFromThePersonAlone( const nlohmann::json& entry, const std::optional<nlohmann::json>& chat );
}
