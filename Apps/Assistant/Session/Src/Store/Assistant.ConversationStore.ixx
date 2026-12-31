/**
 * @file Assistant.ConversationStore.ixx
 * @brief Mila Assistant's conversations: one JSON file each, in the workspace's own folder (MilaAssistant.md 6.3).
 */

export module Assistant.ConversationStore;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief One JSON file per conversation, named by its id.
     *
     * A file holds the conversation as the page shows it (`messages`, MilaAssistant.md 4.3) and as the model read it
     * (`turns`), with `id`, `title`, `model`, `project` (an id, or null for a chat in no project), `created` and
     * `updated`. Ids arrive from the page, so one is used as a file name only when it is made of the characters this
     * store gives ids; any other names no conversation.
     *
     * Its files are read and written one at a time, from any thread: a save replaces the file, which on Windows fails
     * while another thread has it open to read, and the session reads from its request reader while a reply runs.
     */
    export class ConversationStore
    {
    public:

        explicit ConversationStore( std::filesystem::path directory );

        const std::filesystem::path& directory() const noexcept { return directory_; }

        /// A new id, unique in this folder: the creation time to the second, then random hex.
        std::string newIdentifier() const;

        /// Every stored conversation as `conversations.list` names it, the most recently updated first.
        nlohmann::json list() const;

        std::optional<nlohmann::json> load( const std::string& id ) const;

        /// Give every stored conversation whole to @p look, one at a time and in no order, for a search through what they say
        /// (AssistantWhatTheModelIsTold.md 5).
        void lookThrough( const std::function<void( const nlohmann::json& )>& look ) const;

        /**
         * @brief Write a conversation whole, replacing what its id held.
         *
         * @throws std::runtime_error when the id is not one this store gave, or the folder cannot be written.
         */
        void save( const nlohmann::json& conversation ) const;

        /**
         * @brief Names the conversation, keeping who named it, `mila` or `person` (AssistantInterface.md 4.7).
         *
         * @param marked Whether the name was given with something from outside in the model's conversation
         *        (AssistantWhatTheModelIsTold.md 5.2). The person's own never is.
         * @return False when no conversation has that id.
         */
        bool rename( const std::string& id, const std::string& title, std::string_view by, bool marked ) const;

        /// Whether a stored conversation other than @p except is called @p title, case folded: no two chats share a name.
        bool titleTaken( std::string_view title, std::string_view except ) const;

        /// @return False when no conversation has that id.
        bool remove( const std::string& id ) const;

        /// Whether a conversation with that id is stored, without reading it.
        bool holds( const std::string& id ) const;

    private:

        std::filesystem::path pathOf( const std::string& id ) const;

        /// Nothing for a file that is not a conversation, which is skipped rather than allowed to hide the others.
        std::optional<nlohmann::json> read( const std::filesystem::path& path ) const;

        std::filesystem::path directory_;

        // Held for each read, save and remove of a file.
        mutable std::mutex files_mutex_;
    };
}
