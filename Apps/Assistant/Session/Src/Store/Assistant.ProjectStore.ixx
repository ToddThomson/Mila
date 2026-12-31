/**
 * @file Assistant.ProjectStore.ixx
 * @brief The workspace's projects: a folder each, named by its id, holding `project.json`, `understanding.json` and
 *        `history.jsonl`, its journal (AssistantInterface.md 8, AssistantWorkspaceNodes.md 4).
 */

export module Assistant.ProjectStore;

import std;
import nlohmann.json;
import Assistant.Journal;

namespace Mila::Assistant
{
    /**
     * @brief One folder per project. A project's chats are not in it: a chat names its project by one field.
     *
     * `project.json` holds `v`, `id`, `name`, `purpose`, `instructions` (the person's, or Mila's
     * that they agreed to, when `instructions_from` is `mila`), `root` (`{path, access}`, `access` `read` or `read_write`, and `made` when Mila made the folder;
     * null only for a project stored before it had one), `within` (the project that holds it, absent or null for the
     * Workspace), `created` and `updated` (AssistantProjects.md 2.1). It is a snapshot of what the journal records, and
     * is rebuilt from it when missing (projectFromJournal). `understanding.json` holds `v`, `current` and `marked`,
     * each a note or null (Assistant.Understanding). `suggested.json`, there only while the person has not answered, holds
     * the instructions Mila suggested: `id`, `instructions`, `made`, `conversation` and `exposed`. Ids arrive from the page, so one names a folder only when it is
     * made of the characters this store gives ids; any other names no project.
     */
    export class ProjectStore
    {
    public:

        explicit ProjectStore( std::filesystem::path directory );

        const std::filesystem::path& directory() const noexcept { return directory_; }

        /// A new id, `project-<UTC time>-<hex>`.
        std::string newIdentifier() const;

        /// Every stored project's record, the most recently updated first. A folder that holds none is skipped.
        std::vector<nlohmann::json> list() const;

        /// The project's record; when `project.json` is missing, the one its journal rebuilds.
        std::optional<nlohmann::json> load( const std::string& id ) const;

        /**
         * @brief Bring the project's journal to the envelope, and start it from the record where it does not rebuild it:
         *        a project made before its journal held records, or a crash between a record's write and its entry.
         *
         * @return Whether a `project.recorded` entry was written.
         * @throws std::runtime_error when the journal cannot be written.
         */
        bool alignJournal( const std::string& id ) const;

        /**
         * @brief Write a project's record whole, replacing what its id held.
         *
         * @throws std::runtime_error when the id is not one this store gave, or the folder cannot be written.
         */
        void save( const nlohmann::json& project ) const;

        /// Remove the project's folder and everything in it. @return False when no project has that id.
        bool remove( const std::string& id ) const;

        /// The project's journal. @throws std::invalid_argument when the id is not one this store gave.
        Journal history( const std::string& id ) const;

        /// The project's understanding, or an empty one when it has none or the id names no project.
        nlohmann::json understanding( const std::string& id ) const;

        /**
         * @brief Write a project's understanding whole.
         *
         * @throws std::runtime_error when the id names no stored project, or the file cannot be written.
         */
        void saveUnderstanding( const std::string& id, const nlohmann::json& understanding ) const;

        /// The instructions Mila suggested for the project that wait for the person, or null when none do.
        nlohmann::json suggestion( const std::string& id ) const;

        /**
         * @brief Keep the project's suggested instructions in place of any it had, or take them away when @p suggestion is null.
         *
         * @throws std::runtime_error when the id names no stored project, or the file cannot be written or removed.
         */
        void saveSuggestion( const std::string& id, const nlohmann::json& suggestion ) const;

    private:

        std::filesystem::path folderOf( const std::string& id ) const;

        std::filesystem::path directory_;
    };

    /**
     * @brief A project's record as its journal holds it: the last entry with a `record`, then every later entry's
     *        `changes` (fields set) and `removed` (fields taken away), in order. Nothing when no entry holds a record.
     */
    export std::optional<nlohmann::json> projectFromJournal( const std::vector<nlohmann::json>& entries );

    /**
     * @brief What a change to a project's record did, for its journal entry: `changes`, the fields @p after sets to a
     *        value @p before did not hold, and `removed`, the fields @p before had and @p after has not; either is
     *        left out when empty.
     */
    export nlohmann::json recordChanges( const nlohmann::json& before, const nlohmann::json& after );
}
