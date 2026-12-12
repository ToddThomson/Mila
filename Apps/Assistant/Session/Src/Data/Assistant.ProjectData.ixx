/**
 * @file Assistant.ProjectData.ixx
 * @brief A project's `Data/`: one record of what each original holds, made by Mila, travelling with the project
 *        (AssistantProjectApps.md 5).
 */

export module Assistant.ProjectData;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief The records in a project's `Data/Records`, each `<id>.json`, with what is large beside it in
     *        `<id>.content.json`.
     *
     * A record's id is made from its original's path, so a renamed file is a new record and the old one is removed. The
     * header -- `mila_record`, `original`, `reader`, `made`, `labels` -- is the session's; `kind`, `title`, `when` and
     * `summary` are the reader's. Records are plain JSON, as the originals they come from are.
     */
    export class ProjectData
    {
    public:

        /// What one record is made from, and says it was: its original and the reader that read it.
        struct Source
        {
            std::string path;
            std::string sha256;
            std::uintmax_t bytes{ 0 };
            std::int64_t modified{ 0 };
            std::string reader;
            int version{ 0 };
        };

        explicit ProjectData( std::filesystem::path root );

        /// The record of the original at @p path: the first 32 hex digits of the SHA-256 of the path.
        [[nodiscard]] static std::string recordId( std::string_view path );

        /// Every record's source, by its original's path. A file that is not a record is passed over.
        [[nodiscard]] std::map<std::string, Source, std::less<>> held() const;

        /**
         * @brief Writes the record of @p source: the header from @p source and @p labels, the rest from @p made
         *        (`kind`, `title`, `when`, `summary`), and `content` in its own file when there is any.
         *
         * @throws std::runtime_error when the record cannot be written.
         */
        void write( const Source& source, const nlohmann::ordered_json& labels, const nlohmann::json& made ) const;

        /// The record of an original whose bytes are the same but whose time changed: its time is brought up to date.
        void touch( std::string_view path, std::int64_t modified ) const;

        /// Removes the record of the original at @p path, and its content.
        void remove( std::string_view path ) const;

        [[nodiscard]] const std::filesystem::path& records() const
        {
            return records_;
        }

    private:

        std::filesystem::path records_;
    };
}
