/**
 * @file Assistant.FilesConnector.ixx
 * @brief The first connector: the files the person keeps in a project's folder (AssistantProjectApps.md 6).
 */

export module Assistant.FilesConnector;

import std;
import nlohmann.json;
import Assistant.Connector;

namespace Mila::Assistant
{
    /// A file larger than this is not read into a record: one person's file is read whole, and sent whole to its reader.
    export constexpr std::uintmax_t kLargestOriginal = 16ull * 1024 * 1024;

    /// The most entries a walk of a folder visits, so a folder of a hundred thousand files is not read at every change.
    export constexpr std::size_t kMostEntriesWalked = 50000;

    /**
     * @brief The project's own files, below its root: every file a reader takes, by its extension, no larger than
     *        kLargestOriginal, leaving out what is Mila's (`Data`, `App` and `Sessions` at the root, `.mila`), `.git`,
     *        links, and what the root's ignore rules leave out, as the Project Explorer does.
     *
     * Its records are the person's own: text in them may not direct Mila, as the person's files may not today
     * (AssistantInterface.md 5.6), and a mail's is someone else's writing.
     */
    export class FilesConnector final : public Connector
    {
    public:

        explicit FilesConnector( std::filesystem::path root );

        [[nodiscard]] std::string name() const override;

        [[nodiscard]] std::vector<Original> originals( const std::set<std::string, std::less<>>& extensions ) const override;

        [[nodiscard]] std::optional<std::string> bytesOf( std::string_view path ) const override;

        [[nodiscard]] nlohmann::ordered_json labelsFor( std::string_view kind ) const override;

    private:

        std::filesystem::path root_;
    };
}
