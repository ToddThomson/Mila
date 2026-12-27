/**
 * @file Assistant.ChangeRecorder.ixx
 * @brief Mila's changes to a project's files, each kept as a version that can be put back (AssistantProjects.md 3.1).
 */

export module Assistant.ChangeRecorder;

import std;
import Assistant.ProjectHistory;
import Assistant.VersionOrigin;
import Mila;

namespace Mila::Assistant
{
    /**
     * @brief Runs a tool that may change a project's files between two versions: the person's own changes first, then
     *        Mila's, once the tool is done.
     *
     * The person's are looked for before every such tool and not only a turn's first, since they may edit while Mila
     * works. What they change while the tool itself runs is recorded with Mila's change: the files do not say who wrote
     * them.
     *
     * A project whose version cannot be saved is changed all the same, and the person is told that the change cannot be
     * undone, once until a version is saved there again.
     */
    export class ChangeRecorder
    {
    public:

        using Change = std::function<Mila::Agents::ToolResult()>;

        /// Tells the person something.
        using Say = std::function<void( std::string )>;

        explicit ChangeRecorder( Say say );

        /**
         * @brief The change's own result, or what it threw, with the version it made recorded either way: a command that
         *        failed may have changed files.
         *
         * @param stop Ends the saving of the person's changes, which a project's first version may take long over. Nothing
         *             is then changed.
         * @throws std::runtime_error when stopped before the change; whatever the change throws.
         */
        Mila::Agents::ToolResult run( const std::filesystem::path& root, const VersionOrigin& origin, std::stop_token stop,
            const Change& change );

        /// The project's history: one object for each folder, as ProjectHistory asks.
        ProjectHistory& historyOf( const std::filesystem::path& root );

    private:

        /// Records, and says whether it could; when not, the person is told once.
        bool record( const std::filesystem::path& root, const VersionOrigin& origin, std::stop_token stop, std::string_view problem );

        Say say_;
        std::mutex mutex_;
        std::map<std::filesystem::path, std::unique_ptr<ProjectHistory>> histories_;
        std::set<std::filesystem::path> told_;
    };
}
