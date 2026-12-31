/**
 * @file Assistant.ProjectExplorer.ixx
 * @brief The session's half of the Project Explorer (AssistantProjects.md 4): listing a root's folders, watching it
 *        while it is shown, and the person's own changes in it, answered on the reading thread so the tree keeps up
 *        while a reply is being written.
 */

export module Assistant.ProjectExplorer;

import std;
import nlohmann.json;
import Assistant.FolderWatcher;

namespace Mila::Assistant
{
    /**
     * @brief The roots the page may show and what it asks of them: `project.tree`, `project.watch`,
     *        `project.file_action`, `project.file_open`, `project.reveal` and `project.programs`, each naming its project
     *        by `project`, its id. It runs no program: one runs only contained and granted (AssistantProjects.md 4.6).
     *
     * The session's thread says which roots there are, as projects change; the reading thread asks.
     * Every path a request names is relative to its root and held inside it (Assistant.ProjectTree's pathInRoot), so
     * the explorer reaches nothing the root's grant would not.
     */
    export class ProjectExplorer
    {
    public:

        /// One event to the page, or to the window for `path.reveal`, which it acts on and never passes on.
        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        /// Each project's root by the project's id: its folder, and whether it is held to read and change.
        using Roots = std::map<std::string, std::pair<std::filesystem::path, bool>, std::less<>>;

        /// The person made a folder, or renamed a file or folder, in the project @p project; @p name is the name they gave.
        using Changed = std::function<void( const std::string& project, bool made, const std::string& name )>;

        explicit ProjectExplorer( Send send, Changed changed = {} );

        ~ProjectExplorer();

        ProjectExplorer( const ProjectExplorer& ) = delete;
        ProjectExplorer& operator=( const ProjectExplorer& ) = delete;

        /// The roots there are now; a root watched that has gone or moved is no longer watched.
        void setRoots( Roots roots );

        /// Answers one of the explorer's requests; false for a request of any other type, which is left to the session.
        bool handle( const nlohmann::json& request );

    private:

        struct Root
        {
            std::string key;
            nlohmann::ordered_json names;
            std::filesystem::path path;
            bool writable{ false };
        };

        /// The root a request names, or nothing for one there is not.
        std::optional<Root> rootOf( const nlohmann::json& request ) const;

        void list( const Root& root, const nlohmann::json& request );

        void watch( const nlohmann::json& request );

        void act( const Root& root, const nlohmann::json& request );

        void open( const Root& root, const nlohmann::json& request );

        void reveal( const Root& root, const nlohmann::json& request );

        /// The root's programs, as `project.programs_listed` (Assistant.ProjectPrograms).
        void programs( const Root& root );

        Send send_;
        Changed changed_;

        mutable std::mutex mutex_;
        Roots roots_;

        // The root watched, as its key and folder, while the explorer shows one.
        std::string watched_key_;
        std::filesystem::path watched_path_;
        std::unique_ptr<FolderWatcher> watcher_;
    };
}
