/**
 * @file Assistant.GitStatus.ixx
 * @brief The person's own git status of a project's root, for the Project Explorer's status column (AssistantProjects.md
 *        4.1): read by their Git in the container, on a thread of its own, so the tree never waits on it.
 */

export module Assistant.GitStatus;

import std;
import nlohmann.json;
import Mila;
import Assistant.ProgramRunSetup;

namespace Mila::Assistant
{
    /**
     * @brief Each changed path of `git status --porcelain=v2 -z` output, relative to the repository's top and with `/`
     *        between its parts, as `modified` or `new` against the last commit.
     *
     * A path that is gone from the disk (deleted, or a rename's old name) is left out, since the tree has no row for it;
     * so are ignored entries, which the tree dims by its own rules, and anything in `.git` or `.mila`. An entry cut short,
     * as the last one is when the output was cut, is dropped.
     */
    export std::map<std::string, std::string, std::less<>> parseGitStatus( std::string_view output );

    /**
     * @brief The person's git status of each project's root, asked by `project.git_status` {project} and answered with
     *        `project.git_status_listed` {project, repository, files, problem}.
     *
     * `repository` is false for a root that is not itself the person's repository, which shows no marks. `files` maps a
     * path to `modified` or `new`. `problem` says why the status could not be read, or is null; nothing else is said of
     * it, since the tree is right without the marks.
     *
     * The run is a command's, held as one: the root to read only, the program folders, a home of Mila's and no network.
     * It is contained because `git status` runs what the repository's own configuration names -- `core.fsmonitor`, a
     * clean filter -- and that configuration is the project's to write. Its command line also turns the monitor off and
     * names the root safe, since the container's user may not be the folder's owner; neither is a reason to run it
     * uncontained. Requests are answered in turn on the reader's thread, a project asked again while it waits being read
     * once.
     */
    export class GitStatusReader
    {
    public:

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        /// Each project's root by the project's id: its folder, and whether it is held to read and change.
        using Roots = std::map<std::string, std::pair<std::filesystem::path, bool>, std::less<>>;

        /// Asked once, at the first status read.
        using OpenSetup = std::function<std::expected<ProgramRunSetup, std::string>()>;

        GitStatusReader( Send send, std::filesystem::path workspace, OpenSetup open );

        ~GitStatusReader();

        GitStatusReader( const GitStatusReader& ) = delete;
        GitStatusReader& operator=( const GitStatusReader& ) = delete;

        void setRoots( Roots roots );

        /// Takes `project.git_status`; false for a request of any other type.
        bool handle( const nlohmann::json& request );

    private:

        void work( std::stop_token stop );

        /// One project's status, read and said.
        void read( const std::string& project, const std::filesystem::path& root, std::stop_token stop );

        Send send_;
        std::filesystem::path workspace_;
        OpenSetup open_;

        std::mutex mutex_;
        std::condition_variable_any wake_;
        Roots roots_;
        std::vector<std::string> waiting_;
        std::optional<std::expected<ProgramRunSetup, std::string>> setup_;

        // Last, so it is joined before anything it uses is destroyed; a read under way is stopped with it.
        std::jthread worker_;
    };
}
