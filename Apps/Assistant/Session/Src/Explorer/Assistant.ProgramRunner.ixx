/**
 * @file Assistant.ProgramRunner.ixx
 * @brief A project's program run in the container, once the person has granted that build (AssistantProjects.md
 *        4.6.1, R1), in a console window of its own or, with a window of its own, beside Mila
 *        (AssistantWindowPrograms.md): answered on the reading thread, so a program starts while a reply is being
 *        written.
 */

export module Assistant.ProgramRunner;

import std;
import nlohmann.json;
import Mila;
import Assistant.ProgramKind;
import Assistant.ProgramRunSetup;
import Assistant.WindowRuns;

namespace Mila::Assistant
{
    /**
     * @brief A project's programs run in the container, each build once the person has granted it.
     *
     * Requests: `project.run_program` {project, path} runs the program at @c path in the project's root, if this
     * build is granted, and otherwise asks with `program.grant_asked` {project, path, name, identity, built,
     * libraries, writes_project, window}; `project.grant_program` {project, path, identity} is the person's yes, kept
     * and acted on only while the build is still the one they were shown. A program started in a console is said with
     * `program.started` {project, path, name}; one with a window is run beside Mila through WindowRuns, which says it.
     *
     * A program with a window can read the person's screen and draw over their other windows, so its grant is its own:
     * kept marked `beside`, it is never taken from a grant to run the same build in a console. It reads the project and
     * writes none of it (AssistantWindowPrograms.md 6).
     *
     * Grants are kept in the project's record in Mila's workspace, never in the project's own folder, which a program or
     * a project from elsewhere could write; a new build is asked about again ("Every built is a new app which retriggers
     * the warnings and grants", Todd, 2026-12-07). The policy is a command's: the project's root, as the project holds it,
     * the program folders to read, a home of the program's own, and no network.
     */
    export class ProgramRunner
    {
    public:

        using Send = std::function<void( std::string_view type, nlohmann::ordered_json fields )>;

        /// Each project's root by the project's id: its folder, and whether it is held to read and change.
        using Roots = std::map<std::string, std::pair<std::filesystem::path, bool>, std::less<>>;

        /// The container and the program folders a run is given.
        using Setup = ProgramRunSetup;

        /// Asked once, when the first program runs.
        using OpenSetup = std::function<std::expected<Setup, std::string>()>;

        ProgramRunner( Send send, std::filesystem::path workspace, OpenSetup open, WindowRuns& windows );

        void setRoots( Roots roots );

        /// Answers one of its requests; false for a request of any other type.
        bool handle( const nlohmann::json& request );

    private:

        struct Asked
        {
            std::string project;
            std::string path;
            std::filesystem::path program;
            std::filesystem::path root;
            bool writable{ false };
            ProgramKind kind{ ProgramKind::Console };
        };

        /// The program a request names inside its project's root, or nothing, having said why.
        std::optional<Asked> programOf( const nlohmann::json& request );

        void runOrAsk( const Asked& asked );

        void grant( const Asked& asked, const std::string& identity );

        void start( const Asked& asked );

        void startBeside( const Asked& asked, const Setup& setup, Mila::Agents::ContainedRun run );

        std::filesystem::path grantsFile( const std::string& project ) const;

        /// The build granted for the program at @p path, if any, granted to run beside Mila when @p beside.
        std::optional<std::string> grantedIdentity( const std::string& project, const std::string& path, bool beside ) const;

        Send send_;
        std::filesystem::path workspace_;
        OpenSetup open_;
        WindowRuns& windows_;

        mutable std::mutex mutex_;
        Roots roots_;
        std::optional<std::expected<Setup, std::string>> setup_;
    };
}
