/**
 * @file Assistant.ProgramRunner.ixx
 * @brief A project's program run in the container, once the person has granted that build (AssistantProjects.md
 *        4.6.1, R1): answered on the reading thread, so a program starts while a reply is being written.
 */

export module Assistant.ProgramRunner;

import std;
import nlohmann.json;
import Mila;

namespace Mila::Assistant
{
    /**
     * @brief A project's programs run in the container, each build once the person has granted it.
     *
     * Requests: `project.run_program` {project, path} runs the program at @c path in the project's root, if this
     * build is granted, and otherwise asks with `program.grant_asked` {project, path, name, identity, built,
     * libraries}; `project.grant_program` {project, path, identity} is the person's yes, kept and acted on only while
     * the build is still the one they were shown. A started program is said with `program.started` {project, path, name}.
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

        /// The container and the program folders a run is given, or why there is none here.
        struct Setup
        {
            std::shared_ptr<const Mila::Agents::ProgramContainer> container;
            Mila::Agents::ProgramFolders programs;
        };

        /// Asked once, when the first program runs.
        using OpenSetup = std::function<std::expected<Setup, std::string>()>;

        ProgramRunner( Send send, std::filesystem::path workspace, OpenSetup open );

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
        };

        /// The program a request names inside its project's root, or nothing, having said why.
        std::optional<Asked> programOf( const nlohmann::json& request );

        void runOrAsk( const Asked& asked );

        void grant( const Asked& asked, const std::string& identity );

        void start( const Asked& asked );

        std::filesystem::path grantsFile( const std::string& project ) const;

        std::optional<std::string> grantedIdentity( const std::string& project, const std::string& path ) const;

        Send send_;
        std::filesystem::path workspace_;
        OpenSetup open_;

        mutable std::mutex mutex_;
        Roots roots_;
        std::optional<std::expected<Setup, std::string>> setup_;
    };
}
