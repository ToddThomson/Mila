/**
 * @file ContainedRun.ixx
 * @brief One run as a grant hands it to its container: the command, and everything the run may reach, every folder
 *        by its own final path.
 */

export module Agents.ContainedRun;

import std;
import Agents.GrantFolder;

namespace Mila::Agents
{
    /**
     * @brief What a container is asked to run, decided by the grant (ContainedPrograms.md 4.2).
     *
     * Every path is a final path the operating system reported when the grant was made or the request checked, so
     * the container decides nothing by a name the model gave.
     */
    export struct ContainedRun
    {
        std::string command_line;

        /// The folder the program starts in, a granted folder or one within it.
        std::filesystem::path start_folder;

        /// The granted folders and their access.
        std::vector<GrantFolder> folders;

        /// Folders in the granted ones that the run may not touch, nor any file with a second name in them (4.2).
        std::vector<std::filesystem::path> off_limits;

        /// Folders the program's own tools live in, given to the run to read and to no file tool (4.6).
        std::vector<std::filesystem::path> program_folders;

        /// The application's variables, each NAME=value, none of them one the container writes (4.7).
        std::vector<std::string> environment;

        /// The folder the run's home, settings and caches lie in, written by the run (4.7); empty when the
        /// application gave none, which a container refuses.
        std::filesystem::path home;

        bool network{ false };

        std::chrono::milliseconds time{};

        std::size_t output_bytes{ 0 };
    };
}
