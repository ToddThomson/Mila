/**
 * @file MxcProgramContainer.Apple.ixx
 * @brief A grant's program container on macOS, through Microsoft eXecution Container's Seatbelt backend
 *        (ContainedPrograms.md 11).
 *
 * One of three candidate files for Agents.MxcProgramContainer; CMake compiles this one on Apple platforms.
 */

export module Agents.MxcProgramContainer;

import std;
import Agents.ContainedRun;
import Agents.ProgramContainer;
import Agents.ProgramResult;

namespace Mila::Agents
{
    /**
     * @brief Runs a program held to the run's folders by Apple's kernel sandbox, as MXC writes its profile.
     *
     * Each run is started by a program of its own, mila-program-host, which holds MXC's library and ends the run and
     * everything it started when it is asked to or when this process is gone, however it goes (11.1).
     *
     * Before each run the granted folders, the run's home, and any program folder the person can write to are walked:
     * a file with a name outside them, or in a folder granted less, is denied to that run by its name inside and named
     * in the result (11.3). That walk counts against the run's time, and a run whose walk does not finish within it is
     * refused.
     *
     * The run is given an environment of Mila's writing, never the person's, with the application's own variables after
     * it: its home and temporary files lie in the home the application gave, never in a granted folder.
     *
     * A run given the network reaches it only through a PublicProxy of its own, which connects to public addresses alone;
     * a program that ignores the proxy has no network (11.4).
     */
    export class MxcProgramContainer final : public ProgramContainer
    {
    public:

        /**
         * @brief Checks MXC's library is the version this build mirrors and that this Mac runs its container.
         *
         * @param library MXC's library; mila-program-host lies beside it.
         * @return The container, or why there is none.
         */
        static std::expected<std::shared_ptr<const MxcProgramContainer>, std::string> open( const std::filesystem::path& library );

        ProgramResult run( const ContainedRun& run, std::stop_token stop ) const override;

        /**
         * @brief Starts the program in a Terminal window of its own through mila-program-host, which shares that
         *        window's terminal with the run (Notebooks/MxcConformance.md 7.8), so the person reads and types into it
         *        while the program reaches nothing outside its folders, the window server and the clipboard included,
         *        and keeps the window open once it ends. The policy is a command's, with no time limit and no network.
         */
        std::expected<void, std::string> runInConsole( const ContainedRun& run, std::string_view title ) const override;

    private:

        MxcProgramContainer( std::filesystem::path library, std::filesystem::path host );

        std::filesystem::path library_;
        std::filesystem::path host_;
    };
}
