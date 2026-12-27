/**
 * @file ProgramContainer.ixx
 * @brief What a grant runs a program through: one run at a time held to what the grant decided.
 */

export module Agents.ProgramContainer;

import std;
import Agents.ContainedRun;
import Agents.ProgramResult;

namespace Mila::Agents
{
    /**
     * @brief The container a grant holds, as it holds its transport (ContainedPrograms.md 3).
     *
     * A run, and everything it starts, reaches the run's folders as given, its program folders to read, and the
     * network only when given it, public addresses alone. Nothing it starts outlives it.
     */
    export class ProgramContainer
    {
    public:

        virtual ~ProgramContainer() = default;

        /**
         * @brief Runs a program and waits for it, ending it when its time runs out or stop is requested.
         *
         * @throws std::runtime_error when it could not be started, or when its folders could not be checked within
         *         its time; the message says which.
         */
        virtual ProgramResult run( const ContainedRun& run, std::stop_token stop ) const = 0;

        /**
         * @brief Starts a program in a console window of its own, the person's to read and type into, held as a run is
         *        held, and returns once it has started; the window stays open after the program ends
         *        (Apps/Assistant/AssistantProjects.md 4.6.1). The program has no time limit: it ends when it ends or the person
         *        closes its window. `run.time` bounds only the check of its folders.
         *
         * @return Nothing once it has started, or why it could not be; a container that has no such window says so.
         */
        virtual std::expected<void, std::string> runInConsole( const ContainedRun&, std::string_view ) const
        {
            return std::unexpected( std::string( "this computer cannot run a program in a window of its own yet" ) );
        }

        /**
         * @brief Whether runBeside can run a program with a window here, so an application offers it only where it
         *        can.
         */
        virtual bool runsWindowPrograms() const noexcept
        {
            return false;
        }

        /**
         * @brief Runs a program with a window of its own beside the application's, on the person's own desktop, and
         *        waits until it ends, the person closes it or stop is requested (Apps/Assistant/AssistantWindowPrograms.md 5).
         *
         * Whatever `run` asks, the program reads its folders and writes none of them, its home is a scratch folder
         * of its own removed when the run ends, and it has no network: it can read the screen, so what it reads must
         * have nowhere to go. It has no time limit; `run.time` bounds only the check of its folders. `title` names
         * the program to the person.
         *
         * @return The result once it has ended, or why it could not start; a container that has no such run says so.
         */
        virtual std::expected<ProgramResult, std::string> runBeside(
            const ContainedRun&, std::string_view, std::stop_token ) const
        {
            return std::unexpected( std::string( "this computer cannot run a program with a window yet" ) );
        }
    };
}
