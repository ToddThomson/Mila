/**
 * @file Assistant.ProgramSetup.Posix.ixx
 * @brief Assistant.ProgramSetup where commands do not run yet: Linux, whose container is not built (ContainedPrograms.md
 *        4.11).
 *
 * One of three candidate files for Assistant.ProgramSetup; this one is compiled everywhere but Windows and macOS.
 */

export module Assistant.ProgramSetup;

import std;

import Mila;

namespace Mila::Assistant
{
    /**
     * @brief The build tools a command may use: none, since no command runs here.
     *
     * The session asks for these only once a container has opened, which none does here, so these answer
     * a question that is never asked; they keep the session one program on every platform.
     */
    export class ProgramSetup
    {
    public:

        /// MXC's library, beside the session.
        static constexpr std::string_view kMxcLibrary = "libmxc_ffi.so";

        [[nodiscard]] static std::string toolsLine( const Mila::Agents::ProgramFolders& )
        {
            return {};
        }

        [[nodiscard]] static Mila::Agents::ProgramFolders find()
        {
            return {};
        }

        [[nodiscard]] static Mila::Agents::ProgramFolders forHome( Mila::Agents::ProgramFolders programs, const std::filesystem::path& home )
        {
            programs.home = home;

            return programs;
        }

        static void writeGitIdentity( const std::filesystem::path& )
        {
        }
    };
}
