/**
 * @file Assistant.ProgramSetup.Posix.ixx
 * @brief Assistant.ProgramSetup where commands do not run yet: Linux, whose container is not built (ContainedPrograms.md
 *        4.11).
 *
 * One of three candidate files for Assistant.ProgramSetup; this one is compiled everywhere but Windows and macOS.
 */

module;

#include <stdio.h>
#include <sys/wait.h>

export module Assistant.ProgramSetup;

import std;

import Mila;

namespace Mila::Assistant
{
    // Of module linkage rather than internal, since the exported class's members use them.
    namespace ProgramSetupDetail
    {
        /// What a command printed on the host, without its last line end; nothing when it failed.
        inline std::optional<std::string> output( const std::string& command )
        {
            FILE* stream = popen( ( command + " 2>/dev/null" ).c_str(), "r" );

            if ( stream == nullptr )
                return std::nullopt;

            std::string text;
            std::array<char, 1024> buffer{};

            while ( const std::size_t count = fread( buffer.data(), 1, buffer.size(), stream ) )
                text.append( buffer.data(), count );

            const int status = pclose( stream );

            if ( !WIFEXITED( status ) || WEXITSTATUS( status ) != 0 )
                return std::nullopt;

            while ( !text.empty() && text.back() == '\n' )
                text.pop_back();

            return text;
        }
    }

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

        /// The program that runs a script with a window of its own: none, since no program runs here.
        [[nodiscard]] static std::optional<std::filesystem::path> windowInterpreter( const std::filesystem::path&,
            std::span<const std::filesystem::path> )
        {
            return std::nullopt;
        }

        /// The name and email of the person's own Git configuration, and nothing else of it, each empty where it has
        /// none (MilaAssistant.md 3.7).
        [[nodiscard]] static std::pair<std::string, std::string> gitIdentity()
        {
            using namespace ProgramSetupDetail;

            return { output( "git config --global user.name" ).value_or( "" ),
                output( "git config --global user.email" ).value_or( "" ) };
        }
    };
}
