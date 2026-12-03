/**
 * @file Assistant.CommandShell.Posix.ixx
 * @brief The shell Mila Assistant's commands run in on macOS: zsh, present on every Mac (ContainedPrograms.md 11.5).
 *
 * One of two candidate files for Assistant.CommandShell; this one is compiled everywhere but Windows. Commands do not
 * run on Linux yet, and which shell they will use there is decided with its container.
 */

export module Assistant.CommandShell;

import std;

namespace Mila::Assistant
{
    /// How a command the model wrote is written to a file and run from it.
    export class CommandShell
    {
    public:

        /// The shell as a tool's description names it, and the passage of the prompt that is about it.
        static constexpr std::string_view kName = "zsh";
        static constexpr std::string_view kPromptPart = "run_zsh";

        /// In the run's home.
        static constexpr std::string_view kScriptName = "command.sh";

        /**
         * @brief The command as a script that ends at the first step that fails, with that step's exit code, as the
         *        Windows script does, and says so on standard error.
         *
         * A failure anywhere in a pipeline is the pipeline's, so a build piped to `tail` still reads as failed. A step
         * whose failure is handled (`a || b`, `if a`) does not end it. A pattern that matches nothing stays as written,
         * as in bash, which models write for. The setup is the first line alone, so the command's lines keep their
         * numbers less one.
         */
        [[nodiscard]] static std::string script( const std::string& command )
        {
            return "setopt err_exit pipe_fail no_nomatch; TRAPZERR() { print -u2 -r -- \"Stopped: line "
                "$(( ${funcfiletrace[1]##*:} - 1 )) exited with code $?, so nothing after it ran.\" }\n" + command + "\n";
        }

        /// zsh running the script from its file, reading none of the person's startup files.
        [[nodiscard]] static std::string commandLine( const std::filesystem::path& script_file )
        {
            std::string quoted;

            for ( const char character : script_file.string() )
            {
                if ( character == '\'' )
                    quoted += "'\\''";
                else
                    quoted += character;
            }

            return "/bin/zsh -f '" + quoted + "'";
        }
    };
}
