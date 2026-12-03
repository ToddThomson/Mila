/**
 * @file Assistant.CommandShell.Windows.ixx
 * @brief The shell Mila Assistant's commands run in on Windows: Windows PowerShell 5.1 (ContainedPrograms.md section 5).
 *
 * One of two candidate files for Assistant.CommandShell; this one is compiled on Windows.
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
        static constexpr std::string_view kName = "Windows PowerShell";
        static constexpr std::string_view kPromptPart = "run_powershell";

        /// In the run's home.
        static constexpr std::string_view kScriptName = "command.ps1";

        /**
         * @brief The command as a script, run one top-level statement at a time: a program that exits with a code
         *        other than 0 ends the run with that code, so a failed build joined to a run by `;` reads as failed and
         *        nothing after it runs. Otherwise the exit code is 1 when the last statement failed, else 0.
         *
         * Only a program's exit code stops the run: a cmdlet's error does not, since `-ErrorAction SilentlyContinue`
         * reads as failed too and is how a step is let fail. The statements run dot-sourced, so a variable or
         * function one defines is there for the next. The byte order mark makes Windows PowerShell 5.1 read the
         * script as UTF-8, not the system's code page.
         */
        [[nodiscard]] static std::string script( const std::string& command )
        {
            return "\xEF\xBB\xBF[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
                "$ProgressPreference = 'SilentlyContinue'\n"
                "$milaCommand = {\n"
                + command + "\n"
                "}\n"
                "$milaStepSucceeded = $true\n"
                "foreach ( $milaStep in $milaCommand.Ast.EndBlock.Statements )\n"
                "{\n"
                "    $global:LASTEXITCODE = 0\n"
                "    . ( [scriptblock]::Create( $milaStep.Extent.Text + \"`n\" + '$milaStepSucceeded = $?' ) )\n"
                "    if ( $LASTEXITCODE )\n"
                "    {\n"
                "        [Console]::Error.WriteLine( \"Stopped: ``$( ( $milaStep.Extent.Text -split \"`n\" )[ 0 ].Trim() )`` "
                "exited with code $LASTEXITCODE, so nothing after it ran.\" )\n"
                "        exit $LASTEXITCODE\n"
                "    }\n"
                "}\n"
                "if ( -not $milaStepSucceeded ) { exit 1 }\n";
        }

        /**
         * @brief Windows PowerShell 5.1 running the script from its file, so no quoting of the model's text can
         *        change the command line, and errors come back as text (`-EncodedCommand` sends them as CLIXML).
         *
         * Execution policy is set for this process only, so `npm`, which PowerShell finds as `npm.ps1`, runs. The
         * script's path is Mila's own, and a Windows path holds no quotation mark.
         */
        [[nodiscard]] static std::string commandLine( const std::filesystem::path& script_file )
        {
            const char* system_root = std::getenv( "SystemRoot" );
            const std::string root = system_root != nullptr && *system_root != '\0' ? system_root : "C:\\Windows";
            const std::u8string file = std::filesystem::path( script_file ).make_preferred().u8string();

            return "\"" + root + "\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoLogo -NoProfile -NonInteractive "
                "-ExecutionPolicy Bypass -File \"" + std::string( file.begin(), file.end() ) + "\"";
        }
    };
}
