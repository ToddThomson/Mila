/**
 * @file Assistant.ProgramTool.ixx
 * @brief Mila Assistant's run_program and program_result tools: a program with a window that a chat built, opened
 *        beside Mila through the call's grant, and how it ended once the person closed it (Apps/AssistantWindowPrograms.md 3).
 */

export module Assistant.ProgramTool;

import std;
import Mila;
import Assistant.ProgramResults;
import Assistant.WindowRuns;

namespace Mila::Assistant
{
    /**
     * @brief Opens a program with a window in the chat's folder beside Mila and returns as it opens, so the reply and
     *        the conversation go on while it runs; how it ended is read with program_result.
     *
     * run_program is asked every time, never once for the chat, since a rebuilt program is a new one. A console program
     * is refused in words, for run_command to run.
     */
    export class ProgramTool
    {
    public:

        static constexpr std::string_view kName = "run_program";
        static constexpr std::string_view kResultName = "program_result";

        /// The program that runs a script with a window of its own, such as pythonw.exe for a `.py`; nothing where none
        /// was found. The application's to choose, from the tools a command is given (ProgramSetup::windowInterpreter).
        using Interpreter = std::function<std::optional<std::filesystem::path>( const std::filesystem::path& script )>;

        /// What the person is shown run_program touches: the chat's folder to read, and a program run.
        static Mila::Agents::ToolNeeds needs() noexcept;

        /**
         * @brief run_program's `path`, the program inside the chat's folder: started beside Mila on a thread of its own.
         *
         * A Python program (`.py`, `.pyw`) is run by @p interpreter's pythonw (Todd, 2026-12-19: "Do both steps, Python
         * and run_program scripts"); every other must be a program with a window of its own.
         *
         * @param chat The chat whose call it is, which the run is said with and its ending kept for.
         * @param closed Told how the run ended, once it has.
         */
        [[nodiscard]] static Mila::Agents::ToolResult run( const std::string& arguments, const Mila::Agents::ToolGrant& grant,
            WindowRuns& windows, std::string chat, WindowRuns::Closed closed, const Interpreter& interpreter = {} );

        /// program_result's `path`: how @p chat's latest run of it ended, or that it is still open.
        [[nodiscard]] static Mila::Agents::ToolResult result( const std::string& arguments, ProgramResults& results,
            const WindowRuns& windows, std::string_view chat );

        /// How a run ended as the model reads it: its result, or why it could not run.
        [[nodiscard]] static ProgramResults::Ending ending( const Mila::Agents::ProgramResult* result, std::string_view problem,
            std::string_view name );

        /// What the model reads of a program that ran beside Mila.
        [[nodiscard]] static std::string describe( const Mila::Agents::ProgramResult& result, std::string_view name );
    };
}
