/**
 * @file Assistant.ProgramTool.ixx
 * @brief Mila Assistant's run_program tool: a program with a window that a chat built, run beside Mila through the
 *        call's grant, and what it printed once it closed (Apps/AssistantWindowPrograms.md 3).
 */

export module Assistant.ProgramTool;

import std;
import Mila;
import Assistant.WindowRuns;

namespace Mila::Assistant
{
    /**
     * @brief Runs a program with a window in the chat's folder beside Mila, waits until it closes, and gives the model
     *        its exit code and output.
     *
     * Asked every time, never once for the chat, since a rebuilt program is a new one. A console program is refused in
     * words, for run_command to run.
     */
    export class ProgramTool
    {
    public:

        static constexpr std::string_view kName = "run_program";

        /// What the person is shown the tool touches: the chat's folder to read, and a program run.
        static Mila::Agents::ToolNeeds needs() noexcept;

        /// `path`, the program inside the chat's folder.
        [[nodiscard]] static std::string run( const std::string& arguments, const Mila::Agents::ToolGrant& grant, WindowRuns& windows,
            std::stop_token stop );

        /// What the model reads of a program that ran beside Mila.
        [[nodiscard]] static std::string describe( const Mila::Agents::ProgramResult& result, std::string_view name );
    };
}
