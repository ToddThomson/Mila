/**
 * @file Assistant.ProgramKind.ixx
 * @brief Whether a program a project built opens a window of its own or runs in a console, read from the program's
 *        own header (Apps/Assistant/AssistantWindowPrograms.md 5).
 */

export module Assistant.ProgramKind;

import std;

namespace Mila::Assistant
{
    /// How a program runs: in a console, with a window of its own, or not a program Mila can tell.
    export enum class ProgramKind
    {
        Console,
        Window,
        Unknown
    };

    /// The first bytes of a program read to tell its kind; a PE header lies well within them.
    export inline constexpr std::size_t kProgramHeadBytes = 4096;

    /**
     * @brief The kind of a program from its first bytes.
     *
     * A Windows program's PE header names its subsystem: the graphical one is a window program, the console one a
     * console program. An ELF or Mach-O program, or a script, runs in a console until its platform's container runs
     * windows (Apps/Assistant/AssistantWindowPrograms.md 8). Anything else is Unknown.
     */
    export ProgramKind programKindOf( std::string_view head ) noexcept;

    /// The kind of the program at @p program: an application bundle is a window program; a file is read for its head.
    export ProgramKind programKindOf( const std::filesystem::path& program );
}
