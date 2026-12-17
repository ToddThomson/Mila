/**
 * @file Assistant.ProjectPrograms.ixx
 * @brief The programs a project's build made, which the Project Explorer lists under *Programs* for the person to run
 *        (AssistantProjects.md 4.6, Todd, 2026-12-07: "Let's just build it as a first try").
 */

export module Assistant.ProjectPrograms;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief Whether @p file is a program this computer runs: on Windows a `.exe`; on macOS an application bundle
     *        (`.app`) or an executable file in Mach-O form; on Linux an executable file in ELF form. A script is not.
     */
    export bool isProgram( const std::filesystem::path& file );

    /**
     * @brief The programs in @p root, newest first: `[{path, name, built, window}]`, `path` relative to the root in UTF-8
     *        with `/` between its parts, `name` its file name, `built` when it was last written (ISO 8601, UTC), `window`
     *        whether it opens a window of its own (Assistant.ProgramKind).
     *
     * Ignored folders are searched, since a build's output is usually ignored, but never `.git`, `.mila`, a build
     * system's own working folders (CMake's `CMakeFiles` among them, whose compiler checks make programs nobody wrote)
     * nor a dependency store. The search stops at a depth of 8 below the root, after 20,000 entries, and at 50 programs;
     * an application bundle is a program and is not searched.
     */
    export nlohmann::json findPrograms( const std::filesystem::path& root );
}
