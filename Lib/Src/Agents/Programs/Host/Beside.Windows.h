/**
 * @file Beside.Windows.h
 * @brief mila-program-host's window mode on Windows: runs one program with a window beside Mila, on the person's own
 *        desktop, held to its container and outlined (Apps/Assistant/AssistantWindowPrograms.md 5).
 */

#pragma once

namespace Mila::ProgramHost
{
    /**
     * @brief Runs the program the request describes beside Mila until it ends, Mila says "end" on standard input,
     *        standard input closes or Mila's process ends; then writes the result to standard output as one JSON line.
     *
     * @param request_file MXC's request, written by MxcProgramContainer; deleted once read.
     * @param library MXC's library.
     * @param title The program's name, for what the result says when it could not start.
     * @param mila Mila's process id, watched so the run ends with Mila even if another process holds Mila's end of the
     *        pipe open.
     * @return The host's exit code: 0 when a result was written, whatever the program's own code.
     */
    int runBeside( const wchar_t* request_file, const wchar_t* library, const wchar_t* title, unsigned long mila );
}
