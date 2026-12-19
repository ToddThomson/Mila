# Mila Assistant: Programs With a Window, Run Beside Mila

How a program a Code Project builds, one with a window of its own, runs contained on the person's own desktop beside
Mila Assistant's window: the grant it needs, the ways out it still has and what narrows them, the tool the model calls,
and the window mode of `mila-program-host`. This is R2 of `AssistantProjects.md` 4.6.1, changed from a desktop of
Mila's own to the person's desktop.

**Status:** design worked out with Todd 2026-12-16 (read from `dev` at `0.21.0-dev+199`); Todd's decision (section 2)
taken the same day. **Windows part built and its automated tests passing** at `0.21.0-dev+201` (2026-12-19, section
9), the calculator run beside Mila through MXC among them; the hand measurements of `Notebooks/MxcConformance.md` 7.9
are not made yet, so R2 is not called built. **macOS and Linux have no part yet** (section 8), so the feature is not
done.

---

## 1. What it is for

Todd asks in a chat for a calculator with a window. Mila writes it and builds it with `run_command`, as it builds a
console program today: C++ with CMake, Ninja and `cl`, and C# with `dotnet build`, both build in the container now
(`Notebooks/MxcConformance.md` 7.1). Until this, nothing could run the result: no model tool ran a program, and the
Programs list's *Run* opened a console program only. A program with a window started through `run_command` would open
on Mila's hidden command desktop (`ContainedPrograms.md` 4.4) and wait there until the call's time ran out.

## 2. Decided

- **Beside Mila, on the person's own desktop, for now** (Todd, 2026-12-16: "For now 1 is fine"). Not a desktop of
  Mila's own with the screen switched to it (R2 as `AssistantProjects.md` 4.6.1 first had it), so the person keeps
  their other windows and the taskbar. It is a wider grant than R1's, with its own warning, which names the two
  openings of section 4 plainly. Windows Sandbox (section 7) stays the later way to close them.
- **The design is the one to try** (Todd, 2026-12-16: "Okay, the design look good to try"), with the defaults of
  section 6.
- **Built here as a branch** for Todd to build and test on his own machine (Todd, 2026-12-16: "I'd like to have this
  implemented and built here. I understand that testing will need to happen locally"), the tests in Mila's own test
  structure (Todd, the same day: "will you please follow the Mila testing structure that in place"). Brought onto
  `dev` locally and built there on 2026-12-19 (Todd: "All work will now be done locally until we push to Github
  dev").
- **The call returns as the program opens, and Mila replies on its own when it closes** (Todd, 2026-12-19, after the
  first run held its reply for the seven and a half minutes the calculator was open, with nothing said and the window
  updated only once it closed: "The conversation between the user and the master should be realtime"; "have Mila
  start its own reply when the calculator closes"). This replaces the first design's call that waited for the window.
- **A Python program with a window runs beside Mila too** (Todd, 2026-12-19, of the Calculator App's tkinter program,
  which never ran: "Do both steps, Python and run_program scripts"). Python is one of the tools a command is given
  (`ContainedPrograms.md` 5), and `run_program` takes a `.py` or `.pyw`, run by that Python's `pythonw.exe`.

## 3. The flow

1. The person asks in a chat for a program with a window.
2. Mila writes it and builds it with `run_command`.
3. Mila says in a sentence that it opens beside Mila, then calls `run_program` with the program's path in the chat's
   folder. The chat shows the card for it every time, never once for the chat, so a rebuilt program is asked about
   again.
4. On the person's yes the window opens beside Mila, outlined, and the call returns at once: the reply ends with Mila
   saying what it did, and the person talks to Mila while the program runs. *End* on the call's line ends it.
5. When the person closes the window, or presses *End*, the chat gets the app's line (*calc.exe was closed.*) and Mila
   replies on its own, its `program_result` call placed by the session: the exit code and what the program wrote to
   standard output and error, so Mila can fix a crash or a wrong answer.
6. If a reply is under way then, or the person has moved to another chat, nothing starts: the chat's next message
   carries the result, since every turn places `program_result` for an ending the model has not read. A person who
   writes while Mila's own reply runs stops it and is answered at once, never refused.

The program's output reaches the model as a tool result, never as the person's words, and `run_program`'s own result
already marked the chat as having read from outside, so nothing it prints is taken as an instruction from the person.

The program can also be run from the Project Explorer's *Programs*, as a console program is (`AssistantProjects.md`
4.6.1): the sheet before it runs says it opens beside Mila, the grant is kept for that build, and a rebuild asks again.
No reply follows a run from *Programs*: the person started it.

## 4. Ways out on the person's desktop

Measured on Windows with a contained C program (`Notebooks/MxcConformance.md` 5 and 7.5) unless the row says otherwise.

| Way out | Contained on the person's desktop | What closes or narrows it |
|---|---|---|
| Seeing or messaging other programs' windows, the taskbar | Refused | MXC's job UI limits on handles and atoms, as today |
| Injecting keys or clicks into other programs | Refused | MXC's `injection: false` |
| The clipboard | Refused | MXC's `clipboard: none`. Copying a result out could be a later grant; pasting in stays off, since it reads whatever the person copied last |
| Desktops, shutdown, system and display settings | Refused | MXC, as measured in 5 |
| The person's typing in other programs (low-level hook, raw input, `GetAsyncKeyState`) | Refused, 0 of 6 keys | Holds today, but MXC lists hooks and raw input as limits still to come, so the refusal rests on the container's integrity level. Measured again with every MXC version |
| **Reading the screen** | **Accepted** | Not closable in MXC 1.2. Mila hides its own window from capture while a window program runs. The program has no network, no clipboard and no folder that outlives the run, so what it reads has nowhere to go. Other programs' windows stay readable |
| **Making itself topmost, covering the screen, drawing a fake sign-in or a fake Mila sheet** | **Accepted** | Not closable in MXC 1.2. The host clears topmost on the program's windows, draws a border in Mila's blue around each, and Mila offers *End*. A fake sign-in could catch a typed password but has nowhere to send it. It cannot press Mila's own buttons, since injection is refused |
| Taking the foreground, so the person's typing lands in it | Refused or accepted, varying with timing | An MXC field is still to come. The host counts the times it took it, and the model is told |
| Opening a link or another program through the shell | Not measured | Must be refused, since a browser opened for it would reach the network. Measured first (section 9) |
| Drag and drop onto it, UI Automation of other windows, the mouse | Not measured | Measured (section 9) |
| Its title and taskbar button | Any name it likes | Mila's border and the Programs row name the real program |

## 5. What Mila builds

Built on Windows at `0.21.0-dev+201` (section 9).

- **`Agents.ProgramContainer::runBeside`** (`Lib/Src/Agents/Programs/ProgramContainer.ixx`): runs a program with a
  window beside the application's, waits until it ends and returns its exit code and output. A container that cannot
  says so in words, and `runsWindowPrograms()` tells the application whether to offer it. Whatever the run asks, the
  container gives a window program its folders to **read** only, a scratch folder of its own as its home, removed
  when the run ends, and no network. Its temporary folder is where MXC puts every run's, in the run's own
  AppContainer profile (`Notebooks/MxcConformance.md` 7.1), which MXC removes as the run ends (measured
  2026-12-19).
- **`Agents.ToolGrant::runWindowProgram`**: the program named inside the granted folders, run beside the application
  through the grant's container, as `runProgram` runs a command.
- **`MxcProgramContainer::runBeside`**, Windows (`MxcProgramContainer.Windows.ixx`): writes MXC's request as for a
  command (the `ui` section unchanged: clipboard `none`, injection off), with no time limit, to the session's own
  temporary folder, and starts `mila-program-host.exe --beside` with a pipe in each direction and Mila's process id.
  It reads the host's result from one; on stop it writes `end` to the other. Mila's ends of the pipes are never
  inheritable, so no process another thread starts meanwhile can hold them open. The host is not put in a job object:
  a job of the host's would nest with MXC's own, which is not measured, so the pipe and Mila's process are the
  watchdogs.
- **`mila-program-host --beside`**, Windows (`Host/main.Windows.cpp`): no console. It starts the run from the person's
  desktop with MXC's output streams, reads them on two threads up to 64 KB each, and on a thread of its own watches
  the program's windows from outside the container: every 100 ms, and on each window event, it finds the visible
  top-level windows of the processes the run started (its own descendants, each known by its id and the time it
  began, since Windows gives an ended process's id to another, so the person's own windows are never taken for the
  program's), clears topmost on each, and keeps a click-through border window in Mila's blue just above each in the
  z-order. It ends the run when Mila says `end`, the pipe from Mila breaks or Mila's process ends (Mila closed or
  crashed), and writes the result as one JSON line: exit code, output,
  errors, the bytes past each cap, whether it was ended, and how many times it took the foreground.
- **Telling window programs apart:** `Assistant.ProgramKind` reads the PE header's subsystem (`IMAGE_SUBSYSTEM_WINDOWS_GUI`
  is a window program, `..._CUI` a console one). A Mac application bundle is one too; on Linux every program is a
  console one until its container is built.
- **`run_program`**, the model's tool (`Assistant.ProgramTool`): offered beside `run_command` where the container runs
  window programs; refuses a console program in words ("run it with run_command"); asked on the chat's card every
  time (`SessionProcess::askAboutCall`); starts the run on a thread of its own, holding a copy of the call's grant,
  and returns as it opens.
- **A Python program**: a `.py` or `.pyw` has no header to read, so `run_program` runs it with the `pythonw.exe` of the
  Python a command is given (`ProgramSetup::windowInterpreter`, chosen by the session, never the model), or refuses in
  words where there is none. `Agents.ToolGrant::runWindowProgram` takes that interpreter and runs it only from a program
  folder the grant holds, before the script, which starts in its own folder; whatever window Python opens is the run's,
  outlined as any other. The Programs list still lists `.exe` programs only.
- **`program_result`**, offered with it: how the chat's latest run of a program ended, or that it is still open.
  Never asked about, since it reads only what `run_program`'s own call brought in. The session places it in Mila's
  own reply as the program closes (`SessionProcess::programClosed`, through the internal request
  `internal.program_closed`), or in the chat's next turn; `Assistant.ProgramResults` keeps each ending until read.
- **`Assistant.WindowRuns`**: the window programs running, each by a number of its own and the chat that ran it. Says
  `program.window_opened` and `program.window_closed` to the window and the page, ends one on `program.end`, and
  tells a chat's run's ending to the session, never one ended as Mila closes.
- **The call's line** (`Ui/views/transcript.js`): *End {name}* while the program it opened is still beside Mila; the
  app's line before Mila's own reply is drawn as the app's, not the person's (`turn.app_line`, and `app` on the
  stored message).
- **The Programs row and its sheet** (`Ui/views/explorer.js`, `Ui/format.js`): the sheet for a window program says what
  section 6 of the grant says, its yes is *Run beside Mila*; the row of a running window program shows *End*.
- **Mila's window hidden from capture** while any window program runs (`Window/src/capture-guard.js`, Electron's
  `setContentProtection`). Meanwhile Mila shows blank in the person's own screenshots and screen shares too.
- **The grant kept per build** in `granted-programs.json` as R1's is, marked `beside`, so a grant to run a build in a
  console does not run it beside Mila, and a rebuild asks again.
- **What the model is told** (`Prompts/general.json`, `run_program`): say in a sentence that the program opens beside
  Mila before calling it; it opens when the user agrees and the reply goes on, so end it rather than wait; how it
  ended comes through `program_result` once the user closes it, to be told in a sentence or two and fixed when it
  failed; it has no network, clipboard or way to save in the folder; and it should print what needs checking as it
  closes.

### The grant (as written)

*Run calc.exe beside Mila?*

*Mila built this program, and nobody has checked what it does or what it brought in to be built. It can see what's on
your screen while it runs, and it can draw over other windows, so don't type a password into anything it shows.*

| | |
|---|---|
| Program | `build/calc.exe` |
| It can | Read this project's folder, see your screen and draw over other windows |
| It cannot | Reach the internet, your clipboard, your other programs or change any folder |

*Mila hides its own window from it and outlines its windows. When it is built again, Mila asks again.*
Buttons: *Not now* and *Run beside Mila*.

## 6. Defaults

Each stands unless Todd chooses otherwise (proposed 2026-12-16, no objection).

| Choice | Default | Why | What it costs |
|---|---|---|---|
| What a window program may write | The project read-only; a scratch home of its own and its temporary folder, both removed when the run ends | What it reads off the screen cannot be saved where Mila, a command or git picks it up later | A program that saves files, an editor say, cannot save into the project; that becomes a wider grant later |
| When Mila closes | The program ends with Mila | The border, *End* and Mila's hidden window only work while Mila runs | Differs from R1, whose console programs stay open after Mila closes |
| Mila hidden from screen capture | On, only while a window program runs | The chat is what a hostile program would most want to read | Mila shows blank in the person's own screenshots and screen shares meanwhile |
| The first test program | A calculator in C++ with plain Win32, built with CMake, Ninja and `cl` | That build is measured in the container today (7.1), and a plain Win32 window is closest to the program 7.5 measured | C# WinForms comes second, as the toolkit measurement, not built yet |

**Open (Claude, not yet Todd's):** a hotkey for *End*; whether the host's count of foreground takes should end the run
rather than tell the model; copying a result out through the clipboard.

## 7. A stronger option for later

MXC's Windows Sandbox backend runs a program in a light VM whose window sits beside Mila. Inside it the program can read
no screen and draw over nothing outside its own window. The costs: Windows Pro or higher with the feature turned on, one
VM per sign-in, seconds to start, and every runtime library the program needs present in the VM. MXC ignores the `ui`
section there. MXC's isolation sessions are no help: their windows are never shown to the person.

## 8. macOS and Linux

- **macOS:** not built. Seatbelt's `guiAccess` (deprecated in MXC 1.2 for lists of specific grants) needs measuring
  first. The system's own Screen Recording permission may already stop the screen read, unless macOS counts Mila as
  the responsible app and Mila holds that permission. The Mac container's `runsWindowPrograms()` is false, so the
  tool is not offered and an application bundle is still refused in words.
- **Linux:** no container yet (`ContainedPrograms.md` phase 4), so nothing runs there.

## 9. Testing

The tests are where Mila keeps them (`Testing.md`, `CLAUDE.md` *Build*), each named as the suite names its tests: what
is refused beside what is accepted.

Run at `0.21.0-dev+201` on 2026-12-19, built with `cl` (MSVC 19.51, Release, every target, no warnings):

| Where | What | Run |
|---|---|---|
| `Apps/Assistant/Session/Tests/ProgramKind.cpp` (`AssistantSessionTests`) | A GUI and a console PE header told apart, beside a file that is not a program and a Mac bundle | Passed on Windows, with the whole suite (274) |
| `Apps/Assistant/Session/Tests/WindowRuns.cpp` | Opened and closed said, *End* reaching only its own run, a stopped reply ending it, a failing run closed with its problem, all runs ended as the session ends | Passed on Windows |
| `Apps/Assistant/Session/Tests/ProgramRunner.cpp` | A window program's sheet says beside and read-only; a console grant does not run it beside; a rebuild asks again; *End* answered by the window runs | Passed on Windows. The window tests are Windows-only, since on Linux and macOS a PE file is not a program |
| `Apps/Assistant/Session/Tests/ProgramTool.cpp` | A console program refused in words beside a window program run; a file outside the chat refused; the call returning as the program opens and `program_result` reading its ending once, a failed exit as failed, one still open as open | Passed on Windows |
| `Lib/Tests/Agents/ToolGrant.Programs.cpp` (`MilaTests`, Windows) | The grant hands the container the program's final path, its folders read-only; with MXC: the calculator run beside, its output returned, ended by stop, its write to the project refused beside its write to its temporary folder accepted, that folder and the scratch home gone after | Passed on Windows, MXC's part with `MILA_MXC_LIBRARY` naming a copy of MXC's library with `mila-program-host.exe` beside it. Without that, or without the calculator built, MXC's part skips |
| `Lib/Tests/Agents/Programs/Calculator/` | The test program: a Win32 calculator in C++, with `--press`, `--close-after`, `--write` and `--write-temp` for the tests, printing its result as it closes | Built with `cl` and run by the tests above |
| `Lib/Src/Agents/Programs/Host/Beside.Windows.cpp` | The host's window mode | Built with `cl` and run by the tests above; the outline, topmost and the foreground count are measured by hand (below) |
| `Apps/Assistant/Ui/tests/programs.test.js` (`npm test` in `Ui`) | The sheet's and the card's words for a window program; the run found for its row; the mock's window run, *End* reaching only its own run | Passed on Windows (331, 1 skipped). The *End* button itself is drawn in `explorer.js`, which no node test draws |
| `Apps/Assistant/Window/tests/capture-guard.test.js` (`npm test` in `Window`) | Capture hidden while any window program runs, shown again after the last | Passed on Windows (27) |

**Measured by hand on Windows before it is called built**, as R1 was, and recorded in
`Notebooks/MxcConformance.md` 7.9: the calculator and a WinForms, WPF, Qt and Electron window; a GPU-drawn window; the
mouse; two monitors; Ctrl+Alt+Del and the lock screen while it runs; the sheet and the card read by Todd; *End*; the
border following the window and gone after; topmost cleared; Mila blank in the program's own screen read and in a
screenshot; the shell refusal; drag and drop; UI Automation; Mila closed and crashed while it runs; the foreground count.

## 10. Relationship to other specs

`AssistantProjects.md` 4.6.1 (R2 points here); `ContainedPrograms.md` (the container, the grant, the host);
`Notebooks/MxcConformance.md` 5, 7.4, 7.5 and 7.9 (the measurements); `AssistantInterface.md` 5.5 (the card).
