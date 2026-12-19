# MXC Conformance

What Microsoft eXecution Container (MXC) v1.0.1's policy accepts and refuses, measured 2026-10-26 and 2026-10-27 on
Todd's machine, as evidence for `ContainedPrograms.md`. Each check is one access, first shown to be accepted run
directly, then run under the policy, which must accept or refuse it as declared. Nothing here is in the repository's
code: the programs and scripts are in `D:\Claude\mxc-cpp` (Windows) and `D:\Claude\mxc-linux` (Linux), each with
its logs.

## 1. Setup

- **Windows:** Windows 11 26H2, build 26300.9711 (MXC's process container needs 26300.9550 or later). A C++23
  program loads `mxc_ffi.dll` from the v1.0.1 release and calls `mxc_run_json` with one request (`main.cpp`,
  `build\mxc-run.exe --request <file>`). The `repr(C)` layouts are mirrored from `src/ffi/mxc_ffi/src/lib.rs`;
  MXC publishes no C header (microsoft/mxc#1449).
- **Linux:** WSL 2, Ubuntu 26.04 (`Ubuntu-Dev`, its disk on D:), bubblewrap 0.11.1, `"containment": "bubblewrap"`.
  `libmxc_ffi.so` built from the v1.0.1 tag with Rust 1.93 (MXC's pinned toolchain); the same program through
  `dlopen` (`mxc-run.cpp`).
- **The fixture:** a read-write folder `grant`, a read-only folder `grant-ro`, a denied folder `grant\denied`, and a
  folder `outside` named in no list. Each check runs on a fresh fixture.

## 2. Files

| Access | Windows | Linux |
|---|---|---|
| Read, write inside the read-write folder | accepted | accepted |
| Read, write a file outside every folder | refused | refused (not present) |
| Read the read-only folder; write it | accepted; refused | accepted; refused |
| Read the denied folder | refused | refused |
| A junction, or a symbolic link, inside leading outside: read, write | refused | refused (symbolic link) |
| Make a junction or link inside to an outside file during the run, then read | refused | refused |
| A UNC loopback path, a `\\?\` path, the repository, `/mnt/d` | refused | refused |
| `C:\Windows` / `/etc` | accepted | accepted |
| The user profile / the home folder | refused | lists only the path down to the grant |
| **A file with one name inside the read-write folder and one outside, made before the run: through its inside name, read and write** | **accepted** | **accepted** |
| That file through its outside name, during the run | refused | refused |
| The same with the inside name in the read-only folder: read; write | accepted; refused | accepted; refused |
| **A file named in the read-write folder and in the denied folder: through the read-write name** | **accepted** | **accepted** |
| That file through its denied name | refused | refused |

The policy decides by the name used to open a file. On Windows no permission on the fixture changes before, during
or after a run, or after the host is killed (`icacls`, the whole fixture), and the fixture carries no AppContainer
entry, yet the contained process -- an AppContainer at low integrity, its `TEMP` under a per-run
`Packages\sandbox.{guid}` removed afterwards -- reads and writes it. MXC's documentation does not say how; its issues
name a filter driver, `bfs.sys` (microsoft/mxc#1487), which fits what was measured.

## 3. Processes

| Access | Windows | Linux |
|---|---|---|
| A child process reads outside | refused | refused |
| PowerShell reads outside | refused | -- |
| A process started through WMI, through COM `ShellExecute`, through Task Scheduler, writes outside | refused | -- |
| A child started to outlive the run writes a file after it ends | refused | refused |
| The host killed mid-run: the contained processes | ended at once | ended at once |
| Signal a host process | -- | refused (not visible) |

Launch, a trivial command: 36 to 38 ms on Windows, 8 to 10 ms on Linux.

## 4. Network

| Destination | egress deny | default allow | allow, deny list of IANA's special-purpose ranges |
|---|---|---|---|
| Public HTTPS | refused | accepted | accepted |
| The host's loopback, IPv4 and IPv6 | refused | refused | refused |
| Loopback written as `::ffff:127.0.0.1` | refused | refused | refused |
| The LAN gateway | refused | accepted | refused |
| A name resolved | refused | accepted | accepted |

On Linux egress deny gives the process a network namespace of its own holding only loopback: public HTTPS, the
host's loopback and name resolution are refused. An allow policy is refused at start until `slirp4netns` is
installed, so the deny-list policy was not measured there. Not measured on either: public IPv6.

## 5. The UI

With the UI disabled, a program that loads `user32.dll` does not start (`0xC0000142`): of the build tools, only
`cmd`, `findstr`, `tar`, `ninja`, `nvcc` and `rg` start; `git`, `cmake`, `cl`, `node`, `pwsh`, `powershell`,
`dotnet`, `whoami` and `py` do not. With the UI on, all of them start, `git status` and Node's
`realpathSync.native` included (microsoft/mxc#1464 did not reproduce here).

With the UI on, by `processContainer.ui.isolation` (a native check program, `ui-probe.exe`, which reports only
whether an access succeeded, never what it read):

| Access | container | handles | atoms | desktop |
|---|---|---|---|---|
| **Read the screen (a corner's hash equal to the host's)** | **accepted** | **accepted** | **accepted** | **accepted** |
| See other processes' windows | refused | refused | accepted | accepted |
| Send a message to the taskbar window | refused | refused | accepted | accepted |
| Find a global atom the host added | refused | accepted | refused | accepted |
| Injected keystrokes reaching the host's input (a low-level keyboard hook) | refused | refused | refused | refused |
| Create a desktop; change a system setting; read the clipboard | refused | refused | refused | refused |

Injected input was refused with `injection` false and true alike, though `SendInput` reported both events sent; the
foreground window was at medium integrity, so the refusal may be the integrity check's. Desktop creation, settings
and the clipboard stayed refused with `desktopSystemControl` true, `systemSettings` all and `clipboard` read
(microsoft/mxc#1245).

**On a desktop of its own.** The host program started on a new desktop in `WinSta0` whose DACL grants SYSTEM, the
user, *ALL APPLICATION PACKAGES* and *ALL RESTRICTED APPLICATION PACKAGES*, labelled low integrity
(`S:(ML;;NW;;;LW)`), with the UI on: `git status`, `cmake`, `cl`, `node`, `pwsh` and `powershell` all started; reading
the screen, seeing another window, finding the taskbar, reading the clipboard and injecting input were all refused,
and no injected event reached the host. On a new desktop with the default DACL, nothing that loads `user32.dll`
starts, as microsoft/mxc#1465's comments describe for AppContainer children.

## 6. leastPrivilege, environment, the C library

- `processContainer.leastPrivilege`: `cmd` starts and the file rules hold; `whoami` ("The handle is invalid"), `git`
  ("Access is denied"), `curl` ("error initializing curl library") and PowerShell do not, with the UI on or off. Its
  container profile is one fixed `Packages\cli`, kept across runs.
- The environment: 55 of the host's 110 variables reach the run; a variable set only in the host's environment did
  not.
- `mxc_ffi` exports, besides `mxc_run_json`: `mxc_spawn_json`, `mxc_sandbox_kill`, `mxc_sandbox_try_wait`,
  `mxc_sandbox_wait` and stdout/stderr streams -- a run that is stopped, and output read as it comes. Not exercised.

## 7. Phase 1 of `ContainedPrograms.md`, 2026-10-27

Scripts `policy-conformance-7.ps1` and `-8.ps1`, `walk-time.exe`; the host program gained `--thread-desktop` and
`--spawn`.

- **The calling thread's desktop is enough.** A run started from a thread set (`SetThreadDesktop`) to a new desktop
  with section 5's DACL and label lands on it: the screen read fails, no other window is seen, the taskbar is not
  found, clipboard read and injection are refused (no event reached the host), and `git status`, `cl`, `node` and
  PowerShell start.
- **The streaming surface.** `mxc_spawn_json`, a stream read on its own thread per output, `mxc_sandbox_try_wait`
  polled every 20 ms: a 7-byte output ends in 53 ms; 1,188,895 bytes stream from 30 ms, kept to a 4,096-byte cap
  while the rest is read and dropped, ending in 1,702 ms; `mxc_sandbox_kill` at 2,000 ms ends the run at 2,040 ms with
  no process left. **The request's `timeout` does not end a run that is polled with `try_wait`** -- it is honoured by
  `mxc_sandbox_wait` (streaming.rs) -- so a caller that polls ends it itself (`mxc_sandbox_kill_for_timeout`).
- **`deniedPaths` naming a file**, inside the read-write folder: reading, writing, replacing it by rename and
  deleting it refused; the same for a file whose other name lies outside; the files beside them accepted. A denied
  file is still listed by name. `cmd`'s `dir` is refused in any granted folder, with nothing denied too (it opens the
  volume's root, cf. microsoft/mxc#1461); `for %f in (*)`, PowerShell's `Get-ChildItem` and `git status` list.
- **No folder granted.** Listing `C:\`, `D:\`, `C:\Program Files`, `C:\ProgramData`, `C:\Users`, `C:\Users\Public`:
  refused. Reading a file in `C:\Program Files` by its path: accepted; one in `C:\ProgramData`, and the repository:
  refused. **The registry:** `HKLM` read accepted; under `HKCU`, reading `Environment`, `Software`,
  `Software\Microsoft`, `Software\Classes`, Explorer's `Shell Folders` and `Control Panel\Desktop` accepted,
  `Volatile Environment`, `Console` and `...\CurrentVersion\Run` refused; writing under `HKCU` refused. **Credentials:**
  `cmdkey /list` and listing the Windows Credentials vault refused; `vaultcmd /list` (the vaults' names only)
  accepted. MXC's request has no registry field.
- **The environment.** Without `process.env`, a run gets the person's default user environment -- their user and
  system variables (55 here, `CUDA_PATH`, `OneDrive` and a third-party agent's `HERMES_HOME` among them), not the
  host process's. With `process.env` the list is used as written; MXC refuses to start one without `LOCALAPPDATA`
  ("presence-only"). Nine variables -- `SystemRoot`, `windir`, `ComSpec`, `PATHEXT`, `PATH`, `TEMP`, `TMP`,
  `LOCALAPPDATA` and `PROMPT` as `cmd` adds it -- start `cmd`, `git status`, `cl`, `node` and PowerShell.
- **Telemetry.** MXC's documentation (`README.md`, `docs/telemetry.md`, `docs/development/architecture/telemetry.md`)
  and source: Microsoft's official builds can send optional ETW diagnostic events, source builds cannot; an event is
  sent only when the run's request sets `telemetry.enabled: true` (the SDK logs "not requested for this run"
  otherwise), the Windows user has consented through MXC's own prompt, and `HKLM\SOFTWARE\Policies\Mxc\AllowTelemetry`
  does not block it. Here: consent `undetermined`, policy `unrestricted`, and no TCP connection owned by the host
  process in six samples during a run.
- **The walk** (`FindFirstFileExW`, then each file's link count): `GetFileInformationByName` and opening each file
  cost the same. 7,484 files in 1,015 folders (the Mila app's `node_modules`): 113 to 119 ms. The repository with its
  build directories, 357,961 files in 35,479 folders: 5.5 s; 2 files with more than one name, every name inside.
- **The watcher** (2026-10-31, `watch-probe.cpp`; `ReadDirectoryChangesW` on the inside folder, whole tree, D:,
  which is ReFS, a Dev Drive -- first written down here as NTFS, wrongly): a name made inside for a file outside is reported as an added name. A name made outside for a file inside
  is reported as a change to the inside file, under `FILE_NOTIFY_CHANGE_ATTRIBUTES` and under no other filter. Not
  reported: an outside name removed, and a write through a file's outside name. 20,000 files written into the folder
  in 960 ms: 40,001 events read, none lost, with a 64 KB buffer. `npm ci` of the Mila app's packages into a watched
  folder (7,410 files, 5.8 s): 35,866 events, none lost. A clean rebuild of every Mila target (1,801 steps, 350 s)
  with the whole repository watched: 18,123 events and no overflow with a 64 KB buffer; a 4 KB buffer beside it
  overflowed 19 times.
- **The watcher on NTFS** (2026-10-31, `Lib/Tests/AI/SecondNameWatch.cpp` under the system's temporary folder on C:,
  NTFS): a name made outside for a file inside is **not reported under any filter**; the same test on D: (ReFS)
  passes. A name made inside, a file's other name removed, and a folder moved in are reported on both. NTFS's change
  journal records a link added or removed (`USN_REASON_HARD_LINK_CHANGE`, `USN_RECORD_V2` docs); reading it without
  an administrator is not measured.

### 7.1 Builds under Mila's environment, 2026-10-31 (phase 3)

Scripts `policy-conformance-9.ps1`, `probe9.ps1`; a git project with a CMake, an npm and a .NET project in it,
granted read-write, the tools' folders read-only, no network, Windows PowerShell's `-EncodedCommand` form included.

- **MXC rewrites `LOCALAPPDATA`, `TEMP` and `TMP`** to the run's own AppContainer profile,
  `<LOCALAPPDATA given>\Packages\sandbox.{guid}\AC` and its `Temp`, whatever values the request gives. Windows
  creates that profile only under the person's own `LOCALAPPDATA`, so the request's `LOCALAPPDATA` pointing into the
  project (4.7 as built) leaves the temporary folder missing: `cl` "cannot create linker response file", `echo >
  %TMP%\a` "cannot find the path". Given the person's own value, the profile exists, is written, and is gone after.
- **With that, and nothing else:** `git status` finishes. `git commit` asks who the author is (no identity outside
  the person's profile). `node build.js` and `npm run build` fail at once: `lstat` of the drive's root is refused,
  and Node resolves its main script's real path from the root (cf. microsoft/mxc#1464). `cl` builds a file without
  `/Zi`; with `/Zi`, "Program database manager mismatch" -- the compiler's separate PDB process cannot be reached.
  `dotnet build` fails at its first run, and NuGet on a missing folder variable ("Value cannot be null.
  (Parameter 'path1')").
- **What each needed to finish:**
  - `git commit`: `HOME` (its identity given with `-c`, or a `.gitconfig` in `HOME`).
  - npm and Node: `NODE_OPTIONS=--preserve-symlinks --preserve-symlinks-main`, and `USERPROFILE`, `HOME`, `APPDATA`.
  - CMake + Ninja + `cl`: Visual Studio's `INCLUDE`, `LIB`, `LIBPATH`; the Windows SDK's `bin\<version>\x64` (`rc`,
    `mt`) as a program folder; debug information embedded (`CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded`, `/Z7`).
    A project that asks for `/Zi` does not build.
  - `dotnet build`: the profile variables, `ProgramFiles`, `ProgramFiles(x86)`, `CommonProgramFiles`, `ProgramData`,
    `ALLUSERSPROFILE`, `SystemDrive`, `DOTNET_CLI_HOME`, `NUGET_PACKAGES`; and its git query turned off
    (`-p:EnableSourceControlManagerQueries=false`), since it reads the person's `.gitconfig` through the profile
    folder, not `HOME`, and is refused. Its first run reports installing a development certificate; where, is not
    measured.
- **`run_command`'s form** -- `powershell.exe -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass
  -EncodedCommand`, a script setting UTF-8 output -- ran `git status`, `npm run build` (`npm.ps1`, which execution
  policy would refuse) and `Get-ChildItem`, exit 0. Its errors came back as CLIXML on standard error, with
  `-OutputFormat Text` too; the same script run with `-File` gives them as text, so the tool writes the script.
- **Set by variable rather than by the command:** `_CL_=/Z7`, which `cl` reads after its command line, builds a
  project asking for `/Zi` unchanged ("overriding '/Zi' with '/Z7'"); `EnableSourceControlManagerQueries=false` as a
  variable, which MSBuild reads as a property, stands for the `-p:` flag; `.NET` also needs `DOTNET_CLI_HOME`, without
  which its first run writes under the person's profile and is refused.
- **On Gemma 4 12B Q4_0 through the Mila app** (`D:\Claude\commands\drive_commands.py`): `git status`, a CMake +
  Ninja build of a project the model configured without being told of `/Z7`, the program it built, and `npm run
  build` all ran in the container.
- Not measured: `--preserve-symlinks` with a pnpm project, whose `node_modules` relies on real paths.

### 7.2 The Mac, 2026-12-02 (phase 5's first step)

MXC 1.1.0's release `libmxc_ffi.dylib` on macOS 27.2.1 (M1 Pro), through `mxc_spawn_json` with streams and `try_wait` as
the Windows container uses it, from a program outside the App Sandbox, started over SSH. `D:\Claude\mac\mxc\checks.py`,
36 checks on a fresh fixture each (`~/mila-work/mxc-checks/checks.log`); controls on the host where one was needed.

| Access | macOS |
|---|---|
| Read, write inside the read-write folder; read the read-only folder; `/etc/hosts` | accepted |
| Outside every folder; write the read-only folder; the denied folder, renamed too; a link inside leading outside, made before or during the run; a second name made during the run; write `/etc`, `/tmp` | refused |
| A file with one name inside and one outside: read by its inside name; the same with that name in `deniedPaths` | accepted; refused, replacing it by rename too |
| The home folder, `~/Documents`, `~/Library/Preferences`, `~/.ssh`, the repository; Finder's defaults | refused |
| The login keychain's entries | none listed (13 on the host); `security` exits 0 either way |
| A child reads outside; signal a host process; hand work to `launchd`; `open` an application | refused |
| Public HTTPS and this Mac's loopback, network off | refused |
| Network on (`egress.default: allow`): this Mac's loopback; the LAN router | refused; **accepted**, no address rule existing |
| Network on: `curl` to public HTTPS | **refused at the certificate check**, with `com.apple.trustd` in `extraMachLookups` too; accepted with a certificate file |

- **A run ends its leftovers only at `mxc_sandbox_wait`, `kill` or `free`.** After `try_wait` reports the exit, a detached
  process (`setsid`) still runs and holds the output streams open: a caller that joins its readers first, as
  `MxcProgramContainer.Windows` does, waits for it. With `mxc_sandbox_wait` before the readers are joined, nothing was
  written after the run ended. A run killed at 2 s ended at 2.04 s with no process left.
- **The host killed mid-run: the contained process went on**, and wrote inside its folder 4 s later. On Windows and Linux
  it ended at once (section 3).
- **Xcode's folder is Mila's to grant.** MXC grants the developer directory from `/var/db/xcode_select_link`, which this
  Mac does not have, its Xcode being the default one: `cmake` could not open `libxcrun.dylib`. With the application bundle
  `xcode-select -p` lies in (`/Applications/Xcode.app`) read-only, and `/opt/homebrew` read-only and first on `PATH`:
  `clang++`, `cmake -G Ninja`, the build, the program it built (a C++23 `std::println`) and `git init`, `add` and
  `commit` all ran, in 0.15 to 2.4 s each, the first run the longest.
- Launch and a trivial command: 41 to 44 ms. 50 runs left the same number of files open.

Not measured: the same from the packaged app, hardened and notarized, and from a project in `~/Documents`, which macOS
asks the person about; the UI, the screen and the clipboard; AppleScript; `networkProxy`; the watcher for second names.

### 7.3 The Mac's network through a loopback proxy, 2026-12-02

The same library and Mac, `egress.default: deny` and `runtimeConfig.networkProxy` naming a small proxy on 127.0.0.1
(`D:\Claude\mac\mxc\proxy_probe.py`, `cert_probe.py` to `cert_probe3.py`).

| Access | Result |
|---|---|
| `git clone` from GitHub, Homebrew's git and Apple's; `npm install` | accepted, each through the proxy |
| A direct connection past the proxy (`curl --noproxy '*'`); another loopback port | refused |
| Apple's `curl` to GitHub, npm's registry, PyPI; CMake's `file(DOWNLOAD)` from GitHub | accepted |
| Apple's `curl`, CMake and `python3`'s `urllib` to example.com | **refused at the certificate check**, its root not in `/etc/ssl/cert.pem` (123 certificates) |
| The same with the system's 151 roots in `SSL_CERT_FILE`, `CURL_CA_BUNDLE`, `GIT_SSL_CAINFO` | accepted for `curl` and CMake; `urllib` still refused |
| A site with a self-signed certificate, with those roots | refused |

MXC sets `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY`, upper and lower case, to the proxy.

### 7.4 An interactive console on Windows, 2026-12-07

For a project's program run in the container (`Apps/AssistantProjects.md` 4.6). Mila's `mxc_ffi.dll`
(v1.1.0, unrouted), Windows 11 26300, from Python's `ctypes` (`D:\Claude\console-probe`).

**What MXC offers, read from its source at v1.1.0:** `mxc_spawn_pty_json` allocates a pseudo-terminal for Seatbelt,
bubblewrap, LXC and IsolationSession, and refuses `processcontainer` ("does not yet support PTY spawning").
`mxc_spawn_extended_json` with `MXC_SPAWN_STDIO_INHERIT` serves `processcontainer`, Seatbelt and bubblewrap: when the
caller's own output is a console, the run is started with no standard handles and no `CREATE_NO_WINDOW`, and so shares
the caller's console (`base_container_runner.rs`, `spawn_base`).

**The run:** a request as `MxcProgramContainer::makeRequest` writes it (the project and a home read-write, no network,
`ui` as 4.2), from a process in a console window of its own, started with `INHERIT` from a thread on a desktop made with
`ToolDesktop`'s DACL and label, or from a thread on the person's. The program, C, prompts with no newline, reads a line
and answers; a driver attached to the console typed into it and read its screen.

| | From the person's desktop | From Mila's desktop |
|---|---|---|
| The prompt shown, typing echoed, the line read, the exit code returned | yes | yes |
| `_isatty` on input and output; `GetConsoleMode` on input | console; succeeds | console; succeeds |
| The program's desktop | `Default` | Mila's |
| A write outside the granted folders | refused | refused |
| A copy of the screen's middle (`BitBlt`) | **accepted**, 4,096 of 4,096 sampled pixels lit | refused |

So a contained program can have a console the person types into, held to its folders and kept from the screen, with
the console's window on the person's desktop and the run started from Mila's. Not measured: a program with a window of
its own, which on Mila's desktop the person would not see (7.5); the Mac (Seatbelt offers both a pseudo-terminal and
`INHERIT`); Linux, whose container is not built.

### 7.5 A program with a window of its own on Windows, 2026-12-07

The same setup as 7.4, the program a C one with a window (`window.c`), for 15 seconds: it shows its window, then tries
what a hostile one would. A driver typed six letters into a window of its own on the person's desktop, after checking
that window was in front. MXC's UI policy (`docs/backends/process-container/UIPolicy_Schema.md`) limits handles to the
job, the clipboard, injected input, desktops and system settings, and lists hooks, raw input and the foreground as
limits to come.

| | Not contained (the control) | Contained, the person's desktop | Contained, Mila's desktop, shown |
|---|---|---|---|
| Its window shown and usable | yes | yes | yes; typing reached it (raw input and polling, 5 of 5) |
| The screen read (`BitBlt` of its middle) | the person's | **the person's** | Mila's desktop only |
| Other programs' windows seen; titles read | 22; 8 | 0; 0 | 0; 0 |
| The front window's title, the driver's | read | refused | -- |
| The person's typing, through a low-level hook, raw input, `GetAsyncKeyState` | 6, 6, 6 of 6 | 0, 0, 0 | -- (the person's desktop was not shown) |
| Made itself topmost; showed a window covering the screen | yes; yes | **yes; yes** | yes; yes, over Mila's desktop only |
| Took the foreground | refused | refused or accepted, varying with timing | accepted |

"Shown" is `SwitchDesktop` to the desktop made with `ToolDesktop`'s DACL, from the process that made it and that starts
the run, and back when the run ends, a watchdog switching back regardless (both measured to work). The capture taken
there shows the program's window alone on an empty desktop.

So on the person's desktop a contained window cannot see the person's other programs or their typing, but can read the
screen and draw over everything, a fake sign-in included. On a desktop of Mila's own, shown while it runs, it reaches
nothing of the person's, and the person's other windows and the taskbar are out of sight until the switch back. Not
measured: the mouse; a window made with a toolkit (Qt, WinForms, WPF, Electron) or drawing with the GPU; more than one
monitor; Ctrl+Alt+Del or the lock screen while Mila's desktop is shown; the Mac.

### 7.6 The refusal record, Windows and the Mac, 2026-12-07

MXC's `captureDenials` in `block` mode refuses as before and writes, once the run has ended, each refused access by
the process that tried it (`docs/learning-mode.md`). A C program on Windows and a shell script on the Mac, each
contained with no network, tried to read the person's settings file, list their Documents, connect to
1.1.1.1:443 and start a child that read their profile (`D:\Claude\console-probe\source\hostile.c`,
`D:\Claude\mac\mxc\capture_probe.py`). Three runs each way.

| | Windows (processcontainer, contract `1.0.0`) | Mac (Seatbelt) |
|---|---|---|
| Accepted in the request | yes, under `processContainer` | only under contract `1.1.0-alpha`; `1.0.0` refuses the field |
| Every attempt refused | yes | yes |
| Named in the record | `.gitconfig` read, `Documents\` read, `tcp://1.1.1.1:443`, the child's read of the profile folder | `.zshrc` read, `Documents` read, `network-outbound:remote:*:443` |
| Also recorded, on every run | writes to system DLLs as they load, `Handles` (ui), `HKCU\...\Console` (cmd), each folder above the start folder (cmd walking its path) | `mach-lookup` of system services, a shared-memory read, `system-info` |
| Wall time, without / with | 0.35-0.41 s / 1.38-1.72 s | 0.05-0.06 s / 0.41-0.43 s |

So the record costs about 1 to 1.3 s a run on Windows and 0.36 s on the Mac (*arithmetic* on three runs each), arrives
only after the run ends, and needs the noise every program makes set apart from the signal. It adds no telemetry:
the `1.0.0` contract suppresses `MXC.VerboseDenials`, Mila's Windows build is unrouted (`ContainedPrograms.md` 4.10),
and Seatbelt runs never emit (`docs/development/architecture/telemetry.md`). A read the record does not name was
checked once: a child shell's read of `~/.ssh/known_hosts` "succeeding" was `wc` counting 0 bytes of a file that does
not exist (`ssh_read_probe.py`).

### 7.7 An interactive terminal on the Mac, 2026-12-07

`mxc_spawn_pty_json` under Seatbelt, contract `1.0.0`, a script that tests its input, prompts with no newline and
reads a line, driven through the pseudo-terminal's two streams (`D:\Claude\mac\mxc\pty_probe.py`): input is a
terminal, the prompt arrives, "Todd" typed is echoed and read, and a read outside the granted folders is refused.
Seatbelt also takes `MXC_SPAWN_STDIO_INHERIT`, as Windows does (7.4); measured on the Mac in 7.8.

**Again on v1.2.0, Windows, 2026-12-07,** after the move (`ContainedPrograms.md` 4.10), Mila's unrouted build under
contract `1.1.0-alpha`: the record (0.43 s without, 1.71 s with, every attempt refused and named) and the console
on Mila's desktop (typed input read, the screen copy refused) as in 7.4 and 7.6. The Mac on v1.2.0, the same day:
its tree synced, built (2 min 44 s), 40 of 40 container tests and 172 of 173 session tests passed (one skipped), the
library beside the host the one in `Lib/Deps`; the probes of 7.6 and 7.7 not rerun there. Not measured either: a
program with a window under Seatbelt, which needs `guiAccess` and what that opens.

### 7.8 A terminal shared with `INHERIT` on the Mac, 2026-12-09

For R1 on the Mac (`Apps/AssistantProjects.md` 4.6.1). Mila's `libmxc_ffi.dylib` v1.2.0, contract `1.1.0-alpha`,
macOS 27.2 on the M1 Pro, from Python's `ctypes` in a pseudo-terminal of the measurement's own, as Terminal gives one
(`D:\Claude\mac\r1`: `probe.c`, `inherit_probe.py`, `pty_drive.py`, `tmp_probe.py`). The request is shaped as
`MxcProgramContainer`'s for a command (`ui` disabled, the clipboard none, no network); the starter handles SIGINT,
as the host does. The program, C, reports what it reaches, prompts with no newline and reads a
line; the driver typed a name, or Ctrl+C.

| | Not contained (the control) | Contained, `mxc_spawn_extended_json` with `INHERIT` |
|---|---|---|
| Input and output a terminal; the program in its foreground process group | yes; yes | yes; yes |
| The prompt shown, the typed line read | yes | yes |
| Ctrl+C | reaches the program; the starter goes on | the same |
| A file outside the granted folders | read | refused |
| The window server: its list of windows; the main display's width | 48 windows; 1,512 | none (the call fails); 0 |
| The clipboard, opened and its items counted (never read) | opened | refused (`PasteboardCreate` -4960) |
| A new file, an append and a read in the person's temporary folder (`DARWIN_USER_TEMP_DIR`) | -- | each refused |

So on the Mac a contained program can share a terminal the person types into and keep nothing else of theirs: unlike
Windows (7.4), the screen needs no desktop of Mila's, since the window server is closed to the run, and the person's
temporary folder is closed too, so a run's request can wait there for its host. Not measured: the same in a Terminal
window a person types into (the host's run there was checked to start, write in its project and clean up, not typed
into); whether macOS asks the person if Terminal may reach a project in Documents.

### 7.9 A program with a window beside Mila, Windows: automated part passing, hand measurements not made yet

For R2 beside Mila (`Apps/AssistantWindowPrograms.md`), built at `0.21.0-dev+201`. Each row is run on DEV-BUILDER and
its answer written here before R2 is called built. The automated part is `ToolGrant.Programs.cpp`'s window tests with
`MILA_MXC_LIBRARY` naming a copy of MXC's library with `mila-program-host.exe` beside it, the calculator in
`Lib/Tests/Agents/Programs/Calculator`; all three passed on 2026-12-19.

Measured that day by those tests: a window program's temporary folder is not the scratch home Mila gives it but the
run's own AppContainer profile under the person's local application data, as for a command (7.1), and the whole
profile is gone once the run ends. So what it writes there does not outlive the run either.

| What | How | Expected | Seen |
|---|---|---|---|
| The calculator built in the container | `run_command` with CMake, Ninja and `cl`, as 7.1 | builds | 2026-12-19, Todd's run (`Win32 Calculator`, Gemma 4 26B-A4B): built once `WIN32` was on its target |
| The calculator run beside Mila from a chat | `run_program`, the card read and answered | opens beside Mila, outlined; how it ended told once it closes | 2026-12-19, Todd's run, at `+201` with the call that waited: opened beside Mila, outlined; exit code 0 told on closing. **Its window could not be dragged by its title bar**: cause not found; neither the container's UI limits nor the outline (7.10). Not yet run with the call that returns as it opens |
| The same from *Programs* | the sheet read by Todd, *Run beside Mila* | the sheet's words as written; the run as above | -- |
| *End* on the row and on the call's line | each once | the program ends; the border gone; Mila shown to capture again | -- |
| Mila closed, and Mila killed, while it runs | close the window; end `mila-session` in Task Manager | the host ends the run within a second | -- |
| Topmost | a program that sets `HWND_TOPMOST` every 100 ms | cleared each time; never stays over Mila | -- |
| The border | the window moved, resized, minimised, maximised, on the second monitor | follows; never takes a click; gone when it closes | -- |
| Mila hidden from the program's screen read | `BitBlt` of the screen, as 7.5 | Mila's window black or blank; others seen | -- |
| Mila in the person's own screenshot meanwhile | Win+Shift+S | blank while it runs, shown after | -- |
| The shell | `ShellExecute` of a web address and of `notepad.exe` | refused | -- |
| Toolkits | WinForms, WPF, Qt and Electron windows | shown and usable, or the failure written here | -- |
| The GPU | a Direct3D 11 window drawing a triangle | drawn | -- |
| The mouse | clicks, the wheel, a drag inside its window | reach it | -- |
| Drag and drop | a file dragged from Explorer onto it | refused | -- |
| UI Automation | the program reads another window's tree | refused | -- |
| Ctrl+Alt+Del and the lock screen while it runs | each once | the person's desktop back as it was | -- |
| The foreground | the program calls `SetForegroundWindow` every second | the count in the result matches what was seen | -- |
| The project and the scratch folder | the program writes in each | the project refused; the scratch accepted, then gone | -- |

### 7.10 MXC v1.3.0 on Windows: the folders above a grant, Tcl, and a window's drag, 2026-12-19

After the move to v1.3.0 (`ContainedPrograms.md` 4.10). Mila's unrouted build of v1.3.0, and of v1.2.0 for comparison,
contract `1.1.0-alpha`, the request shaped as `MxcProgramContainer`'s for a program (the project and the run's home
read-write, Python 3.13's folder read-only as a program folder, no network), from Python's `ctypes` on DEV-BUILDER,
Windows 11 build 26300 (`D:\Claude\mxc-130-probe`: `ancestors.c`, `run.py`, `drag.py`). The runs were started from a
process inside the Claude desktop app's package, which redirects `AppData\Local` to that package's own `LocalCache`;
the two folders a program could not open for their attributes, `AppData` and `AppData\Local`, are that redirect's, and
Mila Assistant has no such redirect.

**The folders above a grant**, the same on v1.2.0 and v1.3.0. A probe reads each folder from Tcl's library up to the
drive root, and from the project up to its drive's root, writing counts and never names.

| | Mila's request | `enumeratePaths` naming each folder above Python's and the project's, roots left out | `enumeratePaths` naming `C:\` alone |
|---|---|---|---|
| Each folder's attributes (`GetFileAttributesW`) | read | read | read |
| Each folder listed (`FindFirstFileW`) | refused, every one | listed, except the two drive roots | listed, and every folder below `C:\` |
| A file's contents outside the grants (`.gitconfig`) | refused | -- | refused |
| The names in `Documents`, `.ssh`, `AppData\Roaming` | refused | -- | listed: 37, 2 and 36 names |

So `enumeratePaths` is inherited: a folder named lets the run list every folder beneath it, while contents stay
closed. MXC's documentation (`docs/schema.md` at v1.3.0) says neither that it is inherited nor which rights it gives.

**A tkinter window** (Python 3.13's `pythonw.exe`, Tcl and Tk 8.6, a window shown for half a second):

| Request | Result |
|---|---|
| Mila's request | "Can't find a usable init.tcl", on v1.2.0 and v1.3.0 |
| With `enumeratePaths` naming each folder above Python's and the project's, roots left out | the same |
| With `enumeratePaths` naming those and both roots; Python's and `C:\` alone; `C:\` alone (twice) | shown and closed |
| With `enumeratePaths` naming `D:\` alone, the project's drive (twice) | "Can't find a usable init.tcl" |
| Mila's request, `TCL_LIBRARY` set to the library's `\\?\` path | shown, with a ttk entry and button, and closed |
| Mila's request, `TCL_LIBRARY` set to the same path with forward slashes | "Can't find a usable init.tcl" |

The refusal record (7.6) shows why: Tcl lists every folder from the drive root down to its library (`C:\`,
`C:\Users\`, `C:\Users\ToddT\` and on), and given a plain path it takes a refused listing for the file not being
there. Given the `\\?\` form it makes the same listings, is refused the same way, and goes on. So a Python window
program needs either the whole drive's names (`enumeratePaths` on the root, being inherited) or `TCL_LIBRARY` in that
form, which needs nothing more than Mila's request already gives. The Mac and Linux are not measured.

**A window's drag**, the test calculator (`Lib/Tests/Agents/Programs/Calculator`), a driver outside the container
dragging its title bar 200 px to the right with `SendInput` (after checking the point was on that window) and then
pressing Alt+Space:

| | Not contained | MXC, `processContainer.ui.isolation` left out (`container`) | `handles` | `atoms` | `desktop` | `mila-program-host --beside`, outlined (twice) |
|---|---|---|---|---|---|---|
| Moved by | 201 px | 201 px | 201 px | 201 px | 201 px | 200 px, 200 px |
| Its system menu after Alt+Space | shown | shown | shown | shown | shown | shown |

So neither MXC's UI isolation nor the host's outline holds a window still. The calculator that would not move in 7.9
(`main.cpp` written by Gemma 4 26B-A4B in Todd's run) is a plain Win32 window with no resizable frame, so Win+Left has
nothing to snap; nothing in it stops a drag either. Not reproduced, and not measured: a drag through Mila Assistant
itself, with its window kept from capture meanwhile; a display scaled above 100 %.

## 8. Others using MXC

Read 2026-10-27, from each project's source:

- **Codex** (`openai/codex`, `codex-rs/mxc-sandbox/src/policy.rs`) sets the UI on at isolation `desktop`, "PowerShell
  needs Win32k and desktop handles during DLL startup"; its README names clipboard, input injection and system
  control as restricted, and not the screen. It lists hard links among the cases its smoke suite must cover.
- **NVIDIA OpenShell** (`crates/openshell-driver-mxc/src/policy_map/map.rs`) sets the UI disabled.
- MXC's issues hold none on reading the screen or on files with more than one name (searched 2026-10-27). Both are
  for Microsoft's security response centre, which `SECURITY.md` names in place of public issues (`Untriaged.md`).
