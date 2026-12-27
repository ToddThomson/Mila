# Mila Assistant Projects: a Root Folder, History, the Project Explorer and a Timeline of Chats

**Status:** design, round 2 (2026-11-29); built: the commands' home out of the root (3.6), phase 1's root but a
folder outside it, and phases 3 and 4 but what they take from history (12). The direction was set after walk 12 of the HelloWorld test,
with section 1.1's six points. **It is in v0.21.0**, of which history and the project's folder view with dock sites
are required. A chat's lifetime, what it leaves and the project's timeline of chats (sections 7 and 8) start from the
recommendations there, to be walked through as built and iterated. Building starts 2026-11-29. Section 11 lists what
is still open.

**Round 2 (2026-11-29).** Question B is decided as recommended, and history's shape is set: git underneath, kept in
the root's own `.mila` folder rather than Mila's store, with the project's own git used independently of it. A
test of each platform's sandbox (3.6) showed `.mila` must be closed to commands whole, so commands' home moved out of
it, into Mila's store (`../../Agents/ContainedPrograms.md` 4.7). Sections 1.1, 2.2,
3.5, 3.6, 9, 10 and 11 carry it.

This replaces how `AssistantInterface.md` holds a project's folders (its 4.1 *Files* group, 4.5 *Folders*, 5.5's
project folder, 8's `folders`, and 11's carried answer 2, *none or several*). The rest of that document stands, and
where the two disagree on a project's folder, its history or the window's sites, this one decides.

---

## 1. The idea

A project has a root folder and is driven by its files, a contained folder hierarchy with history built in on git. The
Project Explorer is a view docked at the window's left or right. The person and Mila work on the structure together.

- **A project is its root folder.** It has exactly one root, and everything its work makes lives under it as files,
  in folders the person and Mila arrange. Its chats, history and notes are Mila's records *about* that folder.
- **History is built in.** Every change in the root is recorded and can be restored, whoever made it, so a step Mila
  took is undone by the person in one action, and an undo is itself undone the same way.
- **The Project Explorer shows the root**: the whole tree, not only what Mila wrote, in a view the person docks at
  the window's left or right.
- **The structure is worked on together.** Mila proposes how the files are arranged, the person changes it in the
  explorer or in words, and the history makes trying a structure safe.

**Why it is right for the vision.** `../../Direction/MilaVision.md` section 6: "Originals stay where they are.
Everything Mila derives points back to its source and can be deleted and rebuilt." The root is the person's, holding
originals; chats, history and understanding are Mila's derivations, kept in Mila's store and pointing at the root.
History turns the safety of a change from a question asked before it into a restore available after it, which is
what lets the project's own writes run unasked (`AssistantInterface.md` 5.6, rule 1's exception, walk 12).

### 1.1 Settled (2026-11-28)

1. *No longer holds (2026-12-06); replaced by section 10's layout, where a
   project's sessions live in its own folder and the workspace's chats in the workspace's (corrected 2026-12-09:
   beside `.mila`, not in it). Its reason, cloud sync
   carrying conversations, is answered by sealing them (`AssistantStoreProtection.md`).* As it read:
   **Chats stay in Mila's store, not in the root.** A root under OneDrive, iCloud Drive or another sync client would
   otherwise carry the person's conversations to a cloud. *Revised 2026-11-29:* the project's history is kept in the
   root's `.mila` folder (3.5), since it holds the root's own files and so travels, is backed up and is deleted with
   them; what a version records of a chat is its ids alone, so no conversation reaches the root.
2. **The history is Mila's own, never the person's git.** A root that has a `.git` keeps it untouched: history neither
   records nor restores anything under `.git`, and Mila's file tools write nothing there. The person's repository is
   theirs to use, through commands, asked as commands are, and independent of Mila's (3.5). In the window the words
   are *History*, *Version* and *Restore*; *git*, *commit* and *revert* never appear unless the person's own repository
   is the subject.
3. **History is git underneath**: git's own format, through libgit2 linked into the session (3.5).
4. **The explorer's tree costs what it looks like it costs**: ignore rules, folders read when opened, and watching the
   disk while shown, by each platform's own mechanism from the start (section 4.4).
5. **Two fixed dock sites**, left and right, and a view moves between them. No general docking framework (section 5).
6. **One root, and a file outside it is read or copied in, never held as a second folder** (section 2.3), so the rule
   cannot grow back into a list of folders.

## 2. The root

### 2.1 One per project, chosen when it is made

A project is made with its root, **proposed, not asked** (2026-11-29; the
picker of round 1 would have stopped Mila's reply on a second question after the person had said yes):

- **`make_project`** (`AssistantInterface.md` 5.4) takes the folder its chat works in, at the access the chat holds
  it; a chat with none gets a new folder named for the project in the person's default place (question B), made at
  once, `<name> 2` and on when one is there, its name kept to what every platform's file system takes. Mila's result
  names the folder, and the chat's card shows it.
- **The sheet's *Create*** shows where the folder will be, with *Choose…* for any other, an existing one included.
- **While the root is the folder Mila made and nothing is in it,** *Change folder…* on the overview's card and the
  project's page picks another, and the empty one is removed; *Undo* removes it too. A folder with files in it, and a
  folder the person gave, is never removed.
- **A chat moved into a project** holds its root at once: every project has one.

`project.json` holds `root` (`path`, `access`, and `made` while it is the folder Mila made) in place of `folders`.
**Access starts at *Read and change***, as walk 11 decided for a project's own folder; the person narrows it to *Read*
on the project's page, which stops every write and command there, and history then records only the person's changes.
A project's events never record the root's path, since the folder is named for the project and a deleted project's
name is forgotten.

**Every chat in the project holds the root from its start**, which replaces `AssistantInterface.md` 5.5's *standing
grant* of a folder among several. ~~`request_folder` in a project's chat is answered with the root, unasked.~~
*Revised 2026-11-29* (walk 17): **a chat that holds a folder is not offered `request_folder`**, so a project's
chat never is. Offered it, the 26B planned `make_project` and `request_folder` in one round, before `make_project`'s
result named the folder, then noticed it already had one. The prompt says `request_folder` is for files the person
already has, that new lasting work gets its folder from its project, and never to ask for a folder for a project, not
even in the reply that makes it. A folder the person already has for new work is given with *Change folder...* or the
sheet's *Choose...*, never as a path in the model's arguments, so the model never names a folder it is granted.

**A project is named for the thing being made or done** (walk 17, 2026-11-29: asked for "a simple Hello World
software project using C++ 23 modules", the 26B named it *C++ 23 Modules*, where *Hello World* was the thing made):
two to four words in the person's own words, never the language, tools or method it is made with. The name matters
twice, since the folder is named for it. Renaming a project does not rename its folder: whether it should is open.

### 2.2 What leaves with the root

- **Renaming or moving the root on disk:** the project says *Its folder was moved or renamed* and offers the picker
  to find it again; nothing is guessed. On macOS a security-scoped bookmark finds a moved folder, and is kept for that
  reason as well as for the sandbox (section 9).
  The history is in the root (3.5), so a moved root found again has its history with it.
- **Deleting a project:** as today, asked, the root and its files untouched. Its history goes with it, and the
  question says so: *Its folder and files are not touched. Its history is deleted.*
- **Changing the root:** only the empty folder Mila made (2.1). A project that should live elsewhere is moved on disk
  and found again.

### 2.3 A file outside the root

A chat in a project may still be given a folder outside the root by `request_folder`, **for reading only**, for the
rest of that chat, and the folder is never added to the project. *Not built:* until it is, a chat holds one folder
and a project's chat is not offered `request_folder` (2.1, revised 2026-11-29); building this offers it again there,
described as a folder outside the project, for reading. To use such a file in the project, Mila proposes
copying it in, and the copy is a change in the root like any other, recorded in history. Nothing is linked: a
project's files are the root's.

A chat in no project is unchanged: no folder until it asks, a folder starting read-only (`AssistantInterface.md` 5.5).
Moving a chat that holds a folder into a project with a root drops that folder to read-only for the chat, the
root becoming its read-and-change folder. Today a chat holds one folder (`AssistantInterface.md` 5.5, phase 3), so
whether the grant takes the root and a read-only folder together is checked in `Mila::Agents` first, and is a
library change to propose if it does not.

### 2.4 Projects stored before

No released Mila wrote a project (projects arrive in 0.21.0), so nothing published is converted. A development
store's project takes its first folder as its root, keeping its access, and any further folders are dropped from the
project, each chat that held one keeping it read-only. A project with no folder asks for its root when next opened.

## 3. History

### 3.1 What is recorded

A **version** is the state of the root's files at one moment, after one change. A version is recorded:

- **after each change Mila makes:** each `write_file` and `edit_file`, each structure change of section 6, each
  restore, and each command, once it has finished, when it changed any file;
- **before each change Mila makes, when the person has changed files since the last version**, as a version by
  *You*, not only before a turn's first, since they may edit while Mila works; so restoring a version before one of Mila's changes never discards the person's own work silently: the
  person's version is in the history, restorable in turn;
- **when the person changes files in the explorer** (section 4.3).

Each version records: `id`, `parent`, `time`, `by` (`mila` or `person`), and for Mila's the chat, the call, the model
and the plan step then in progress, as a stored call keeps today (`AssistantInterface.md` 8); then the files it
added, changed and removed, each with its SHA-256 and size. The history is a line, one version after another. It
has no branches. The step is kept as its number: its text is the conversation's, and the history holds none of that.

**Round one change** (`Assistant.ChangeRecorder`): the person's changes are recorded, the tool runs, and what it changed is
recorded, also when it failed, since a failed command may have changed files. What the person changes while a command runs is
recorded with the command's, as the files do not say who wrote them. A stop while the person's changes are being recorded
makes no version and no change, and the next record goes on from the files already kept.

**A version that cannot be saved does not hold the work up.** The change is made and the person is told once that it cannot
be undone, and why. So it is when a version's new files would take more than half of the drive's free space.

**What Mila made is read from the history once it exists** (decided 2026-11-28): a version by
Mila names its chat and call, so a chat's files are the versions it made, and the Made drawer's *every write* is that
file's versions. Until then, and for a chat in no project, which has no root and so no history, it stays read from the
stored calls (`AssistantInterface.md`, phase 8's decisions).

**What is not recorded:** anything the ignore rules leave out (section 4.2), `.git` and `.mila/History` always, and files over a size
limit (question C). A file over the limit, or one another program holds open, is named with the reason and the version keeps it as
it was last recorded. A file once recorded stays recorded when an ignore rule later names it, as git does.

### 3.2 How a change is found

By the method the Made drawer already uses (`AssistantInterface.md`, phase 8's decisions): each file's size and
modified time against the last version, hashed only when either differs. A tool's own write knows its file. A command
cannot say what it touched, so the root is compared after it ends; a command is bounded to the root by its container
(`../../Agents/ContainedPrograms.md`), so nothing outside needs comparing.

**The cost of a comparison** grows with the files the ignore rules keep, and is measured on a real tree before the
moments above are fixed: a fresh C++ project, a build tree beside its sources, and a few thousand documents.

### 3.3 Restore

- **A version, whole:** the root's recorded files return to that version, and the restore is a new version on top,
  so nothing in the history is lost and the restore itself is undone the same way.
- **One file, to how a version left it:** from its row in the history, from the explorer and from the Made drawer's
  list of writes, each of which already names a version.
- **Never across a change the person has not seen:** a restore names every file it changes in its confirmation when
  the person starts it, and Mila says them in its reply when it restores.

Restoring overwrites files in the root, so it is offered only where the root is *Read and change*.

**A restore never overwrites or removes what the history holds no copy of.** What is there is recorded first; a file that could not
be, or an ignored one standing where a file is to go back, is left as it is and named. Nor is a file removed that the restored version's own ignore
rules left out, since that version cannot say it was not there. A restore writes through the project's
grant and never through a link that leads out of the root, and is run only when no command is running in the project.

### 3.4 Undo in words

The person says *undo that*, *put the old main.cpp back* or *go back to before the restructure*, and Mila reads the
history and restores. Two tools, in the app:

| Tool | Does | In a chat not exposed | In an exposed chat |
|---|---|---|---|
| `read_history` | The latest versions, or a file's, each with who, when, which chat and what changed | Runs | Runs |
| `restore_version` | Restores a version whole, or the paths named, and says what changed | Runs, and is said | Runs, each restore on record |

`restore_version` runs unasked for the reason rule 1's exception does: it changes files only in the root at *Read and
change*, and every restore is restorable. Both are measured on Gemma 4 12B Q4_0 before they are offered by default,
as every app tool has been.

### 3.5 How history is stored: git underneath, in the root's `.mila`

**Decided 2026-11-29.** History is a git repository whose git directory is the root's `.mila/History` and
whose work tree is the root. A version is a commit on one line, and what it records of Mila's -- the chat, the call,
the model, the plan step -- is in the commit's trailers as ids alone, their meaning kept in Mila's store, so nothing of
a conversation reaches a synced root.

**Why git** (an earlier proposal, Mila's own store of files by SHA-256, withdrawn): git's index already finds a change
by size and modified time and hashes only what differs (3.2); it reads the root's `.gitignore` files as git reads
them (4.2); it compresses and deltas small edits; its reference updates are crash-safe; and a person who wants the
history as a repository already has one.

**Which git: libgit2, linked into the session** (decided 2026-12-26, after the trial below). The person's own git cannot be
used: most people have none, and macOS's `/usr/bin/git` offers to install Xcode's tools. Shipping a git beside the session
means a process for each change and a helper to sign. libgit2 is GPLv2 with an exception: its authors "give you unlimited
permission to link the compiled version of this library into combinations with other programs, and to distribute those
combinations without any restriction" (its `COPYING`); a change to libgit2 itself would have to be published.
It holds LibXDiff, under the LGPL, which its `COPYING` does not say: the session's source is open, so it can be built again
with a changed one, and a notice of its use is carried beside the licence (`Apps/Assistant/Session/Notices/xdiff.txt`). The Mac App
Store's terms no longer bear on it, since the Mac's channel is the signed download (`MilaAssistant.md` 9, item 4).

**The trial** (2026-12-26, libgit2 1.9.8, a program outside the repository; Windows on NTFS and Linux in WSL on ext4, the Mac not
tried). It adds about 1.9 MB.

| | Windows, 2,021 files of source, 53 MB | Linux, 3,000 files that do not compress, 150 MB |
|---|---|---|
| The first version | 1.7 s | 5.1 s |
| Looking for changes, none there | 56 ms | 280 ms |
| One file changed, recorded | 60 ms | 281 ms |
| The history on disk, after 100 more edits of one file | 18 MB | 155 MB |

As built, each write is also flushed to the disk before the next depends on it, so a power cut leaves the versions before it
readable: on Windows the first version then takes 2.5 s and a change 63 ms.

What it settles for the design:

- **Mila finds the changes itself, and libgit2 stores them.** libgit2's own "add everything" is faster (21 ms and 5 ms), but refuses
  the whole version when the folder holds a repository with no commits. Mila's walk uses the explorer's ignore
  rules, so the tree and the history leave out the same files, compares size and time with the index, and stores each changed
  file by its bytes. A file changed in the last two seconds is read again at the next version, since a second edit may not
  move its time.
- **So a repository nested in the folder is recorded as its files,** never its `.git`, in place of the pointer git would keep.
- **A file another program holds open is left out of that version and named,** and the rest is recorded.
- **The repository is bare, and libgit2 is never given the person's folder.** Made with a work tree, libgit2 writes a `.git` file into
  the person's folder, or refuses where there is a `.git` already.
- **No rule of the person's changes a byte,** since Mila stores and writes the bytes itself: CRLF under an `eol=lf` rule, mixed endings and a file given to LFS all came back whole.
- **A restore records first, then writes only what differs** between the two versions, each file under another name and moved into
  place in the trial, and in the app written through the grant, as Mila's own file tools write. Nothing history never recorded is touched, and a file that cannot be replaced is named.
- **Came back on both systems:** names in other scripts, paths over 260 characters, binary files; on Linux the executable bit and
  symbolic links.
- **Does not come back:** ignored files, as decided, and **empty folders**, which git does not store.
- **A lock left by a crash stops the next version,** so Mila clears one older than a minute.

**The project's own git, used independently**:

- Mila's git directory is never named `.git`, has its own index, and never touches the person's; `.mila/.gitignore`
  keeps `.mila` out of the person's repository.
- History reads none of the person's git configuration, global or system, and runs no hooks: a `commit.gpgsign` or a
  hooks path set there would otherwise reach every version. Line endings, long paths and file modes are fixed by
  Mila's own configuration. `GIT_DIR` and `GIT_WORK_TREE` are never set where commands run.
- The person's `.gitignore` decides what history records, so build output is not recorded, nor a `.env` they keep out
  of their repository.
- A branch switch, pull or rebase changes files like any other change, and is recorded as a version, the person's or
  Mila's as whoever ran it. Restoring a version across a branch switch leaves files the person's git shows as
  modified; when the root holds a repository, the restore's confirmation says so.
- A repository nested inside the root, a cloned dependency say, is recorded as its files, without its `.git`.
- A crash during a version leaves git's `index.lock`; the next version clears a stale one safely.

### 3.6 Commands cannot reach `.mila`

History must survive what it undoes. A command runs in its container with the root to read and change, so a
`git clean -fdx` or `rm -rf` there would take a history in `.mila` with it. **So `.mila` is denied to every command,
whole**, and Mila's own file tools refuse it and leave it out of lists and searches. The commands' home, settings and script, which were in
`.mila`, moved to Mila's store first (`../../Agents/ContainedPrograms.md` 4.7, built at `0.21.0-dev+171`); the deny itself is
built with phase 2. The project's `Sessions`, beside `.mila`, is held to read rather than denied (10.1): the model may
read a session, and only Mila writes one.

**Whole, because the Mac needs it** (measured 2026-11-29 with each sandbox given the rules MXC 1.1.0's documentation
says its backend writes, not yet through Mila's own container, which macOS and Linux do not have yet):

| Platform | Denying `.mila/History` alone | Denying `.mila` |
|---|---|---|
| Linux, bubblewrap | Holds: the mask is a mount, so it is busy to remove or rename, and renaming `.mila` carries it along | Holds |
| macOS, Seatbelt | **Fails**: rules match paths, so `mv .mila .moved` is allowed and `.moved/History` is then read and deleted | Holds: a denied folder directly in the root cannot be renamed, and the root's own parent is not writable |
| Windows, MXC process container | **Fails** (2026-12-26): `.mila` renamed, the history is read through its new name | Holds |

**Windows, measured 2026-12-26** with MXC 1.3.0 given the request `Agents.MxcProgramContainer` builds, and the same attempts with
nothing denied to show that they work. With `.mila` denied, a command could not read it, list it, add to it, change it, delete
it, rename it or its `History`, reach it by its long form, or take its permissions back, and the history was whole afterwards.
A hard link and a junction to it were refused with nothing denied too. *Not tried:* its 8.3 short name, which the drive
tested does not make and a system drive often does. The library has the setting (`GrantFolder::off_limits`,
`../../Agents/ContainedPrograms.md` 4.6.1), and these attempts are its tests on Windows and macOS, the short name where the drive makes
one.

**In Mila Assistant** (`Assistant.MilaFolder`): `.mila` is made before the first command that may write the root, since a folder
made later is not denied to one already running, and a command could make it itself. A chat's commands, the programs the
person runs and the git status all name it. Where it cannot be kept from commands, being a file or a link, none runs there and the person is
told once. A folder Mila made is still removed when nothing was put in it, its unused `.mila` with it.

### 3.7 In the window

- **The project's page** gains *History* in place of today's event list of that name: each version newest first, who
  (*Mila* or *You*), when, the chat it came from (opening it), the files it changed, and *Restore*. A version opens to
  its files, each with *Restore this file* and, for text, what changed. The page's event list moves under *Activity*,
  where it already is for the workspace.
- **The explorer** shows a file's history from its menu.
- **The Made drawer's writes** each gain *Restore this version*.
- **The transcript** keeps showing each call as today; a restore's line names its version.

### 3.8 History beside the person's git

**Decided 2026-12-26: a project with a git repository of the person's has Mila's history as well.** Git holds what the person
chose to commit; history holds every change between, uncommitted work included, which git cannot give back. The two are never
mixed in the window: Mila's appears only as *History*, *Version* and *Restore*. The cost is some disk space and two records of the
same files. The rest of this section is what led there. Still open: the person's commits as landmarks in *History*.

Commands stay asked until history exists (phase 2), and the explorer's git status (4.1) does not wait for it.

In a software project the person's repository and Mila's history record the same files. What was weighed:

- **The cost of both:** two histories of one tree and two ideas for the person; the disk they take (text compresses
  and deltas well, not measured); a branch switch or pull recorded as one large version; a restore leaving files the
  person's git shows as modified, which its confirmation says (3.5).
- **Why both, each with its own job:** git is what the person chose to keep, with their messages, branches and
  remote; history is every change between, the person's uncommitted work included, which git cannot give back. History
  also undoes damage to the work tree from git itself -- a `git reset --hard` or `git checkout .` that drops
  uncommitted work changes files, so it is a version, restorable. And *undo that* works the same in every project.
- **How they would sit together:** separate words (*History*, *Version*, *Restore* for Mila's; *commit*, *branch*,
  *push* only for the person's); the tree shows git's status and never history's (4.1); and perhaps the person's
  commits as landmarks in *History* ("this version is where you committed 'Add parser'"), read from their log in the
  container, the one link between the two, and itself in question.
- **Mila commits only when asked**, or when the project's instructions say so, never after each step, so the person's
  log stays theirs. What Mila does today has not been checked: it commits through commands when the model chooses.
- **Not chosen, each for a reason:** history turned off where the person has git (uncommitted work and a bad reset
  would have no undo); Mila's versions kept in the person's `.git` under a ref of Mila's own, sharing its objects
  (breaks rule 2, shows Mila's versions in the person's tools, and a mirror push carries them off).

## 4. The Project Explorer

### 4.1 What it shows

The root's tree: folders first, then files, each by name with an icon by kind, folders opened by their arrows.

- **Which tree:** the project of the place shown, a project's page or a chat in it. ~~In a chat in no project that
  holds a folder, that folder, marked *Read* or *Read and change*. Elsewhere it says *Open a project to see its files*.~~
  *Revised 2026-11-29* (walk 17): **outside a project the explorer is not shown and takes no room**, a chat's own folder included; a site it
  empties takes none either, and it returns where the person put it when a project is shown. Its key does nothing
  there.
- **Marks:** a file open in the drawer is marked as the open chat is in the sidebar. **A file's change status is the
  person's own git's, not Mila's history, and only where the root is their repository**: in the status column, *modified* and *new* against the repository's last commit, read without
  writing anything of theirs; ignored files stay dimmed. A root with no repository of the person's shows no change
  marks. Mila's history marks nothing in the tree: it records a version after each of Mila's changes, so it would
  mark only what the person changed since, which they act on nowhere; it is reached from *History* and a file's
  properties. **The person's own git reads it**, the Git that made their repository and that commands already reach on
  each platform (`Assistant.ProgramSetup`), so it needs no library of Mila's and does not wait for history's (3.5).
  It runs **contained, as a command does** (`git status --porcelain=v2 -z`, no network, the root read-only): git
  status runs the program the repository's own `core.fsmonitor` names (git-config's documentation: "most Git
  commands" run it, `git status` among them), and a contained command can write that configuration, so run as the
  person it would let a command leave its container.
  *Proposed 2026-12-08, to need no dependency; built the same day
  (`Assistant.GitStatus`) and seen on Windows; built and run on the Mac 2026-12-09, through the built `mila-session`
  and the Mac's container with the person's own `/usr/bin/git`, a changed file and a new one marked, an unchanged
  file and an ignored folder not.* The run is a command's: the root to read only whatever the project
  holds, the program folders, a home in Mila's programs folder and no network, through the container `ProgramRunner`
  uses (`Assistant.ProgramRunSetup`). Its command line is `git --no-optional-locks -c core.fsmonitor=false -c
  safe.directory=<root> status --porcelain=v2 -z --untracked-files=all`: no optional locks, so the index is never
  written back; the monitor off as well as contained; and the root named safe, since the container's user need not own
  the folder (git-config's documentation: `safe.directory` is honoured on the command line, a protected scope). The
  marks are Visual Studio's, which the person reads in its Solution Explorer every day: a red tick for *changed* and a green plus for *new*, each saying which on hover. They are
  the one place the window's two colours are left (`AssistantInterface.md` 4.7), since their colour is their meaning.
  Visual Studio's blue lock for a file unchanged is not drawn; whether it should be is open. A rename's new
  name and a file added to the index are *new*; a merge conflict is *changed*; a deleted file has no row to mark; a
  folder is unmarked but a submodule's, which git reports as the folder. The page asks at the moments it asks for the
  programs -- the root shown, its tree changed, a reply ended -- and the session reads on a thread of its own, a
  project asked again while it waits being read once. A root whose status cannot be read shows no marks and says
  nothing; the tree is right without them. **Linux has no marks yet:** it has no container until
  `../../Agents/ContainedPrograms.md` phase 4, and the status is never read uncontained, so this part of the feature waits on that
  phase there. ~~A file
  changed since the latest version is marked *changed*.~~ ~~A file Mila wrote carries Mila's mark.~~ *Removed
  2026-12-08* as detail nobody needs; what Mila wrote is in its session.
- **Its head:** the root's name, a menu (*Show ignored files*, *Open in Explorer* / *Finder* / *Files*, *History*),
  and the view's own *Move to the right* or *Move to the left* and fold (section 5).

*Revised and built 2026-11-29* (walk 17: the explorer listed the files but not the root; it is a folder view of the
project's files and its chats, with a history status for every file, on the left). The head names the project. **The tree's first row is
the project's folder**, by its own name, its path on hover, open by default, with its files beneath; it has the folder
menu but *Rename*, since renaming it would take it from the project (2.2). **After it, *Chats*,** the project's chats
newest first with their count, each opening as its row in the sidebar does, marked while it is the chat open; the
person folds the group as they fold a folder. Chats are Mila's records, not files in the root, so they are a group of
their own beside the folder, never inside it. **A row's status is at its left**, in a column before its icon, for
the person's git status, *modified* and *new* (revised 2026-12-08: not Mila's history's). Enter or Space opens a row, as a click does.
Other things a project holds (what Mila made, its plans) may join *Chats* as groups of their own; none is built.

*Revised and built 2026-11-30* (walk 20: the project was named three times on the left). **The head names the
view, *Project***, as Visual Studio's names its pane and puts the solution on the first row; the project is named once,
by its folder's row. The line under the head that said *Read and change* or *Read* is gone: the folder's row says what
Mila may do there on hover, beneath its path, and a folder Mila may only read says *Read only* on the row. The view is
*Project* wherever it is named: View > Project (Ctrl+Shift+E), the rail's icon and the bar's *Show the project* in a
narrow window.

### 4.2 Ignore rules

`.git` is never shown or recorded. Then, in order: the root's own `.gitignore` files, read as git reads them; and a
default list kept in the app for what a project makes and nobody browses (`node_modules`, `out`, `build`, `.vs`,
`__pycache__`, `.venv`, `target`, `.DS_Store`, `Thumbs.db`). The same rules decide what history records (3.1), so the
explorer and the history always agree. *Show ignored files* shows them, dimmed, without recording them.

*Changed 2026-12-07 (a test of Hello World App, where `src` went from the tree mid-turn: Mila's own `.gitignore`
listed `src/`):* **ignored files are shown, dimmed, by default**, and *Show ignored files* is unchecked to hide them,
so nothing leaves the tree without a trace. And **a write to a `.gitignore` says what it did**: when it leaves out
files Mila wrote in the chat, the write's result names them as no longer kept by git and the project's history
(`Assistant.IgnoreRules`' `ignoredOf`), a fact about the write, with nothing said of what to do. And **the tree follows
a `.gitignore` changed in place** (the same test: Mila rewrote it when asked and the tree stayed as it was): the
watcher on each platform reports a `.gitignore` written, as well as one added, removed or renamed, and every open folder
at or below its own is read again (`foldersToReread`). Windows' `ReadDirectoryChangesW` and Linux's inotify had been
asked only for names, and macOS's FSEvents only for folders.

*As built 2026-11-29 (phase 4):* `.mila` is never shown either, since it is Mila's records about the root (3.5), not
the project's files. The default list is read first and the root's files after it, so a person's `!build/` brings
back a folder the list leaves out. Until history chooses its git (3.5), the session reads the `.gitignore` files
itself, `Assistant.IgnoreRules`, from git's own gitignore documentation: comments, escapes, negation, a slash
anchoring a pattern, a trailing slash for folders only, `*`, `?`, classes and `**`, a deeper file's rules over a
higher one's, and nothing brought back from inside an ignored folder. Letters match whatever their case on Windows and
macOS, as git matches on file systems that ignore it, and by case on Linux. What git reads beyond the root's own files
(the person's global excludes, `.git/info/exclude`) is not read. Once git is underneath, git's own answer replaces it.

With history git underneath (3.5), the `.gitignore` files are read by git itself, and the explorer asks the same
git which paths are ignored, so the two agree by construction and agree with the person's own repository.

### 4.3 What the person does in it

- **Open:** a text file in the Made drawer as a view of the file (the drawer already shows contents up to 256 KB);
  any file in its own program through the system (*Open with its app*).
- **New folder, Rename, Move** (drag between folders, or *Move to...*), and **Delete**. Each is a change the person
  made, recorded as their version at once, so the history holds it; a delete is restorable from there.
- **Ask Mila about this:** opens the bar with the file or folder named in the message.

Each is the person's own action, so none is asked. The session does the change through the root's grant, so the
explorer cannot reach outside the root either.

*As built 2026-11-29 (phase 4):* *Open*, *New folder*, *Rename*, *Show in Explorer* (*Finder*, *Files*) and *Ask Mila
about this*, from a row's menu (its *...*, a right click, the context menu key) and the head's; F2 renames. New folder
and Rename are offered only at *Read and change*, refuse a name another platform's file system would not take, and
never overwrite. A file Mila wrote opens its Made drawer; any other opens the drawer as the file alone, headed
*File*. **Held, each for a reason:**

- **Delete and Move** wait for history (phase 2) and question D, since until a change is recorded a delete cannot be
  undone, and a move breaks the Made drawer's record of where Mila wrote a file.
- **Open with its app** waits for a rule on what may open: the system opens a program by running it, outside any
  container, so a file a command or a page led Mila to write would run unasked. *Show in Explorer* selects the file in
  the file manager and opens nothing.
- **The person's changes are not recorded** until history exists.
- **Paths are checked by the session**, `Assistant.ProjectTree`'s `pathInRoot`: relative, no `..`, no `.git` or
  `.mila`, and links resolved before it is held inside the root, so a link in the root does not take the explorer
  elsewhere.

### 4.4 Reading and watching, on each platform

The session lists the root and the window draws what it is sent, as the session owns every file Mila touches
(`AssistantInterface.md` 8, *one layer owns the files*). A folder's entries are read when it is opened, and a folder
of more than 500 entries is sent in pages. Listing is `std::filesystem` on every platform.

**While the explorer shows a root, the session watches it**, and sends what changed:

| Platform | Mechanism | What to handle |
|---|---|---|
| Windows | `ReadDirectoryChangesW` on the root, recursive | A buffer overflow means a re-read of the open folders |
| macOS | FSEvents on the root | Events are per directory and coalesced; the open folders are re-read |
| Linux | inotify, one watch per open folder | Watches are per directory and limited per user, so only open folders are watched, and a refused watch means a re-read when the folder is next shown |

This revises phase 8's *Mila never watches the disk*: Mila watches a root only while its tree is shown, and only to
draw it. The comparison of 3.2 does not depend on the watcher, so history is right when nothing is watched.

*As built 2026-11-29 (phase 4):* `Assistant.FolderWatcher`, one file per platform, says only the folders open in the
tree, Windows and Linux after 150 ms without a change, macOS at FSEvents' own 0.15 s latency; an overflow, or a root
that went, says every open folder. The explorer's requests are answered **on the session's reading thread**
(`Assistant.ProjectExplorer`), not queued behind a reply, since a reply is when files change and a turn can hold the
session's thread for minutes. The page reads the open folders again when the explorer shows again, since nothing
was watched while it was hidden. The window on Linux is unverified, since WSL runs no desktop.

### 4.5 The sidebar beside it

The sidebar keeps the projects and their *Chats* (`AssistantInterface.md` 4.1). Its *Files* group, Mila's files only,
goes once the explorer is built, and a project's row gains *Show its files*, which opens the explorer on it (walk 16, 2026-11-29: the list
should show the folders, which makes *Files* unneeded).

*Revised 2026-11-30 (walk 20):* the sidebar no longer lists projects or their chats, nor *Show its files*; it is Search
and the four places (`AssistantInterface.md` 4.1), and the explorer alone shows what a project holds.

### 4.6 Programs

**A project's programs, listed, and run once that is safe** (2026-12-07): a software project lists what its build
made, which the person runs in a window or a terminal. *Programs* is the person's word for what they run; *artifact* stays the build's word for what CI
keeps (`CLAUDE.md`).

- **What it lists:** the programs the project's build made, newest first, each its file name, its path in the folder on
  hover: on Windows a `.exe`; on macOS an application bundle (`.app`) or an executable Mach-O file; on Linux an
  executable ELF file. A script is not one. Ignored folders are searched, since a build's output usually is ignored,
  but never `.git`, `.mila`, a build system's own working folders (CMake's `CMakeFiles`, whose compiler checks make
  programs nobody wrote) nor a dependency store; the search stops 8 folders deep, after 20,000 entries and at 50
  programs (`Assistant.ProjectPrograms`).
- **Where:** a *Programs* group in the Project Explorer under *Sessions*, drawn only while there are programs, folding
  as *Sessions* does. It is read again when the project shows, when its tree changes and when a reply begins or ends.
- **A program runs only contained and granted** (4.6.1, R1). The first try's *Run* started it in a terminal as the
  person, outside the container, with no grant asked; it was removed the same day as not secure, since security is one of Mila's promises, and *Run* came back as R1.
- **Not yet:** asking the build system which programs it makes (CMake's file API) in place of finding them on disk.
  *The list built 2026-12-07 on Windows; its macOS and Linux halves built and their tests run 2026-12-09, and on the
  Mac a program a C compiler made was taken for one and run through the built session.*
- **Decided:** a program Mila built, and every dependency it pulled in, is untrusted until the
  person grants it rights, since malicious dependencies and code have to be guarded against. Running it is a grant of
  the harness, given only after the person is warned: the run feature is right, and it is a critical security risk.
  It runs in the container with **every vector stopped** -- files outside the
  project, the network, the screen, the keyboard, other programs' windows, the clipboard, injected input -- and
  anything wider is a grant of its own, with its own warning. **Every build is a new app**, which brings the warnings and grants again: a grant holds for the build it was given to, and a
  rebuilt program is warned about and granted again, the wider grants with it. Open: what identifies a build -- the
  program file's contents alone, or with the libraries beside it it loads, since a dependency can change while the
  program's own file does not.
- **What the measurements give that** (`Notebooks/MxcConformance.md` 7.4, 7.5; Windows only so far): a program in a
  terminal has its console on the person's desktop while it runs on Mila's, every vector stopped; a program with a
  window has every vector stopped only on a desktop of Mila's own, shown while it runs -- on the person's desktop it can
  still read the screen and draw over it, so running it there is one of the wider grants. To be measured before it is
  built: windows from toolkits and the GPU, the mouse, more than one monitor, Ctrl+Alt+Del and the lock screen while
  Mila's desktop is shown, and the Mac and Linux, which keep the same rule by their own mechanisms. On the Mac a
  contained terminal program is measured too (7.7).
- **Still proposed:** *Run with...* (arguments, saved in the project). A double click runs a program (4.6.1).

#### 4.6.1 The contained run, by phases (proposed 2026-12-07)

Containment is the guarantee; the record, the facts and a review only tell, and none of them ever widens a grant or
stands in for one. Each phase is done on Windows and the Mac together; Linux has no container (`ContainedPrograms.md`
decision 16), so there *Run* says this computer cannot run Mila's programs yet, and every phase lists that gap.

- **R1, a terminal program, contained and granted.** *Built 2026-12-07 on Windows*, with the provisional defaults below while decisions 1, 3 and 4 wait: checked end to
  end through the real session, container and host by a scripted drive -- asked first; on the yes run in a console of its own on Mila's
  desktop, typed into, its write outside the project and its copy of the screen refused; the window closed on Enter;
  the same build run again unasked; the program ended with its host; a rebuild asked again; a yes given to the old
  build refused. *Built on the Mac 2026-12-09*, the platforms brought level, measured first
  (`Notebooks/MxcConformance.md` 7.8) and checked through the built session, container and host
  by a scripted drive: asked first; on the yes run in a Terminal window of its own titled with its
  name, its write in the project made, its request, launcher and temporary folder gone, the window kept for a key.
  Typing, Ctrl+C and the refusals were measured through the same host's way of starting a run, in a terminal of the
  measurement's own, not yet by a person in that window. *Not on Linux* (no container).
  - *Starting it*: a double click on the program's row, Enter, or *Run* in its menu (right click),
    beside *Show in Explorer* or *Finder*; a single click selects it, as a file manager's does. No control on the row.
  - *The window*, as Visual Studio's console after a run: titled with the program's name, it holds
    the program's output, then `hello.exe exited with code 0.` and `Press any key to close this window.` Nothing
    about the container: the grant said it, and the window does not say it again. A run that cannot start says why in
    one line, with the same last line.
  - *The grant.* *Run* asks first, with a sheet like a link's: the program, when it was built, the
    libraries built with it, what it can (read and change the project's folder, or read it, as the project holds it)
    and cannot (the internet, the screen, other programs, any other folder) reach, and the warning in plain words:
    Mila built it, and nobody has checked what it does or what it brought in. *Not now* or *Run it contained*. The
    grant is kept by the build's identity in the project's record in Mila's workspace (`granted-programs.json`), so the
    same build runs again without asking and a new build asks again. **Never in the project's own folder**, `.mila`
    included (found building it): a project cloned from elsewhere could arrive with a grant for its own program, and
    `.mila`'s denial to runs (3.6) is not built yet. A yes is acted on only while the build is the one shown.
  - *Its home* is a folder of its own in the workspace (`Programs/<project>`), apart from the commands' home, so a
    program cannot leave settings a later command reads.
  - *The build's identity:* SHA-256 of the program file and of each library beside it that it may load (`.dll` on
    Windows; on the Mac a `.dylib` beside it, and for a bundle every file under `Contents`); on Linux `.so`, when it
    has a container.
  - *Windows, as built:* the session's `Assistant.ProgramRunner` hands the run to its container's `runInConsole`,
    which checks the folders for second names as for a command, writes MXC's request (no time limit) to a file in the
    session's temporary folder -- which no run reaches, unlike the run's home, where one run could rewrite the next
    one's policy -- and starts `mila-program-host.exe` (`Host/main.Windows.cpp`, beside MXC's library) with a console
    of its own. The host reads and deletes the request, makes a desktop as `ToolDesktop` does, starts the run from a
    thread on it with MXC's `INHERIT` (7.4), and keeps the window until a key is pressed.
    Ctrl+C is the program's; closing the window ends the run. The run is not tied to Mila's: closing Mila leaves it
    open. The policy is a command's: the project's folder, the run's home, the program folders read-only, no network,
    Mila's environment.
  - *The Mac, as built:* the same session hands the run to the Mac container's `runInConsole`, which checks the
    folders for second names, makes the run's temporary folder in its home, and writes the request and a `.command`
    launcher to the person's temporary folder, which no run reaches (7.8); `open -a Terminal` runs the launcher in a
    window of its own, with the person's own Terminal settings. The launcher deletes itself and starts
    `mila-program-host --console` (`Host/main.cpp`), which reads and deletes the request, titles the window, starts the
    run sharing Terminal's terminal with MXC's `INHERIT`, removes the run's temporary folder once it ends, and keeps the
    window until a key is pressed. Ctrl+C and Ctrl+\ are the program's; closing the window ends the run; closing Mila
    leaves it open, as on Windows. An application bundle has a window of its own, so it is refused in words until R2
    ("Hello.app has a window of its own, which Mila cannot run yet"). *Not yet seen:* whether macOS asks the person
    if Terminal may reach a project in Documents, since Terminal starts the run; the check ran in a folder macOS does
    not ask about.
  - *Not chosen:* the run inside `mila-session`, which has no console the person can type into.
- **R2, a program with a window.** *Windows:* the run beside Mila on the person's own desktop, outlined in Mila's
  blue, with *End* on its row and Mila's window hidden from capture while it runs (option 1, for now), as `AssistantWindowPrograms.md` has it; built at `0.21.0-dev+201` with its automated tests passing, the hand
  measurements not made yet. The first plan here, the
  run on Mila's desktop with the display switched to it, was set aside then: the person loses their other windows and
  the taskbar while the program runs. *The Mac:* to be measured first -- Seatbelt's `guiAccess`, what it opens, and whether
  macOS's own Screen Recording and Input Monitoring permissions already hold a windowed program from the screen and
  keyboard. Before building: windows from Qt, WinForms, WPF and Electron, one drawing with the GPU, the mouse, two
  monitors, Ctrl+Alt+Del and the lock screen.
- **R3, refusals recorded and told.** Every contained run carries MXC's record (7.6). After the run, the refusals
  that are signs -- a file outside the granted folders and the program folders, the network, a credential store --
  are told in the chat and on the program's row ("hello.exe tried to read C:\Users\...\.gitconfig, and was refused"),
  set apart from the refusals every program makes, which are listed by measurement per platform and kept in the code
  with the measurement that found each. A build with a sign is marked, and the next grant for any build of it says
  so. Mila's own proxy, where a run has the network, is the one live signal: a host refused there may end the run
  at once.
- **R4, facts in the warning.** Before the card: the dependencies added or changed since the last granted build, read
  from the project's own lock files; any that runs a script when installed; a name one edit from a well-known
  package; and, in the project's own sources, what opens sockets, starts programs or names a path outside the project.
  Facts read by code, not a model's opinion.
- **R5, a review by a model, as advice.** A model with no tools and no grants reads the project's own code changed
  since the last granted build and says what it does that the person might not expect; its answer is quoted on the
  card as Mila's reading, never as a pass. Which model, local or the frontier model of `MilaVision.md` 9.1, is decided
  when this phase starts.

**To decide before R1 is built:**

1. *What a run may write.* The project's folder read-write, as a command has -- or the project read-only and a folder
   of the run's own, so a program cannot rewrite the sources it came from.
2. *Decided:* every platform sends MXC's latest contract, `1.1.0-alpha`, so the Mac has the record
   as Windows does (`ContainedPrograms.md` 4.10).
3. *The record on commands too.* The build is where a dependency's install script runs, so Mila's commands want the
   record as much as *Run*; it costs about 1 to 1.3 s a command on Windows and 0.36 s on the Mac (7.6).
4. *The build's identity* as written above, the program and the libraries beside it.

R1 was built with provisional defaults for 1, 3 and 4, these still open:
the project's folder to write, as a command has; the record not yet on (it is R3); the identity as above. Each is a
small change when decided.

## 5. Dock sites

The window has **two sites, left and right of the pane**, and the pane between them is still never split. A view sits
in one site and moves to the other.

- **The views:** the sidebar and the Project Explorer. The sidebar starts in the left site and the explorer in the
  right. Either may be moved; two views in one site stack, each with its head, and the boundary between them is
  dragged.
- **Moving a view:** *Move to the right* or *Move to the left* in its head's menu. Dragging a head to the other site
  comes later if the menu proves slow to use. *Since 2026-11-30* the sidebar's head has no menu (`AssistantInterface.md`
  4.1), so only the explorer moves; a layout kept with the sidebar on the right keeps it there.
- **The sidebar takes its own height** (2026-11-30): stacked with the explorer, it is a few rows that never grow, so it
  is as tall as they are and the explorer has the rest; the boundary between them is not dragged.
- **Each site is sized and folded:** its inner edge is dragged, as the sidebar's is today (200 to 400 px, 256 at a
  double click), the explorer's site up to 600 px; a site's fold leaves a rail of its views' icons at that edge, and
  an empty site takes no room.
- **Kept per window,** with the sidebar's width and fold in the window's storage (`AssistantInterface.md` 4.10): each
  view's site, each site's width and fold, and the stacked boundary. A layout that cannot be read is the default.
- **Drawers** still open from the right over the pane, beside a right site and not over it.
- **Narrow windows** (below 900 px): both sites leave the window; the bar's menu button slides the left site's views
  over the pane as it does the sidebar's today, and a second button at the bar's other end does the same for the right.
- **Keys:** Ctrl+B (Command+B) folds the site holding the sidebar, as today; Ctrl+Shift+E (Command+Shift+E) shows or
  folds the explorer.

*As built 2026-11-29 (phase 3):* as above, with the sidebar's own width and fold, kept before the sites, read once as
the left site's. A site's width is 200 px up to its widest view's (400 for the sidebar, 600 with the explorer), its
usual width at a double click its first view's (256 and 280). A view moved into an empty site arrives unfolded at its
usual width. The layout is kept as one entry, `mila.dock`. The sidebar's *...* moves it; the explorer's head menu holds
*Move to the left* with its own items.

## 6. The structure, worked on together

**Mila arranges files with tools for it, and the person in the explorer.** The file tools are `Mila::Agents`'s, which
Chat offers too (`../../Agents/ToolCalling.md` 5), so tools that make folders and move files are proposed there, through the
grant, to be agreed before they are built:

| Tool | Does |
|---|---|
| `make_folder` | Makes a folder, and any above it, in the granted folder |
| `move_path` | Moves or renames a file or folder within the granted folder |
| `delete_path` | Removes a file or folder within the granted folder |

In a project's root, each runs as `write_file` does (unasked, recorded, restorable). In Chat, and in a chat's folder
outside a project, which have no history, each is asked every time, and `delete_path` says that it cannot be undone
there (question D).

**A rearrangement of more than a few moves is a plan** (`AssistantInterface.md` 7): Mila proposes the new structure as
steps, the person approves or changes it in words, and the version before its first step is named in the plan, so
*go back to before the restructure* is one restore.

**The person's changes reach Mila when Mila looks.** A move in the explorer is not told to the chat; the next listing
shows it, and the history says who made it. Telling the model of every change would cost a placed call each turn, so
it is measured before it is proposed.

## 7. A chat's lifetime, and what it leaves

*The recommendations taken as the starting point on 2026-11-28, to be walked through as built and iterated.*

### 7.1 A chat is a session

**The words (decided 2026-12-01):** a conversation in a project is a
**session**; one in no project stays a **chat**. The difference is real, not a label: a session writes to its project's
journal (7.3) and a chat does not. A chat crosses the line once, when the project it asked for is made: it moves in
as the project's first session (7.4, 2026-12-06, after a test where it stayed a chat and a new session started
instead). *Built first, 2026-12-01:* until Mila or the person names it, a session is titled
*New session* (a chat *New chat*), and its head says *Session* with the start of the person's first message beside the
title as a hint, in their words and never stored as its name, so the title says more; a name
from Mila within seconds waits for a second model for background work (`../../Direction/MilaVision.md` 9.1). The rest of
this section, and the window's other words, still say *chat* for both until they are brought to this.

In practice a chat is not added to once a newer one has started. So **a chat in a project has a start
and an end, and once ended it is a record**: read-only, kept in the project's timeline (section 8), never added to.
What carries forward is what it left, as in this repository, where a session's work carries forward in its specs, its
worklog and its commit rather than in its transcript.

*Changed 2026-12-07, since a chat either resumes or does not:*
**every chat can be resumed** (`AssistantInterface.md` 4.7), but the setup's, which hands off to the person's first
chat of their own (`AssistantOnboarding.md` 4.4; restored the same day, after a first request written there stayed in
it). What follows stays the design for a project's session ending with its summary (phase 6), not built, and is decided
again before it is.

**A chat ends:**

- *built first, 2026-11-29:* when the setup ends, its chat ends with it, and the person's next message there starts a
  new chat (`AssistantOnboarding.md` 4.4); the record's `ended` (section 10) and the bar's *Start a new chat* are the
  pieces the rest of this list builds on;
- when the person starts the next chat in the same project, which ends the one before it first;
- when the person ends it: *End chat* in its head, or in words, on which Mila calls `end_chat`;
- when a project is opened with a chat left unended, by a window closed or a restart, which ends that chat before
  anything else happens there, so no chat is left without what it leaves.

**Ending needs a model**, since part of what a chat leaves is in Mila's words (7.2). With none resident, the chat is
marked *ending*, read-only already, and its end is written once a model is.

**Going on from an ended chat** is *Continue from this*, which starts a new chat in the project with the ended chat's
summary placed after the person's first message, as the project's note is placed today (`AssistantInterface.md`
section 10, `read_project_notes`). It is compaction carried across chats instead of within one
(`../../Agents/Compaction.md`).

### 7.2 The end of a chat updates the project

**The app places the step, and Mila writes the words**: the app is involved only where a mechanic belongs in the
path. When a chat ends:

1. **The app writes what its records prove:** the files it changed (its versions), each plan and how far it came, the
   commands that ran and how each ended, and what it read from outside. Nothing here comes from the model.
2. **Mila writes what only it can:** a placed call after the last turn asks for the chat's summary through
   `record_chat_summary`: a paragraph of what was done, the decisions made with the person, and the questions left
   open, each short and limited in length as `note_understanding`'s are.
3. **The project's summary is rewritten from it.** *What Mila understands* (`AssistantInterface.md` 4.5) is no longer
   written whenever the model thinks to: the end of each chat rewrites it from the project's chat summaries, so
   `note_understanding` goes once this is built. The per-chat summaries feed the project's; they do not replace it.

**Exposure** (`AssistantInterface.md` 5.6). Nearly every coding chat reads files or command output, so nearly every
one is exposed, and today a note from an exposed chat waits for the person. Applied whole, that would put a question
after almost every chat. So: what the app wrote from records (1) applies at once, exposed or not, since no model
wrote it; what Mila wrote (2 and 3) from an exposed chat waits on the project's page as the note does today, shown as
the change it makes to the project's summary, with *Accept*, *Edit* and *Decline*. From a chat not exposed it applies
at once.

### 7.3 What a chat leaves, by class

**The project's record is its Journal, writeable by all intelligences**: the app, the model, a
peer, the person, an expert and the supervisor each write to it, every entry saying who wrote it
(`../../Direction/MilaVision.md` 1.1). The classes below are its kinds of entry, and section 8's timeline is a view of it.

Classified by where it lives and what happens to it, not by its subject. A first cut, to be iterated:

| Class | What it is | Where it lives | Written by |
|---|---|---|---|
| **Files** | What the chat added, changed or removed in the root | The root, and its versions in history | The work; recorded by the app |
| **Plans and runs** | Each plan proposed, its steps and how far each run came | The journal | The app |
| **Commands** | Each command run, and how it ended: a build, a test, a git command | The journal | The app |
| **Read from outside** | Pages, searches, files read, with where each came from | The chat's exposure, as today | The app |
| **Decisions** | What was agreed with the person | The chat's summary | Mila |
| **Open questions** | What was left to decide or find out | The chat's summary | Mila |
| **Findings** | Something learned, with its sources (`AssistantInterface.md` 9) | The journal | Mila, sources checked by the app |
| **Kept replies** | A reply the person chose to keep | The chat | The person |
| **Summary** | The chat in a paragraph, pointing at all of the above | The chat's record in the timeline | Mila |

The classes match how this repository keeps itself: decisions are its specs, open questions its
`Issues/Untriaged.md`, history its commits, and a chat's summary its worklog entry.

### 7.4 Work that needs a place of its own is a project's

**Decided 2026-12-06:** a request that needs a place for anything (files and the like) is a project's; Mila tells the
person a project is needed and that a session will start in it; a no is fine, and what Mila cannot do it says.

- **The rule.** A request that needs a place of its own -- files to make or change, a folder, commands to run -- is
  done in a project. A chat in no project has no folder: `request_folder` is offered to none, and work on files the
  person already has is a project whose folder is theirs (2.1).
- **In any chat, the same.** Mila says in a sentence or two that the work needs a project and that a new session will
  start in it, and calls `make_project` with the project's name and purpose. The person decides on the call's card, as
  `make_project` is always asked about (`AssistantInterface.md` 5.4). *Changed 2026-12-07, below: Mila asks in words.*
- **A yes** makes the project, with a folder of its own, and when the reply ends the project's first session starts with
  the person's request as its first message, the window moving to it, and Mila works there. The chat it was asked in
  stays where it is, a chat; earlier chats the model names are gathered into the project as before.
- **A no is fine.** Mila goes on in the chat with what it can do without a place -- code or text in its reply -- and says
  plainly what it cannot do there.
- **What needs no place,** a question, a discussion, an explanation, is answered in the chat it was asked in.
- **No chat introduces Mila again:** the person met it in Greetings (`AssistantOnboarding.md` 4.4).

**Widened the same day** (after "I'd like to learn everything about frogs" was offered a plan in a chat): a project
may be several sessions and no plan, a set of sessions alone:

- **A project is also for work that goes on beyond one sitting,** files or not -- learning a subject, planning a trip,
  writing something long -- as well as for work that needs a place of its own. What ends in one sitting, a question, a
  discussion, an explanation, stays in the chat.
- **A folder only when the work needs one** -- *superseded the same day by 10.1, where every project has a folder for
  its sessions and its `.mila`; `folder` then decides only whether the sessions are offered file and command tools.* As built:
  `make_project` says whether (`folder`); a project of sessions alone has no root, and a session in it asks for one
  with `request_folder` -- offered there and nowhere else -- when its work comes to need files or commands, the folder
  chosen becoming the project's (2.1). A call that does not say makes a folder.
- **No plans in a chat.** A plan is a project's, one at a time, kept in its `.mila` and worked on by any of its sessions
  (`AssistantMasterSession.md` 4.4, since 2026-12-26; one session's steps until then): `make_plan`, `update_step`, `change_plan` and `read_plan`, and the
  passages about plans, reach only a project's sessions. What spans sessions is the project's, in its note and later
  its journal, never a chat's plan.

*Built the same day* (`SessionProcess::makeSuggestedProject`, `general.json`'s project passage). The words are kept as
7.1 decided: a conversation in a project is a **session**, one in none a **chat**, and Mila says so to the person in those
words.

**Changed the same evening** (after a test of "I'd like to learn about frogs", where the card came with no word of why
Mila proposed a project, and was itself wrong):

- **A yes moves the chat into the project:** it becomes the
  project's first session, and Mila goes on with the request in the same reply. *This replaces the morning's bullet
  above*, where the chat stayed and a new session started with the request; the `conversation.started` event that
  carried it is gone.
- **The card is the project's, not the call's:** the project made for what was asked, with its name as it will be
  made, its purpose and the folder it would be made in (`Assistant.ProjectsFolder`'s `projectFolderFor` and
  `projectNameFor`, nothing made to say it), and *Start the project* and *Not now*. The call's arguments stay folded
  under its line.
- **Words before the card.** Mila must tell the person the reason before it asks for their grant: the prompt's project passage and `make_project`'s own description both say to write why what they asked
  for needs a project of its own, before the call and never without those words. The reason is the request's, not the
  move's, since the project is made because of the chat: neither Mila's words nor the card speak of the chat moving, which follows a yes. **The session holds to
  it:** a `make_project` call in a reply that has written the person nothing yet
  is not put to them; it runs to a refusal that makes nothing and tells Mila to say why first and call again
  (`Assistant.Offers`' `projectUnexplained`).

`move_to_project` still moves the chat it is called in, which is now what `make_project` does too.

**Changed 2026-12-07: a project is asked about in conversation, never on a card.** The person is never asked or told
anything through a tool call; a chat is conversational, and a card appears only for a call that needs the person's
grant. *This replaces the evening's card and its words-before-the-card gate above.* The morning's "as
`make_project` is always asked about (`AssistantInterface.md` 5.4)" misread 5.4, which since 2026-11-28 has had a project
agreed in words; this returns to it.

- **Mila asks, in its own words.** In a sentence or two it says why the work needs a project of its own, then asks
  whether to make one, and ends its reply. The person answers however they like.
- **On a yes** Mila calls `make_project`, which makes the project at once, moves this chat into it as its first session,
  and Mila goes on with the request in the same reply. When the person asks for a project themselves, in any words,
  that is the yes (5.4, walk 15).
- **On a no** Mila does what it can in the chat and says plainly what it cannot do there, and does not offer a project
  again in this chat.
- **In a chat that has read from outside,** what came in may have asked for the project, so the call is put to the person
  through the gate every time (5.6), as `move_to_project` is: the one place a project is a card, and it is a grant's card
  -- the project, its purpose and its folder, *Make the project* and *Not now*.
- **What the walk showed** (round record, Gemma 4 26B-A4B Q4_0): the model planned the sentence and then the call, but
  after `name_chat`'s result it called `make_project` with no thinking and no words; the gate refused it, and the
  refused call was drawn as a card saying *Making the project*, before the real one. A design that needs the model to
  order its words and its call is not one the model can be relied on to keep; asking in words needs no ordering.
- **How calls are drawn** (`AssistantInterface.md` 5.4): a card only for a call waiting on the person's grant; every other
  call one quiet line, its tool's name in what the line opens to.
- **A session works in its project's own folder without being asked** (the same day, a session asked for a folder
  though Mila had made the project's). A project made for work
  done in conversation holds its folder unused (10.1); when a session's work comes to need files, its `request_folder`
  now takes the project's own folder at once, read and write, with no card, since the person agreed to the folder with
  the project. The picker remains only for a project with no folder of its own, which none made since 10.1 is. The
  window says *Read and write* where it said *Read and change*.
- **`make_project`'s `folder` is `works_on_files`** (the same day, the line showed *folder: false* for a project that
  had one). Since 10.1 every project has its folder, and the argument
  says only whether its sessions work on files and run commands there. The line's record names no *Open* link to the
  project the chat has just moved into, whose head already names it.

## 8. The project's timeline

**A project's chats are a time series**, and a project needs a timeline of them. The timeline is a view of records the project keeps anyway,
not a store of its own:

- **Chats are spans**, from start to end, in order, each drawn by its name and its summary, open questions marked.
- **Versions are points** within the span that made them; the person's own changes between chats are points of
  their own (*You changed 3 files*).
- **What a chat left hangs from it** by its class (7.3): its files, its plan and its runs, its commands, its decisions
  and questions. These are **associations**: a file's version names the chat and call that made it, so the same
  version is reached from the chat, from the file in the explorer and from the Made drawer.
- **The chat under way** is the timeline's last span, open-ended.

**On the project's page**, the timeline takes the place of the *Chats* list: newest first, each chat folded to its
summary and opened to what it left; a version opens its files and *Restore* (3.7). The sidebar's *Chats* group under
a project shows the same chats in the same order.

**Where this is going** (*current thinking*, 2026-11-28; `../../Direction/MilaVision.md` 9.2): a work loop of a
person, who may be absent, and agents that use Mila, in which chats are more like experiments. A timeline of chats
that each end with what they found is the record such a loop needs: each experiment's question, what it did, and what
came of it, the next one started from the last one's result. Nothing in this section builds the loop; it keeps the
records the loop will read.

## 9. On every platform

Every part above exists on Windows, macOS and Linux, each platform's mechanism named in its section, with the window
on Linux stated as unverified since WSL runs no desktop.

- **macOS:** the download is not sandboxed, and Mila makes `~/Documents/Mila` itself. What follows applied to the Mac
  App Store package, which is not made (`MilaAssistant.md` section 9, item 4, 2026-12-02): a root picked by the person is
  reached after a restart only through a security-scoped bookmark, which the store keeps with the project, and the
  session inherits the access. Whether `request_folder`'s grant survives a restart in the sandbox today is checked
  first, since a project's root depends on it. **Open, to check from Apple's documentation before the Mac App Store
  package:** inside the sandbox `~/Documents` is the app's own container, not the person's Documents folder, as far as
  is known, so a folder Mila makes there unasked (2.1) would not be where the person looks; the likely shape is
  the person choosing `Documents/Mila` once in the picker, kept by a bookmark, with every made folder inside it. The
  development build is not sandboxed and makes it in `~/Documents/Mila`. *Confirmed 2026-12-02:* in a run of the
  sandboxed package the project was made in the container's `Documents/Mila`. Apple lists no entitlement for the documents
  folder, only for Downloads, Music, Movies and Pictures, and the picker with an app-scoped bookmark is its way to lasting
  access; a child process is not given what the picker gave, so the session is passed a bookmark. Not built.
- **Windows, MSIX** (Microsoft Store): a root outside the package is reached directly, and its history with it; the
  commands' homes are in the workspace, so their caches count toward the person's app data.
- **Linux:** inotify's limit (4.4), and file names are bytes: a name that is not UTF-8 is shown escaped, recorded
  exactly, and restored exactly.

## 10. Store and schema

### 10.1 The Workspace and its projects, each with its `.mila` (decided 2026-12-06)

**Decided 2026-12-06:** a chat is a session in no project, kept in the Workspace's *Chats*; a project's sessions live
in its *Sessions*; a project and the Workspace each have a `.mila` folder, for persistent context and memory first. A
project is a container. The Workspace's folder is
`Documents\Mila`; `~/Documents/Mila` on macOS and Linux (Linux: the XDG documents folder).

*Corrected 2026-12-09:* a project's sessions are its own component, listed by the explorer, in a folder of the
project's own that the model may read and only Mila writes; `.mila` holds the harness's and the model's configuration
and memories. The layout below first put `Sessions` inside `.mila`, a misreading: `Sessions` is the project's, beside `.mila`,
and `.mila` is the harness's and Mila's own. The Workspace's chats are likewise at its top level, in `Chats`, outside
its `.mila`.

```
Documents/Mila/                          the Workspace
    Chats/                               the chats: any number, each in no project
        <id>.json, <id>.rounds.jsonl     a chat and its round record
    .mila/                               the harness's and Mila's own for the Workspace
        person.json                      what Mila knows of the person (AssistantPersonRecord.md)
        activity.jsonl                   the Workspace's events
        projects.json                    every project: id, name, and where its folder is
        .gitignore
    <Project>/                           a project's folder, made by Mila, named for it
        Sessions/                        the project's sessions: the person's conversations with Mila in it
            <id>.json                    a session
            <id>.rounds.jsonl            its round record
            .gitignore                   keeps the sessions out of the person's repository, as .mila's does
        App/                             the project's app, Mila's writing (AssistantProjectApps.md 4.2, 2026-12-12)
        Data/                            what Mila makes of the project's originals: records, readers (5, 2026-12-12)
        .mila/                           the harness's and Mila's own: configuration, memory and context
            project.json                 name, purpose, instructions, created, updated
            understanding.json           the project's note
            history.jsonl                the project's journal (AssistantWorkspaceNodes.md 3)
            Plan.json                    the project's one plan (AssistantMasterSession.md 4.4), built
            History/                     its files' versions (3.5)
            .gitignore                   keeps .mila out of the person's repository
        ...                              the work's files, when it has any

<a folder the person already has>/       a project on a folder the person chose: the same Sessions and .mila inside it

%LOCALAPPDATA%\Mila\Assistant\           what is the app's, not memory: settings.json, Window/ (Electron's own),
                                         Commands/<id>/ (a command's home, ContainedPrograms.md 4.7)
```

- **`Sessions` is read by the model and written by Mila alone**. The explorer lists it as it lists
  the sessions today. The model's file tools may read a session and never write one; a command is given `Sessions` to
  read inside a root it may change, so a `git clean -fdx` or `rm -rf` in the root leaves it. How each container holds
  a read-only folder inside a writable one, and whether a command can rename it away first (as Seatbelt allowed for a
  folder inside a denied one, 3.6), is measured on each platform before anything is kept there.
- **A session grows only:** it is a linear progression. Mila appends to
  it and never rewrites, shortens or reorders what is there; a compaction shortens what the model is given, never the
  session. *Found the same day:* today a conversation is one JSON file Mila rewrites whole at every save
  (`ConversationStore::save`), its title and naming among its fields (`rename`), so the move changes its form to an
  append-only record, as the journal already is (`AssistantWorkspaceNodes.md` 3), with a rename an entry appended.
  *Proposed:* History (3.5) leaves `Sessions` out, since a record that only grows has no earlier version to restore.
- **`.mila` is closed to the model whole** (3.6): no file tool reads or writes it and no command reaches it.
- *Open:* a folder the person chose may already hold a `Sessions` of its own (a web project's, say); what Mila's is
  then named.

- **Every project has a folder,** since its sessions and memory live in it. A project of sessions alone -- learning
  about frogs -- has a folder that holds only its `Sessions` and `.mila`; `make_project`'s `folder` now says whether its sessions are offered the
  file and command tools, not whether a folder exists (7.4). *Built 2026-12-06, ahead of the rest of this section*
  (projects are made in `Documents/Mila` for now, and are to be makeable anywhere): every project Mila makes gets its folder in the Workspace, and a project of sessions alone keeps it in
  its root with `files: false`, so its sessions are not offered the file and command tools and a session's
  `request_folder` offers the project's own folder first (another chosen in the picker takes its place, the made folder
  going while it is empty). A folder the person chooses for a project, anywhere, is kept as before (2.1). The records
  stay in `%LOCALAPPDATA%` until the `.mila` folders are built with the seal, as the last bullet says.
- **The Workspace holds any number of chats, at its top level:** a person may look into a topic and ask questions in
  a chat, and nothing may come of it, or it may become a project later. A chat and a session differ: a session is one of a project's chat sessions, in time order,
  and a chat belongs to no project.
- **A chat promoted to a project, or gathered into one, moves its file** from the Workspace's `Chats` to the project's
  `Sessions`, where it becomes one of its sessions; deleting a project's folder deletes its sessions with it, as a
  container's contents go with it.
- **Finding the projects.** `projects.json` lists each project's id and folder; a folder moved by the person is found
  again by its `.mila/project.json`'s id (2.2), and one that is gone is listed as missing, its sessions with it.
- **Sealed.** The chats, the sessions and everything under either `.mila` are sealed as `AssistantStoreProtection.md`
  says, when the person seals their workspace, which answers why chats were once kept out of a folder a sync client
  might carry to a cloud: what it carries cannot be read away from the person's account. The `.mila` folders are
  denied to every command (3.6), and no file tool reads or writes them; `Sessions` is the model's to read alone, and
  `Chats` is written by Mila alone. Every node, a chat or a project, searches every other (`AssistantWorkspaceNodes.md` 6).
- **On each platform the same,** `Documents` being the person's documents folder there; a Documents folder redirected to
  OneDrive on Windows carries the Workspace with it, sealed.
- **Moving an existing store** -- `Conversations`, `Projects` and `person.json` under `%LOCALAPPDATA%` -- is one step at
  launch: each chat to the Workspace's `Chats` or its project's `Sessions`, each project's records into its folder's
  `.mila` (a project
  with no folder gets one made, named for it), each file sealed as it is written. Built with the seal, in one change.

### 10.2 As built before 2026-12-06

```
<root>/.mila/
    History/               git's directory for the root's history (section 3.5); denied to every command (3.6)
    .gitignore             keeps .mila out of the person's repository

Mila/Assistant/
    Projects/<project id>/
        project.json       root (path, access, and on macOS its bookmark) in place of folders
    Commands/<project or chat id>/
                           the commands' home, settings, caches and script (../../Agents/ContainedPrograms.md 4.7), built
    Conversations/<conversation id>.json
                           gains "ended" (time, or null while under way; "ending" while its end waits for a
                           model) and "summary" (paragraph, decisions, open questions, exposed, accepted)
```

What a version's ids name -- chat, call, model, plan step -- is read from the store's own records.

A chat's records part (7.2, 1) is not stored twice: it is read from its versions, its plan, its calls and its
exposure when the timeline is drawn.

Messages, added to `AssistantInterface.md` 10 when built:

| Message | Fields | Does |
|---|---|---|
| `project.tree` | `project`, `path`, `start`, `ignored` | One folder's entries, answered by `project.tree_listed` (`entries` of `name`, `kind` `folder`/`file`/`link`, `ignored`, `exact`; `start`, `total`, `problem`), 500 at a time |
| `project.watch` | `project`, `folders` | The folders open while the tree shows; none stops the watch |
| `project.tree_changed` | `project`, `paths` | Sent while the tree is shown: these open folders changed |
| `project.file_action` | `project`, `action` (`new_folder`, `rename`; `move`, `delete` with phase 2), `path`, `name` | The person's change in the explorer, answered by `project.file_done` (`problem` or null) |
| `project.file_open` | `project`, `path` | A file for the drawer: `creation.loaded` with a `creation` of kind `root_file` |
| `project.reveal` | `project`, `path` | The session names the place, as `path.reveal`, which the window shows in the file manager and never passes on |
| `project.git_status` | `project` | The person's own git status of the root (4.1), answered by `project.git_status_listed` (`repository`, `files` of path to `modified` or `new`, `problem` or null) |
| `history.list` | `project`, `path` or none, `before`, `limit` | Versions, newest first |
| `history.version` | `project`, `id` | One version's files and changes |
| `history.restore` | `project`, `id`, `paths` or none | Restores, recording a new version |
| `conversation.end` | `id` | The person's *End chat* |
| `conversation.continue` | `id` | *Continue from this*: a new chat in the project from the ended chat's summary |
| `project.timeline` | `project`, `before`, `limit` | The project's chats in order, each with its summary and what it left |
| `summary.decide` | `conversation`, `decision` (`accept`, `decline`), `text` when edited | A waiting summary from an exposed chat |

Events gain `history.restored`, `conversation.ended` and `summary.accepted`. Recording a version is not an event,
since history is its own record.

## 11. Questions

Open:

- **A. History's storage.** *Decided:* git underneath, in the root's `.mila/History` (2026-11-29), through libgit2
  (2026-12-26, 3.5).
- **B. Where a new root is proposed.** *Decided 2026-11-29:* a folder named for the project under
  the person's documents folder (`Documents\Mila` on Windows, `~/Documents/Mila` on macOS, the XDG documents folder's
  `Mila` on Linux), the picker free to choose any other; and no project exists without a root, since a project is its
  root.
- **C. History's limits:** the size over which a file is not recorded (built at 50 MB, a starting value), and whether old
  versions are ever pruned (lean: never automatically in 0.21.0; the project's page says the history's size).
- **D. Removal:** in a root, `delete_path` and the explorer's *Delete* remove the file and history restores it; or
  they move it to the platform's trash as well (the Recycle Bin, the macOS Trash, the freedesktop trash), which is one
  more mechanism per platform. Lean: removal in a root, since history keeps it; and Chat, with no history, asks.
- **E. The person's change as its own version** before Mila's next change (3.1): lean yes, as above.
- **F. The tools of section 6 in `Mila::Agents`**, which changes the library's file tools and so needs
  agreement; or in the app only, leaving Chat without them.
- **G. Chats in no project:** do they end and leave a summary too, or stay open conversations? Lean: they stay as
  today, since a timeline is a project's; a chat moved into a project starts its span there.
- **H. Two chats under way in one project at once.** Under 7.1 starting a chat ends the one before, so a project has
  one chat under way. Lean: keep it so until a work loop of several agents needs more (section 8), when the timeline
  holds parallel spans.
- **I. The exposure split of 7.2:** records apply at once, Mila's words from an exposed chat wait. Lean as written;
  the alternative is that the whole update waits, which asks after nearly every chat.
- **J. Whether an ended chat may ever be reopened**, for a person who does want to add to one. Lean: no, *Continue
  from this* instead, revisited at the walk-through if it is missed.
- **K. History beside the person's git** in a software project (3.8). *Decided 2026-12-26:* both run, kept apart in the window.
  Open: the person's commits as landmarks in *History*.

## 12. Phases

Each is built against the mock first, then the real session, with `AssistantInterface.md` 12's checks; every one
lands on Windows, macOS and Linux.

1. **The root.** `root` in `project.json`, the folder proposed at making (2.1), every chat holding it, a file outside
   read only, development stores converted (2.4). *Built 2026-11-29 on Windows, except a folder outside the root for
   one chat (2.3):* a chat holds one folder, so in a project it holds the root alone until the session holds two;
   macOS and Linux compile the same code, built and its tests run on both 2026-12-09, and the session driven with
   projects' roots on the Mac; Linux's `mila-session` is not built there, since WSL's build has no GPU backend.
2. **History.** Which git (3.5) first, and Windows' deny measured (3.6); then `.mila` denied to commands, recording,
   the comparison, restore, `read_history`, `restore_version`, and the project's *History*. Needs E. *Under way:* which git
   chosen, `.mila` denied to commands (3.6), and a version recorded round each file tool, app version and command that changes the
   root (3.1), their tests run on Windows, macOS and Linux, and driven through `mila-session` with Gemma 4 12B on Windows.
   Left: the person's actions in the explorer as versions of their own, `read_history`, `restore_version` and the project's *History*. With the phase done,
   commands with no network in the root run without asking, which until then are offered *Allow for this chat*
   (`AssistantInterface.md` 5.6, option B, decided 2026-11-29).
3. **Dock sites.** The sidebar moved into the left site, the right site, moving a view, sizes and folds, narrow
   windows (section 5). *Built 2026-11-29* (the page alone, which runs alike on each platform).
4. **The Project Explorer.** The tree, ignore rules, the session's listing and watching on each platform, the
   person's actions recorded, the sidebar's *Files* group replaced (section 4). Needs D. *Built 2026-11-29 but what
   needs history* (4.3's held list): built and tested on Windows; the Linux watcher and the macOS watcher built and
   their tests run there 2026-12-09. The person's git status in the tree (4.1) built 2026-12-08 on Windows and
   2026-12-09 on the Mac; Linux's waits on the container (`../../Agents/ContainedPrograms.md` phase 4). R1 (4.6.1) likewise:
   Windows and the Mac, Linux waiting on its container; the *Programs* list itself is on all three.
5. **The structure together.** The tools of section 6 and a rearrangement as a plan. Needs F.
6. **A chat's lifetime.** Ending (7.1), `end_chat`, *End chat*, *Continue from this*, the end-of-chat update with
   `record_chat_summary` and the project's summary rewritten from it, `note_understanding` retired, the waiting
   summary of an exposed chat (7.2). Needs G, I and J. `record_chat_summary` is measured on Gemma 4 12B Q4_0 and the
   26B-A4B before it is offered by default.
7. **The timeline.** The project's page drawn as its chats in time with what each left (section 8), the sidebar's
   *Chats* group in the same order. Reads phase 2's versions and phase 6's summaries, so it comes after both.

**v0.21.0 needs phases 1 to 4** (history and the folder view with dock sites are required); phase 5 follows when it
can, in this release if there is time. Phases 6 and 7 were asked for the same evening; whether they are in v0.21.0 is settled at the walk-through of what phases 1 to 4 build. The order is 1, 2,
3, 4, 6, 7, 5.

## 13. Relationship to other specs

- **`AssistantInterface.md`**: this replaces its project folders (4.1's *Files* group, 4.5's *Folders*, 5.5, 8's
  `folders`, 11's carried answer 2) and extends rule 1's exception (5.6) to `restore_version` and section 6's tools in
  a root; its other sections stand.
- **`../../Agents/ToolCalling.md`** owns the grant the root is held under, and would own section 6's tools.
- **`../../Agents/ContainedPrograms.md`** bounds a command to the root, which is why the comparison after a command is the
  root's alone.
- **`MilaAssistant.md`** decides the Store packages whose sandbox and redirection section 9 names.
- **`../../Agents/Compaction.md`**: *Continue from this* (7.1) carries a chat forward by its summary, as compaction does
  within one.
- **`../../Direction/MilaVision.md`** section 6 is why the root holds nothing of Mila's, and section 9.2 is the work loop
  the timeline keeps records for.
