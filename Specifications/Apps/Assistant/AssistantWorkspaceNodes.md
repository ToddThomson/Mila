# Mila Assistant's Workspace as Nodes: What a Node Fixes, Its Journal, and the Tree

How the Workspace and its projects become nodes, as `../../Direction/MilaVision.md` 1.2 pictures them: what every node
fixes, what it holds as content it may change, the journal every node keeps, and the tree the nodes form.

**Status** (2026-12-27): built are the journal's envelope, the record rebuilt from it, the tree of `within`, the Workspace
Explorer but for its dashboard, and Mila changing the workspace (sections 3 to 5.2). Not built: what passes between nodes and
search over them (6), and the memory's move (7). What is marked *proposed* is expected to move as it is used (MilaVision 1.2,
*How we get there*). Section 9 lists the phases and what macOS and Linux lack.

---

## 1. The idea

The Workspace is the root node, and a project is an intelligent node: a container with general information,
knowledge, connectors to data sources and the like. No structure constrains it: the engineering needs some structure,
but the structure is free to change itself.

So the engineering fixes the smallest envelope any structure needs, and everything inside it is content the structure
holds about itself and changes. *Node* is a word for the specs; the person sees *project* and *the Workspace*.

**Chats are nodes too:** the workspace is a graph of projects and of chats, each chat the Workspace's or one project's
(`AssistantMasterSession.md` 4.2).
`within` (section 5) is the part of the graph built so far, and places projects alone; how chats take part in it, and
what else links nodes, is still to be designed.

## 2. What a node fixes

1. **Identity:** an `id` that never changes, and `within`, the one node that holds it. The Workspace holds every node
   with no `within`, and has none itself. That one field is the whole tree.
2. **A journal:** one append-only record per node, every entry in the envelope of section 3. The Workspace's is
   `activity.jsonl`, a project's its `history.jsonl` (the names stay until the memory moves, section 7).
3. **Where it stands:** a short text that always exists for a node that has one, each line pointing at what it came
   from, and what the node above reads. Today it is the project's note, *What Mila understands*
   (`AssistantInterface.md` 5.6), in `understanding.json`.

One rule holds the tree: **a node is never placed within itself or within a node it holds**, so the tree has no loop.

## 3. The journal's envelope

Every entry has the same fields, and only `kind` and what follows it are free:

| Field | What it is |
|---|---|
| `id` | `entry-<UTC time>-<hex>`, so an entry can be pointed at |
| `time` | ISO 8601 in UTC to the millisecond |
| `by` | who wrote the entry: `app` for what the app saw; later `person`, a model's name, `node:<id>` |
| `standing` | `fact` (the app saw it), `belief` (a model concluded it), `said` (the person said it) |
| `exposed` | whether it rests on content from outside the person's own (`AssistantInterface.md` 5.6) |
| `rests_on` | what it rests on: entries (`{node, entry}`), conversations, files, pages; empty for an app's fact |
| `kind` | what kind of entry it is: free text, so a node can start writing a kind no one designed |

The fields beside these are the entry's body. Today's events keep theirs (`who`, the person or Mila whose act it was;
`project`, `from`, `conversation`, `name`, `path`, `access`), so the window's *Activity* reads them unchanged.

- **The app writes every entry it writes today with `by: app`, `standing: fact`.** A model's own entries, its findings
  and notes as beliefs with their evidence, follow as the journal grows (MilaVision 1.1, `AssistantProjects.md` 7.3).
- **A journal written before the envelope is brought to it once,** at the session's start: each line gains `by: app`,
  `standing: fact`, `exposed: false`, `rests_on: []` and an `id` made from its own text, so an event kept in two
  journals (a chat moved between projects) has one id in both. The file is rewritten as a store file is, whole or not
  at all.
- **Append-only, with one exception:** deleting a project or a chat forgets its name, folder and id in every entry that
  names it, as before (`AssistantInterface.md` 8, *Deleting is designed in*); the entry keeps its kind and time.
  Section 6's "deleting a source removes what was derived from it" outranks append-only.
- **Links between nodes are entries.** An entry in one node whose `rests_on` names an entry in another is the only
  link there is: no link tool and no `relations` field, and deleting the entry deletes the link
  (`AssistantInterface.md` 9's caution, kept). *Not built:* nothing writes such an entry yet.

## 4. The journal is the truth; `project.json` is a snapshot

A project's record (`name`, `purpose`, `instructions`, `root`, `within`, `created`, `updated`) is rebuilt by reading
its journal, so it can be deleted and rebuilt, as MilaVision 6 asks of everything derived:

- **`project.made` carries the record as made** (`record`), and every change to it carries what changed (`changes`:
  `name`, `purpose`, `instructions`, `root` or `within`). The rebuild starts from the last entry with a `record` and
  applies each later `changes` in order, `updated` being the last one's time.
- **A project made before this carries no record in its journal,** so at the session's start, where the journal does
  not rebuild the snapshot it has, the app writes a `project.recorded` entry holding the snapshot as it is: the
  journal's starting point from then on. The same check repairs a crash between the snapshot's write and the entry's.
- **A missing `project.json` is rebuilt** from the journal when the project is read, so a project survives its
  snapshot's loss.
- *Not yet journalled:* the note, whose own events say that it changed and not to what. It joins once the journal
  holds what a model writes (section 3).

## 5. The tree

- **The tree is a record, not the folders.** `within` is in the project's record; its folder stays where it is, so a
  reorganisation moves no file, and a project on a folder the person chose anywhere takes part (MilaVision 1.2).
- **The person places a project** on its page: *Within* names the Workspace or any project not held by it.
  `project.update` takes `within` (a project's id, or null for the Workspace), refused with `error` for a loop or a
  project not stored. The change is a `project.placed` entry in the project's journal, with `within` and `from_within`,
  and is undone by placing it back.
- **A deleted or undone project's nodes move to where it was** -- its own `within` -- each with a `project.placed`
  entry, so deleting a node never deletes the nodes it holds; they are only the person's to delete.
- **A `within` naming no stored project** -- left by a crash, or a hand-edited file -- is read as the Workspace.
- **Mila places nothing yet.** A `place_project` tool, asked in words as `make_project` is (`AssistantProjects.md`
  7.4), and `make_project` placing a new project within the one its session is in, wait for the tree to be used by the
  person first.
- **In the window:** a project's page names what holds it and lists the projects within it, and *All projects* says
  under each row what holds it.

### 5.1 The Workspace Explorer

*Designed 2026-12-10; built on every platform's one page the same day (section 9, phase 7), but for the dashboard. How it looks is
left to sessions in the window.* How the person finds a node in the workspace and goes to it: the Workspace Explorer
finds and selects projects, navigating the workspace graph of nodes. It shows the structure and selects within it; what a project holds stays the Project Explorer's
(`AssistantProjects.md` 4).

- **Where:** the Navigator's panel for the Workspace. The
  Navigator's Workspace icon opens it beside the strip, as a project's icon opens that project's Project Explorer. The
  panel is always that of what the strip marks, so a chat in no project, marked on the strip, has no Workspace
  Explorer beside it.
- **A tree whose levels open and close:** the Workspace as its first row, the projects beneath it by `within`, each
  opened by its arrow to show the projects it holds. A workspace is expected to be broad and shallow, four or five
  levels at most, so a tree, not columns.
- **Chats at the root, as one row**, since the Workspace's chats may be many: *Chats*
  sits under the Workspace beside its projects, with no count on it or on *Projects*, and the chats are
  listed by its selector in the pane, not in the tree. A project's chats are its Project Explorer's.
- **A click selects and the main pane shows the preview** of what is selected. *Proposed:* a project's preview is its name, purpose, state, *where it stands*, the nodes it holds and
  its latest work, as its summary page shows today. Selecting the Workspace's own row shows the Workspace's dashboard
  (below).
- **The selector lives in the pane, for chats and projects alike:** the tree shows the structure, and finding among many is the pane's. With
  *Chats* selected the pane is a selector of the Workspace's chats, with search and filters, each chat its title, the start of Mila's last reply and when. *Proposed, to be checked:* the same
  selector for projects is shown in a project's preview, and the Workspace's, over the projects it
  holds; the search matches names as `open_place` does (every word, case folded), Esc clears it, and the filters are
  by state (*Waiting on you*, *Active*, *Quiet*), and for chats by time.
- **A double click opens** the project; so does Enter, in the tree and in a selector. A
  project opened joins the Navigator's strip and its Project Explorer takes the panel; a chat opened takes the pane, as
  it does from anywhere.
- **Marks** are the window's own: the active chat's green, and on a project the badge of its state, waiting on the
  person or under way (`AssistantInterface.md` 4.1, 4.7).
- **Kept per window:** which levels are open, in the window's storage, as the Project Explorer keeps its own.
- **The keys:** the arrow keys move and Left and Right fold and open, as in the Project Explorer.

**The Workspace view becomes an overall dashboard.** What it shows is for a later session (question F); the
overview of `AssistantInterface.md` 4.3 is where it starts.

**On every platform:** the panel is page code, the same on Windows, macOS and Linux, and reads `projects.list` and
`conversations.list` as they are; nothing in it is a platform's. The window on Linux is unverified, as everywhere.

### 5.2 Mila changes the workspace as the person can

*Built 2026-12-10, first iteration:* Mila can do whatever the person can do to projects in the window, for example
*Hey Mila, create a "Health" project and move the "Running" project into it*.

- **The tools.** `make_project` takes `within`, to make a project inside another. `change_project` changes a project's name, purpose, instructions or what holds it.
  No tool moves a chat, since each has one context (`AssistantMasterSession.md` 4.2; a `move_chat` was built and retired
  2026-12-14). `rename_chat` renames any chat, or
  this one. `delete_from_workspace` deletes a project, its chats kept and its folder untouched, or a chat other than
  this one. Names are matched as `open_place` matches them (`Assistant.WorkspaceChanges`); none or several fitting
  changes nothing and says so, with counts only in a chat that has read from outside.
- **Asking.** The changes run unasked in a chat that has not read from outside, as `make_project` did, and are asked on
  their card every time in one that has. A deletion is asked every time, since it cannot be undone. Every change is in
  the journal as Mila's.
- **What stays the person's:** running a program, accepting or declining a waiting note, a project's folder and its
  access, and undoing a project Mila made, each a check on Mila or a widening of what it can reach.
- **Not yet:** new folders and moving files, which are the file tools' (`AssistantProjects.md` 6, `Lib/Src`).
- **Checked** with Gemma 4 12B FP4 through the built session (a scripted drive): the example, a
  rename and a deletion (asked), 7 of 8 checks, the eighth about a parameter since removed.

### 5.3 The conversation in the workspace

`AssistantMasterSession.md` decides it: one conversation, its chats each in one context. *Tried and dropped, 2026-12-10 to
2026-12-14:* a request that only took the person somewhere leaving no chat; one other chat *on hold*, with a line over the input
to go back to it; and a chat at home on one page alone. Each was a rule for moving between chats, and one conversation needs none.

*What stands from then:* the conversation is always in the main area, never in a side panel; a click on a project in the
Workspace Explorer shows its summary and a double click its explorer too; and work that finishes while the window is not in
front is told by the system's own notification, through Electron's `Notification` (Windows' toasts, the macOS Notification
Center, Linux's notification service), a click bringing the window up on it. *Not yet seen on any platform.*

- **Mila knows the date, time and place:** the precise location and the time zone too. *Decided 2026-12-30, not built:* the app tells the day in its own
  name, at the start and when it changes, and the model looks up the time (`AssistantWhatTheModelIsTold.md` 4). *As built,* `where_and_when` is placed after every message, so the prompt before
  it never changes: the date, the time, the computer's time zone and its offset, read through the C library, since
  `std::chrono::current_zone()` throws on Windows' British Columbia Standard Time. *Precise location: designed, not
  built.* Each platform's own service: Windows' `Windows.Devices.Geolocation`, which Windows asks the person to allow for
  desktop apps; macOS Core Location, asked for by the app bundle with a usage string; Linux GeoClue over D-Bus. Chromium's
  own route inside Electron is not one: its Windows provider is behind a flag, off by default. Open: a place's
  name from coordinates is a network lookup on every platform (Bing Maps, Apple, a GeoClue or Nominatim server), which
  sends where the person is off the computer; coordinates alone keep it on it but leave Mila to guess the town. And when
  the person is asked: at first use, or in the setup.
- **Mila names a chat as its first reply ends** (built 2026-12-22), in a question aside that never joins the
  conversation (`../../Agents/QuestionAside.md`).

## 6. What passes between nodes, and search

*Neither built nor yet designed in detail; MilaVision 1.2 has the picture.* Up, a node's *where it stands* is what the
node above reads; down, accepted lessons and what Mila knows of the person; across, what a node retrieves by search,
over one node, a node and everything it holds, or the workspace. **Every node searches every other:**
knowledge and applied intelligence are stored in every node, and everything in the workspace is available to a chat. The first step down -- a chat in a project told
the projects that hold it -- changes what Mila is told with every message, so it is measured before it is kept
(`CLAUDE.md`, *Measurement*).

**The search is one tool over the whole workspace** (*decided* 2026-12-30), by words first and by meaning later, which also lists the projects and
what holds them. `AssistantWhatTheModelIsTold.md` 5 is its design, and its section 7 names the person's actions, which are entries of these journals.

## 7. The memory's move into the `.mila` folders: not built

`AssistantProjects.md` 10.1 moves a project's records into its folder's `.mila` and its chats into a folder of the project's own
beside it, which the model may read and only Mila writes. **Its precondition is built:** `.mila` is closed to every command and
to the model's file tools (`AssistantProjects.md` 3.6, `GrantFolder::off_limits`), and the project's plan and history are kept
there already. What it still needs is the chats' folder held to read inside a root a command may change, measured on each
platform before anything is kept there, and its name (`AssistantProjects.md` 10.1). Encryption is no reason to wait, being
undecided.

The Workspace's own half -- `Chats`, and `person.json`, `activity.jsonl` and the projects' list in its `.mila` --
lies outside every project's folder, where no command or file tool is given it, so it could move first; the window's
picker does not yet refuse a project's folder that holds the Workspace, which would need to.

## 8. On every platform

The session's store and the page are the same code on Windows, macOS and Linux, with no platform mechanism in either
part. Built and tested on Windows first, then on macOS and Linux the same day (section 9's
checks). Linux's `mila-session` was not driven then, WSL's build having no GPU backend until 2026-12-14; the window on Linux is unverified, since WSL runs no desktop.

## 9. Phases

1. **The journal's envelope** on every entry the app writes, and old journals brought to it at the start. *Built on
   Windows, 2026-12-09.*
2. **The snapshot rebuilt from the journal**, with `project.recorded` for older projects. *Built on Windows,
   2026-12-09.*
3. **`within`**, placed by the person, the nodes of a deleted project moved up, shown in the window. *Built on
   Windows, 2026-12-09.*

   *Checked for phases 1 to 3* (`0.21.0-dev+186`, Windows): `AssistantSessionTests` (`Journal`, `ProjectPlacement`,
   the record's rebuild in `ProjectStore`), the page's tests against the mock, and the built `mila-session` driven in a
   workspace of its own through making, placing, a refused loop, a deletion that moves a project up, an older
   project's journal started, and a lost `project.json` rebuilt (24 checks). Every target built in
   `x64-claude-verify`, and the full suite ran: `MilaTests` 2,652 passed and the four failures already in `BACKLOG.md`
   (the Gemma 4 12B drafter's greedy check and the 26B-A4B test weights' stub), `AgentsHtmlTextTests` 10,
   `ChatRichTextTests` 33, `AssistantSessionTests` 212. Not `x64-profile`. Looked at in the window.
   *macOS and Linux, 2026-12-09:* every target built on the Mac and in WSL (WSL's build without a GPU backend);
   `AssistantSessionTests` 209 on the Mac with one skipped (the keychain, out of reach over SSH) and 204 in WSL with
   five skipped (no libsecret, no zsh there); the page's 230 and the window's 12 tests on both; the same 24 checks
   through the built `mila-session` on the Mac.
4. **The memory into the `.mila` folders** (section 7). *Not built.*
5. **Search at three scopes** over the journals, by words.
6. **A node above reads the nodes it holds,** the supervisor as the Workspace's agent (MilaVision 9.3), and the first
   step down, measured.
7. **The Workspace Explorer** (section 5.1): the panel, its tree with *Chats* at the root, the preview and the
   selectors in the pane, and the hand-off to the Project Explorer. The dashboard follows once question F is answered.

   *First iteration, 2026-12-10, for review:* page code
   only, the same on every platform (`views/workspace-explorer.js`, the `preview` place, `renderProjectPreview`). The
   tree is *Workspace*, then *Projects* -- a row of its own whose selector is the existing *All projects* place, its
   projects beneath it by `within`, siblings by name -- then *Chats*, whose selector is the existing *Chats* place. A
   click on a project previews it (where it sits, purpose, state, figures, *What Mila understands* and *Next* read-only,
   the projects within it, its five latest sessions, *Open project*); a double click or Enter, in the tree or in the
   projects' selector, opens it. The Navigator's Workspace icon opens the panel and, on the Workspace already, folds it.
   The panel is the one of what the Navigator marks: the Workspace Explorer while the Workspace is, and not while a
   chat in no project is (the review the same day: a chat opened from the *Chats* selector was marked on the strip
   with the Workspace Explorer still beside it). Checked: the page's 238 tests, 8 of them new; seen in the
   window over the mock's projects scenario, the chat fix not yet.

   *Review in the window, the same day, on a real workspace:* no counts on *Projects*, *Chats* or *Sessions*;
   the Project Explorer gains *Projects*, the projects a project holds, first under it; its folder row reads *Files*;
   the path is the full one, *Workspace / Creatures / Whales*, with no *Projects* step; a project's page shows Mila's
   note as plain lines under its purpose with no heading, the section *Parent* (the person's word; not *Parent project*,
   since a top-level project's parent is the Workspace), and no line explaining the page -- an explanation is behind a
   small circle with an italic *i* in Mila blue (`helpMark`); headings in title case (*At a Glance*, *Recent Projects*,
   *Recent Chats*); a reload of the page returns to the place it was on.
8. **Mila changes the workspace** (section 5.2). *First iteration built on Windows,
   2026-12-10; the page is the same code on every platform, and the session's change is platform-free, but neither has
   been built or run on the Mac or in WSL yet.*

## 10. Schema

- **`projects.list`** items carry `within` (an id, or null).
- **`project.update`** takes `within` (an id, or null), one change a message as before.
- **Events** gain the envelope's fields (section 3) and the kinds `project.placed` (`project`, `name`, `within`,
  `from_within`, `changes`) and `project.recorded` (`project`, `record`), the second never shown in *Activity*.
  `project.made` gains `record`; `project.renamed`, `project.purpose`, `project.instructions` and
  `project.folder_added` gain `changes`.

## 11. Questions

Open:

- **A. The memory's move** (section 7): the projects' half and the Workspace's together, or the Workspace's first.
- ~~**B. Mila placing projects.**~~ *Answered*: Mila can do whatever the person can do to projects
  in the window, as in *Hey Mila, create a "Health" project and move the "Running" project into it*. The
  tools that do it, and which of the window's actions stay the person's alone, are being proposed. Whether Mila
  proposes a structure unasked, as the supervisor might, is still open.
- **C. Deleting a node with nodes in it:** they move up to where it was (as built); or the person is asked, as for its
  sessions.
- ~~**D. Reading across.**~~ *Answered*: every node searches every other, a chat and a project's
  sessions alike (section 6).
- **E. The Workspace Explorer's order:** sibling projects by name, so a node keeps its place in the tree, or by latest
  work; and whether *All projects* and *Chats* stay as places once the tree and the pane's selectors exist (section 5.1).
- **F. The dashboard:** what the Workspace view shows once finding and selecting are the explorer's (section 5.1). For
  a later session (2026-12-10).

## 12. Relationship to other specs

- `../../Direction/MilaVision.md` 1.2 and 14 question 11 -- the picture this designs a first part of.
- `AssistantProjects.md` -- the project as a container, its folder, history and 10.1's layout; its 7.3 classes are the
  journal's kinds to come.
- `AssistantInterface.md` 8 and 9 -- the events this journal grows from, deleting, and links held back.
- `AssistantStoreProtection.md` -- sealing, undecided.
- `AssistantProjectApps.md` -- a project node's app and its connectors; the Workspace's dashboard (question F) may
  later take the same form.
