# Mila Assistant's Workspace as Nodes: What a Node Fixes, Its Journal, and the Tree

How the Workspace and its projects become nodes, as `../Direction/MilaVision.md` 1.2 pictures them: what every node
fixes, what it holds as content it may change, the journal every node keeps, and the tree the nodes form.

**Status:** design, round 1 (2026-12-09), answering MilaVision 14 question 11. Todd took Claude's proposal of that day
as the start ("I think that is a good start. Let's see where it takes us!") and asked for it built on Windows first
("Just build for win first"). Everything below is *proposed* in MilaVision's sense unless it quotes Todd, and is
expected to move as it is built and used (MilaVision 1.2, *How we get there*). Section 9 lists what is built.
Section 5.1, the Workspace Explorer, was designed with Todd on 2026-12-10.

---

## 1. The idea

Todd, 2026-12-09: "The Workspace is the root node. A "project" is an intelligent node. Each project is a container
with general information, knowledge, connectors to datasources, etc." And: "I don't want constraining structure ...
From an engineering/implementation view we need some structure but the vision should be structure that is free to
change based on the structure itself."

So the engineering fixes the smallest envelope any structure needs, and everything inside it is content the structure
holds about itself and changes. *Node* is a word for the specs; the person sees *project* and *the Workspace*.

**Chats are nodes too** (Todd, 2026-12-09): "the workspace is a graph of projects AND non-project chats ( only a chat
that lives in a project is a session ( chat session )". The Workspace holds any number of chats at its top level; a
chat belongs to no project, and one promoted into a project becomes one of its sessions (`AssistantProjects.md` 10.1).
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

*Designed 2026-12-10 with Todd; not built.* How the person finds a node in the workspace and goes to it (Todd: "The
workspace explorer is a project finder/selector. It helps the user navigate the workspace graph of intelligence
nodes"). It shows the structure and selects within it; what a project holds stays the Project Explorer's
(`AssistantProjects.md` 4).

- **Where:** the Navigator's panel for the Workspace (Todd: "There is now a Workspace Explorer in the navigator"). The
  Navigator's Workspace icon opens it beside the strip, as a project's icon opens that project's Project Explorer. The
  panel is always that of what the strip marks, so a chat in no project, marked on the strip, has no Workspace
  Explorer beside it.
- **A tree whose levels open and close:** the Workspace as its first row, the projects beneath it by `within`, each
  opened by its arrow to show the projects it holds. A workspace is expected to be broad and shallow (Todd: "Depth is
  likely 4 or 5 at most"), so a tree, not columns.
- **Chats at the root, as one row** (Todd: "chats not in a project are at the root of the workspace. They should show,
  but there could be quite a few!"; then "the workspace explorer has a Chats and the selector lives in the preview
  content area"): *Chats* sits under the Workspace beside its projects, with no count on it or on *Projects* (Todd's
  review the same day: "The numbers for projects and chats in the Workspace Explorer need to go"), and the chats are
  listed by its selector in the pane, not in the tree. A project's sessions are not in this tree; they are its Project
  Explorer's.
- **A click selects and the main pane shows the preview** of what is selected (Todd: "The main content view would show
  the preview"). *Proposed:* a project's preview is its name, purpose, state, *where it stands*, the nodes it holds and
  its latest work, as its summary page shows today. Selecting the Workspace's own row shows the Workspace's dashboard
  (below).
- **The selector lives in the pane, for chats and projects alike** (Todd: "the selector lives in the preview content
  area. This is the same for projects too"): the tree shows the structure, and finding among many is the pane's. With
  *Chats* selected the pane is a selector of the Workspace's chats, with search and filters (Todd: "There should be
  filters and search"), each chat its title, the start of Mila's last reply and when. *Proposed, to be checked with
  Todd:* the same selector for projects is shown in a project's preview, and the Workspace's, over the projects it
  holds; the search matches names as `open_place` does (every word, case folded), Esc clears it, and the filters are
  by state (*Waiting on you*, *Active*, *Quiet*), and for chats by time.
- **A double click opens** (Todd: "Double click opens the project"); so does Enter, in the tree and in a selector. A
  project opened joins the Navigator's strip and its Project Explorer takes the panel; a chat opened takes the pane, as
  it does from anywhere.
- **Marks** are the window's own: the active chat's green, and on a project the badge of its state, waiting on the
  person or under way (`AssistantInterface.md` 4.1, 4.7).
- **Kept per window:** which levels are open, in the window's storage, as the Project Explorer keeps its own.
- **The keys:** the arrow keys move and Left and Right fold and open, as in the Project Explorer.

**The Workspace view becomes a dashboard** (Todd: "I feel the current workspace view becomes an overall dashboard.
We'll need to work on this a bit"). What it shows is a discussion for a later session with Todd (question F); the
overview of `AssistantInterface.md` 4.3 is where it starts.

**On every platform:** the panel is page code, the same on Windows, macOS and Linux, and reads `projects.list` and
`conversations.list` as they are; nothing in it is a platform's. The window on Linux is unverified, as everywhere.

### 5.2 Mila changes the workspace as the person can

*Built 2026-12-10, first iteration* (Todd: "Mila must be able to do whatever manual project can be done in the UI. For
example: Hey Mila, create a "Health" project and move the "Running" project into it"; then "Let's just implement this").

- **The tools.** `make_project` gains `within` and `move_this_chat` (required: false makes a project to hold other work
  and leaves this chat where it is). `change_project` changes a project's name, purpose, instructions or what holds it.
  `move_chat` moves any chat, or this one, into a project or out of every project. `rename_chat` renames any chat, or
  this one. `delete_from_workspace` deletes a project, its chats kept and its folder untouched, or a chat other than
  this one. Names are matched as `open_place` matches them (`Assistant.WorkspaceChanges`); none or several fitting
  changes nothing and says so, with counts only in a chat that has read from outside.
- **Asking.** The changes run unasked in a chat that has not read from outside, as `make_project` did, and are asked on
  their card every time in one that has. A deletion is asked every time, since it cannot be undone. Every change is in
  the journal as Mila's.
- **What stays the person's:** running a program, accepting or declining a waiting note, a project's folder and its
  access, and undoing a project Mila made, each a check on Mila or a widening of what it can reach.
- **Not yet:** `make_project` is not offered in a project's sessions (its passage is a chat's); new folders and moving
  files are the file tools' (`AssistantProjects.md` 6, `Lib/Src`).
- **Checked** with Gemma 4 12B FP4 through the built session (`D:\Claude\workspace-tools\drive.py`): the example, a
  rename and a deletion (asked), this chat moved and renamed, 7 of 8 checks. The eighth: the model left
  `move_this_chat` out and this chat went into Health, so the parameter became required; not yet run again, since the
  run made its projects' folders in the person's own `Documents\Mila` (filed in `Issues/Untriaged.md`).

### 5.3 A request and a chat, and one conversation in the main area

**Superseded 2026-12-14 by `AssistantMasterSession.md`** (Todd: one master chat, the person's single point of
communication, and project work done by agents in project sessions). Its chats -- a request against a chat, the held
chat and its line, `chat_on_hold`, a conversation's home, naming a chat -- go; what stands is listed in that spec's
section 12. The text below is the record of what was built.

*Built 2026-12-10, first iteration, from Todd's review in the window* ("There now appears to the user that there are 2
chats going on"; "Mila can be navigated by an interaction from the Workspace by using the Chat box. It always creates a
"Chat""; then "Yes, that sounds right. Let's build it and see").

- **A request leaves no chat.** A conversation whose one exchange so far only took the person somewhere or changed the
  workspace -- every call `open_place`, `change_project`, `move_chat` or `rename_chat` of another chat,
  `delete_from_workspace`, or `make_project` with `move_this_chat` false; `name_chat` ignored -- is removed from the store
  when its turn ends (`SessionProcess::turnWasRequest`). What it changed is in Activity. A reply makes it a chat, stored
  whole. Filing or naming this conversation itself, or a project made for its work, keeps it.
- **One input, written to the conversation shown, and the conversation always in the main area** (*decided*, Todd,
  2026-12-12: "The conversation always occurs within the main content area. The chat view becomes active"; "No side
  panels except for properties, etc. Not the chat"). With an exchange to show, the main area shows the conversation in
  the place's stead: its head, naming the conversation (*Mila* until it is a kept, named chat) and where it lives,
  *Workspace* or its project, with *New conversation*, which gives the area back to the place (*Open as a whole chat*
  went the same day: "the diagonal arrow. There is no purpose to it"); then its transcript, and the input beneath. With none, the place has the area and the input is at its foot. A
  project's app shares the area: the app above and the conversation below, over the input (Todd: "the "App" view and
  mila input box may have to be in a top and bottom pane in the main content area"). A chat opened whole is the same
  view with its own head. *Built first 2026-12-10 as a right dock-site view*, which read Todd's "No RHS sidebar in this
  context please claude. It is clutter" too narrowly, as the empty case alone; replaced the day it was seen again.
- **A conversation is at home where it began, and going somewhere is not a switch** (*decided*, Todd, 2026-12-13:
  opening a project "is not a conversation switch to a new project context. If a chat is in progress using the chat
  input control would switch context"; "One held chat, and yes, home is where it began"). The home is the Workspace or
  one project; a project's app is its project's page. The main area shows the conversation on its home's page, or where
  Mila took the person from it (5.2) while it runs or once it is a chat; anywhere else the place shows. *Replaces* "a kept
  chat goes on from any place" (2026-12-10), which carried a project's chat onto the Workspace once the conversation
  filled the main area.
- **Where a message goes** (`barMode`): on with the conversation where it is at home, the Workspace's other pages
  included, which takes the person to its page (`pageForMessage`); anywhere else a new conversation begins there, and the
  one before is on hold. A request left behind is not continued, so after *Open the Whales project* the next message on
  Whales begins a session there; *New conversation* begins one where the person is.
- **One held chat, kept by the session** (`holdConversation`). The session's previous conversation, when it is a kept
  chat, is held as the next opens; a request or the setup's ended chat never displaces it, and coming back to the held
  chat takes it off hold. It is kept in the settings (`held_conversation`), so a relaunch still has it, and sent in
  `session.state`. One line over the input names the other chat -- the conversation while the person is away from it,
  else the held one -- with where it is at home and its state in a word: *Working*, *Needs you* (a card unanswered, a
  reply cut short, a plan stopped, a setup unfinished) or *Replied*. A click takes it up at its home and the two swap.
  While a reply runs one conversation is the session's, so the input elsewhere is Stop, and another chat clicked is only
  shown.
- **A reply that ends away is told** (Todd, 2026-12-13: "The chat control will need to gain state and event
  notification. A non-idle chat that has been moved away from can finish and the user may want to switch back"). The
  line says *Replied* and lights once in the mark's teal until the person goes back; with the window not in front the
  system tells them too, through Electron's `Notification` (Windows' toasts, the macOS Notification Center, Linux's
  notification service), and a click brings the window up on the chat. Not yet seen on any platform: the drive had no
  way to look at the system's notifications, and Linux's is unverified as the window is there.
- **Mila knows of every switch and says what it means** (Todd, the same day: "Mila should always know and inform about
  context switches and their effect"). The first message after a switch is followed by `chat_on_hold`, placed by the
  session as a project's notes are: the chat set aside to start this one, or that the person came back to this one,
  which was read again from its start, so the reply took longer to begin. The prompt has Mila begin that reply with one
  sentence on what the switch means. The model may call the tool itself; it says what is on hold. Seen on Gemma 4 12B
  Q4_0, one run each: "The chat "Small Sunny Garden" in the project "Garden plans" is now on hold and you can return to
  it at any time"; coming back, "The previous chat is on hold and ready for you whenever you need it". Mila checking
  with the person before a switch is not built: the session holds no fact that Mila asked them something, so the line's
  *Needs you* stands for it.
- **Nothing opens a project** (Todd, 2026-12-13: "There is no project opening"). A click in the Workspace Explorer
  shows its summary, with no *Open project*; a double click shows its explorer too. Writing on either begins a chat in
  that project, and its chat shows on either.
- **A chat is a chat** (Todd, the same day: "I've re-thought the naming of project chats as sessions. This is confusing
  to the user. A chat is a chat is a chat"). Every word the person or Mila reads says chat: the Project Explorer's
  *Chats*, the project's figures and lists, *New chat* for an unnamed one in a project too (a chat stored as *New
  session* shows as one), the prompt. The project's `Sessions` folder on disk keeps its name; renaming it would move
  files the person has, and is a separate change. AssistantProjects.md 7.1's "sessions" is the code's word only.
- **The active chat is marked** (Todd, the same day: "There must be an active chat indication. Let's go with a teal chat
  icon with the chat name in the active style"): the chat the session holds, in the Project Explorer and every chat list,
  has a teal chat icon and its name in the text's colour at weight 600.
- **The person names a chat where they see it:** a double click on its title, in the conversation's head or a whole
  chat's, or F2 and *Rename* on its row in the Project Explorer, as well as the Chats list's menu.
- **Mila knows the date, time and place** (Todd, the same day: "Mila does not know the date and time or it's location.
  It must"; "Precise location"; "Timezone needed"). `where_and_when` is placed after every message, so the prompt before
  it never changes: the date, the time, the computer's time zone and its offset, read through the C library, since
  `std::chrono::current_zone()` throws on Windows' British Columbia Standard Time. *Precise location: designed, not
  built.* Each platform's own service: Windows' `Windows.Devices.Geolocation`, which Windows asks the person to allow for
  desktop apps; macOS Core Location, asked for by the app bundle with a usage string; Linux GeoClue over D-Bus. Chromium's
  own route inside Electron is not one: its Windows provider is behind a flag, off by default. Open, Todd's: a place's
  name from coordinates is a network lookup on every platform (Bing Maps, Apple, a GeoClue or Nominatim server), which
  sends where the person is off the computer; coordinates alone keep it on it but leave Mila to guess the town. And when
  the person is asked: at first use, or in the setup.
- **Open:** a kept chat Mila did not name in its first reply. Asking the model for a name outside the conversation would
  replace what the model holds of it, and the conversation would be read again in full at the next turn; naming in one
  extra round, dropped afterwards, needs an agent change in `Lib/Src` (Todd's to direct). Todd: "An "un-named" chat must
  be named given the first user interaction." Seen in the window by Todd as far as the panel; a request run in the window
  not yet seen. *Decided 2026-12-12* (Todd, choosing B after the first project-app runs, where Gemma 4 26B-A4B named
  none of four chats): Mila names an unnamed chat in one extra model round when its first reply ends, which keeps "only
  Mila or the person names a chat"; the agent change is designed before it is built. *Designed 2026-12-13*, for Todd's
  review: a question aside after the first reply, which shares the conversation's cache and never joins it
  (`../Agents/QuestionAside.md`); asking outside the conversation no longer means reading it again. **Decided the same
  evening** (Todd): "The first thing that Mila MUST do is name the chat upon receipt of the first message that the user
  starts the chat with"; taken up at the start of the next session. What is built until then asks after an unnamed
  first reply, and is to be replaced (QuestionAside.md, *Status*).

## 6. What passes between nodes, and search

*Neither built nor yet designed in detail; MilaVision 1.2 has the picture.* Up, a node's *where it stands* is what the
node above reads; down, accepted lessons and what Mila knows of the person; across, what a node retrieves by search,
over one node, a node and everything it holds, or the workspace. **Every node searches every other** (Todd,
2026-12-09: "Knowledge, applied intelligence is stored in every node. Each node should be able to search every other
node"; earlier, "Everything in the workspace should be avail to a chat"). The first step down -- a session in a project told
the projects that hold it -- changes what every session's prompt says, so it is measured before it is kept
(`CLAUDE.md`, *Measurement*).

## 7. The memory's move into the `.mila` folders: waiting on its precondition

`AssistantProjects.md` 10.1 moves a project's records into its folder's `.mila` and its sessions into the folder's
`Sessions` beside it, which the model may read and only Mila writes (corrected 2026-12-09). **It is not built here,
because its precondition is not built:** 3.6 there closes `.mila` to every command and to the model's file tools, and
neither is closed yet -- the file tools are `Mila::Agents`' (`Lib/Src`), and the deny for commands is that
section's phase 2. Moved now, a person's sessions would lie where a model's command could change or delete them,
and Mila's records where it could read them. Its
tie to sealing (`AssistantStoreProtection.md`) is no longer a reason to wait: sealing is the person's choice (Todd,
2026-12-06), so a workspace without it is an ordinary one, and Todd set encryption aside on 2026-12-09.

*What closing it takes* (read 2026-12-09, *proposed*): every path a file tool takes is opened through the grant
(`Lib/Src/Agents/ProvidedTools/FileTools.ixx`, `ToolCalling.md` 3.4), and today the only name it keeps from the model
is `.git`, and only in a walk. A grant that refuses names the application gives it -- Mila Assistant giving `.mila` --
closes `.mila` to every file tool in one place without the library knowing what the folder is for, and the same
grant holding `Sessions` to read keeps the model's file tools from writing a session; the commands' deny of `.mila` and
read-only `Sessions` are the container's (`AssistantProjects.md` 3.6, 10.1), measured on each platform through
`Agents.MxcProgramContainer` before anything is kept there. Both are `Lib/Src` changes, and so Todd's to direct.

The Workspace's own half -- `Chats`, and `person.json`, `activity.jsonl` and the projects' list in its `.mila` --
lies outside every project's folder, where no command or file tool is given it, so it could move first; the window's
picker does not yet refuse a project's folder that holds the Workspace, which would need to.

## 8. On every platform

The session's store and the page are the same code on Windows, macOS and Linux, with no platform mechanism in either
part. Built and tested on Windows first (Todd, 2026-12-09), then on macOS and Linux the same day (section 9's
checks). Linux's `mila-session` is not built in WSL, whose build has no GPU backend, so the session was driven on the
Mac and Windows; the window on Linux is unverified, since WSL runs no desktop.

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
   `ChatRichTextTests` 33, `AssistantSessionTests` 212. Not Todd's `x64-profile`. Looked at in the window by Todd.
   *macOS and Linux, 2026-12-09:* every target built on the Mac and in WSL (WSL's build without a GPU backend);
   `AssistantSessionTests` 209 on the Mac with one skipped (the keychain, out of reach over SSH) and 204 in WSL with
   five skipped (no libsecret, no zsh there); the page's 230 and the window's 12 tests on both; the same 24 checks
   through the built `mila-session` on the Mac.
4. **The memory into the `.mila` folders** (section 7), once 3.6's deny is built.
5. **Search at three scopes** over the journals, by words.
6. **A node above reads the nodes it holds,** the supervisor as the Workspace's agent (MilaVision 9.3), and the first
   step down, measured.
7. **The Workspace Explorer** (section 5.1): the panel, its tree with *Chats* at the root, the preview and the
   selectors in the pane, and the hand-off to the Project Explorer. The dashboard follows once question F is answered.

   *First iteration, 2026-12-10, for review* (Todd: "Let's get a first iteration in front of us for review"): page code
   only, the same on every platform (`views/workspace-explorer.js`, the `preview` place, `renderProjectPreview`). The
   tree is *Workspace*, then *Projects* -- a row of its own whose selector is the existing *All projects* place, its
   projects beneath it by `within`, siblings by name -- then *Chats*, whose selector is the existing *Chats* place. A
   click on a project previews it (where it sits, purpose, state, figures, *What Mila understands* and *Next* read-only,
   the projects within it, its five latest sessions, *Open project*); a double click or Enter, in the tree or in the
   projects' selector, opens it. The Navigator's Workspace icon opens the panel and, on the Workspace already, folds it.
   The panel is the one of what the Navigator marks: the Workspace Explorer while the Workspace is, and not while a
   chat in no project is (Todd's review the same day: a chat opened from the *Chats* selector was marked on the strip
   with the Workspace Explorer still beside it). Checked: the page's 238 tests, 8 of them new; seen by Todd in the
   window over the mock's projects scenario, the chat fix not yet.

   *Review in the window, the same day (Todd, on his own workspace):* no counts on *Projects*, *Chats* or *Sessions*;
   the Project Explorer gains *Projects*, the projects a project holds, first under it; its folder row reads *Files*;
   the path is the full one, *Workspace / Creatures / Whales*, with no *Projects* step; a project's page shows Mila's
   note as plain lines under its purpose with no heading, the section *Parent* (the person's word; not *Parent project*,
   since a top-level project's parent is the Workspace), and no line explaining the page -- an explanation is behind a
   small circle with an italic *i* in Mila blue (`helpMark`); headings in title case (*At a Glance*, *Recent Projects*,
   *Recent Chats*); a reload of the page returns to the place it was on.
8. **Mila changes the workspace, and a request is not a chat** (sections 5.2, 5.3). *First iteration built on Windows,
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

Open, each for Todd:

- **A. The memory's move** (section 7): build 3.6's deny first -- the file tools' refusal of `.mila` in `Mila::Agents`
  and the commands' deny -- then the move; or move the Workspace's half first.
- ~~**B. Mila placing projects.**~~ *Answered* (Todd, 2026-12-10): "Mila must be able to do whatever manual project
  can be done in the UI. For example: Hey Mila, create a "Health" project and move the "Running" project into it." The
  tools that do it, and which of the window's actions stay the person's alone, are being proposed. Whether Mila
  proposes a structure unasked, as the supervisor might, is still open.
- **C. Deleting a node with nodes in it:** they move up to where it was (as built); or the person is asked, as for its
  sessions.
- ~~**D. Reading across.**~~ *Answered* (Todd, 2026-12-09): every node searches every other, a chat and a project's
  sessions alike (section 6).
- **E. The Workspace Explorer's order:** sibling projects by name, so a node keeps its place in the tree, or by latest
  work; and whether *All projects* and *Chats* stay as places once the tree and the pane's selectors exist (section 5.1).
- **F. The dashboard:** what the Workspace view shows once finding and selecting are the explorer's (section 5.1). For
  a later session with Todd (2026-12-10).

## 12. Relationship to other specs

- `../Direction/MilaVision.md` 1.2 and 14 question 11 -- the picture this designs a first part of.
- `AssistantProjects.md` -- the project as a container, its folder, history and 10.1's layout; its 7.3 classes are the
  journal's kinds to come.
- `AssistantInterface.md` 8 and 9 -- the events this journal grows from, deleting, and links held back.
- `AssistantStoreProtection.md` -- sealing, set aside.
- `AssistantProjectApps.md` -- a project node's app and its connectors; the Workspace's dashboard (question F) may
  later take the same form.
