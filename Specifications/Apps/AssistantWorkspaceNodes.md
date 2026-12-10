# Mila Assistant's Workspace as Nodes: What a Node Fixes, Its Journal, and the Tree

How the Workspace and its projects become nodes, as `../Direction/MilaVision.md` 1.2 pictures them: what every node
fixes, what it holds as content it may change, the journal every node keeps, and the tree the nodes form.

**Status:** design, round 1 (2026-12-09), answering MilaVision 14 question 11. Todd took Claude's proposal of that day
as the start ("I think that is a good start. Let's see where it takes us!") and asked for it built on Windows first
("Just build for win first"). Everything below is *proposed* in MilaVision's sense unless it quotes Todd, and is
expected to move as it is built and used (MilaVision 1.2, *How we get there*). Section 9 lists what is built.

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
- **B. Mila placing projects:** when a `place_project` tool and `make_project`'s `within` come, and whether Mila
  proposes a structure unasked, as the supervisor might.
- **C. Deleting a node with nodes in it:** they move up to where it was (as built); or the person is asked, as for its
  sessions.
- ~~**D. Reading across.**~~ *Answered* (Todd, 2026-12-09): every node searches every other, a chat and a project's
  sessions alike (section 6).

## 12. Relationship to other specs

- `../Direction/MilaVision.md` 1.2 and 14 question 11 -- the picture this designs a first part of.
- `AssistantProjects.md` -- the project as a container, its folder, history and 10.1's layout; its 7.3 classes are the
  journal's kinds to come.
- `AssistantInterface.md` 8 and 9 -- the events this journal grows from, deleting, and links held back.
- `AssistantStoreProtection.md` -- sealing, set aside.
