# Mila Assistant Interface

How a person works with Mila Assistant: what they see when it opens, where their work lives, how they move through it
by talking to Mila, how what Mila did to make something stays in view, and what what Mila reads may cause.

**Status** (2026-12-27): phases 1 to 8, T1 and T2 are built, and this document is their design. Three later designs have
taken over parts of it, and decide where they and it disagree:

| Part | Decided in |
|---|---|
| Chats, focus, a chat's end, plans across chats, workers | `AssistantMasterSession.md` (from 2026-12-14) |
| A project's folder, its history and the Project Explorer | `AssistantProjects.md` (from 2026-11-28) |
| The Workspace as a tree, its journal, and Mila changing it | `AssistantWorkspaceNodes.md` (from 2026-12-09) |

What stays this document's: the principles (section 1), going somewhere and finding things by asking (5.2), a project
decided in words (5.4), what content may cause (5.6), what leaves the computer (5.7), and the records Mila keeps (8, 10).

**Section 4 describes the window as built, and is left to sessions in the window itself** (`Apps/Assistant/CLAUDE.md`):
its look, layout and words are changed there, and this section is brought up to date from the result. The prototype beside
this document, `AssistantInterface.prototype.html`, is of the first rounds and no longer a reference.

How it was designed, what each phase was checked with and what was measured is in `AssistantInterface.Journal.md`.

---

## 1. The idea

**Mila is not a project management application with AI capabilities. It is an environment for interacting with
intelligence, where structure emerges from the interaction** (decided). The central principle: the
person brings intent, and intelligence helps develop that intent into understanding, structure, processes and
creations. Nobody has to know whether something is a project, a research task, an experiment or a document before
starting. A person may begin with something as vague as *I've been thinking about how autonomous agents manage their
own reasoning loops*; Mila explores with them, and as the discussion develops it may recognize a research subject, the
questions around it, a need to look at existing approaches, an experiment worth running, and the findings and
creations that come out of it. The structure emerges because the work demands it.

**Intelligence-centric, with projects as the structure** (decided). The person interacts with Mila
naturally, without deciding where something belongs; Mila helps recognize emerging objectives, establish relationships,
create projects and organize the resulting work. Nobody manages their workspace before they can use the intelligence:
it evolves from their interactions. This is also the original intent of Mila::AI, now `Mila::Agents`.

**One workspace for each person** (decided "for now"; section 11, question C).

**General purpose: no activity cards** (decided): Mila Assistant is general purpose and works with the person to do
the work, and projects take on structure as they evolve.
Every chat has every tool, and what a tool may reach is a project's (section 5.5; section 11, question B).

**Not model-centric** (decided). The person does not much care about the model. It is there and
observable, never the subject of a screen: the workspace and its projects are what the person cares about. This
carries `MilaAssistant.md` 1's "the person chooses the work; Mila chooses the intelligence" into the layout: the model
is a quiet fact at the foot of the sidebar.

**The workspace is the top level; projects are its containers; a chat needs neither**. A chat is the
stretch of the person's one conversation with Mila. A person who only ever talks has a workspace of chats, and nothing
asks them to make a project.

**Projects are one part of what Mila is for** (`../../Direction/MilaVision.md` section 1, decided). Someone may ask Mila to
find an invoice, explain a document or plan a holiday, and most of that should never become a project. So the phases
below are ordered by what a person's digital life needs, and a project is one place work can gather. Whether *Your
Workspace* and *Workspace owner* are the right words is the vision's question 6; nothing here depends on them.

Seven rules follow, and every section below is held to them:

1. **Start anywhere.** The Mila bar at the foot of every screen takes anything, and a chat begins in no project.
2. **Structure grows out of the work.** A project is made when the work needs one.
3. **The person decides their structure.** Mila suggests a project and makes it on their yes (5.4). Every change is in the workspace's activity, and can be undone.
4. **What was made keeps how it was made.** A file Mila wrote answers what it was for, which chat and plan step made
   it, which model, what Mila read first, every write since, and whether it changed on disk after.
5. **The page shows records; it holds none.** Every view is drawn from what the session stores, so another window, or
   Chat, could show the same work.
6. **What Mila reads cannot steer what Mila does** (section 5.6). A page, a file or a message informs the
   work. Only the person's words and the app's prompts set its course, and ordinary code holds that line.
7. **Nothing leaves this computer unless the person approved that thing** (the vision's local promise; section 5.7). The person sees what is going and where, and can see afterwards what went.

## 2. Where it stands today

- **One conversation, in chats.** Mila has one prompt and the same tools wherever the person is (`AssistantMasterSession.md`
  4). Each chat belongs to the Workspace or to one project, and an earlier one is opened to be read.
- **Going somewhere and finding things by asking** (5.2): `open_place` and `search_chats`.
- **Projects** are made, changed, renamed and deleted by the person or by Mila when asked (6; `AssistantWorkspaceNodes.md`
  5.2). Work with files or commands is a project's, in its own folder (5.5).
- **What Mila understands of a project** is a note Mila keeps and the person can edit (5.6, 8). **A project's plan** is one,
  worked on by any of its chats (7).
- **What was made** is read from the calls that wrote it (4.9, 8).
- **What Mila may cause and what leaves** are held by code (5.6, 5.7), and listed where the person can take them back (4.12).
- **Not built:** findings (9), and a run worked through again (7).

## 3. The concepts

| Concept | The person's word | What it is | Whose |
|---|---|---|---|
| Workspace | *Workspace* | Everything the person has with Mila: projects, chats, activity | The app's store |
| Project | *Project* | A lasting body of work: name, purpose, instructions, folders, its chats and all below | The app's store |
| Chat | *Chat* | A stretch of the person's one conversation with Mila. In one project, or in the Workspace | The app's store |
| Plan | *Plan* | The steps of a project's work, one plan a project | The project's `.mila` (section 7) |
| Created | *Created* | A file Mila wrote, with where it came from | The app's store, from the calls' records |
| Finding | *Finding* | Something learned, with the sources it rests on. Not built (section 9) | The app's store |
| Event | *Activity* | One thing that happened: never edited, and reduced when what it names is deleted (section 8) | The app's store |
| Understanding | *What Mila understands* | A project's summary, its open questions and its next step, in Mila's words, with what they were drawn from | The app's store, written by Mila (section 6) |
| Source | *What Mila can reach* (working name, section 4.12) | A folder, and later a calendar or a mailbox, with how far Mila may go in it | The app's store |

Three words, chosen against the repository's vocabulary:

- **Workspace, in the window.** It is the word for the top level. In the library *workspace* names scratch
  buffers, and `../../Agents/AgentTasks.md` decision 5 kept it out of the task's names for that reason; that rule is about
  identifiers in `Lib/Src`. The app's own code says `Workspace` only where it means this, and never beside the
  library's.
- **Chat, in the window; conversation in the code and the schema.** The messages stay `conversation.*`.
- **Made, not artifact.** *Artifact* keeps its build sense (CLAUDE.md). The spec's own noun is *creation*.

**What is the library's and what is the app's.** Grouping work, keeping projects, creations and findings, and showing
them is the app's: retrieval stores are an application's concern (`../../Direction/Direction.md` 6.4), and an app adds no capability
to the library (CLAUDE.md). Giving a chat its project's instructions, which the person wrote, is the app writing a system
prompt (`Session::withSystemPrompt`). What Mila wrote or read reaches a chat as data (section 5.6). Kept as the model's
own state, memory would be `Direction.md` 6.4's, and the library's. The mark of section 5.6 and the gate's use of it are in
`Mila::Agents`, so a developer can build the same thing; the store and any connector are the app's (question F).

## 4. The window

*As built, and left to sessions in the window (see the head of this document). Where a passage here speaks of a chat being
active, resumed or on hold, `AssistantMasterSession.md` 5 and 7 have replaced it.*

```
+------------------------+-------------------------------------------------------------+
| (/) Search       Cmd K | [::] Workspace / Projects / Calculator app (example)    (o) |
|------------------------+-------------------------------------------------------------+
| [::] Workspace         |                                                             |
| [ ] Projects         5 |   the workspace overview, all projects, a project,          |
| ( ) Chats           13 |   all chats, a chat, or activity                            |
| /\/ Activity           |                                                             |
|------------------------|   +-----------------------------------------------------+   |
| Project        ...  [] |   | the conversation, risen while you talk              |   |
| v Calculator app       |   +-----------------------------------------------------+   |
|   . main.cpp           +-------------------------------------------------------------+
| v Chats              2 |   | [M] Ask Mila: open a project, ...                (^) |   |
+------------------------+-------------------------------------------------------------+
```

*Redrawn 2026-11-30 (walk 20):* the sidebar is Search and the four places; in a project the Project Explorer
sits beneath it; the bar has its own strip at the foot of the pane, as wide as the column above it.

One pane beside a sidebar. The pane is never split; the conversation with Mila rises over its lower part only while
the person talks (section 5). *Built 2026-11-29 (`AssistantProjects.md` 5):* the sidebar is a view in the left of two
dock sites, the Project Explorer starts in the right, and either moves to the other side; the pane between them is
still never split.

**A menu at the top of the window** (after walk 17): on Windows a menu bar in the window's own title
bar, its top border; on macOS the system's standard menu bar. Linux is to have the same menu, its mechanism named in
the design (proposed: as Windows', in the window's title bar), since no platform is left short. *Designed in
`AssistantMenu.md`*: File, Edit, View and Help, built on Windows 2026-11-29, macOS and Linux not yet. Before it, a packaged window on Windows and Linux had no menu bar, and a
packaged Mac's is the application and Edit menus only (`AssistantOnboarding.md` question 19).

### 4.1 Sidebar

Always the same places, with where the person is marked among them, and nothing else (walk 20: no
clutter; a busy interface with no clear need is simplified).

**Revised 2026-11-30 (walk 20).** The sidebar is *Search* and the four places. Gone from it: the *Projects* tree, which
named the project a third time beside the *Projects* place and the Project Explorer and listed a project's chats as
the explorer does; *New project*, which is File > New Project... (`AssistantMenu.md` 5) and *New project* on *All
projects*; *Recent chats*, since recent projects and chats belong in a recent list, not on screen all the time: they start from the
Mila Assistant launch icon's menu and File > Recent (proposed below); and *Settings* at the foot, which is File > Settings...
and Ctrl+, (Command+, on a Mac), and which ended halfway down the window once the explorer was stacked beneath the
sidebar. *Projects* is marked while the person is in a project or one of its chats, *Chats* while in a chat in none.
Stacked with the explorer the sidebar takes its own height and the explorer the rest. The bullets below until *No
person at the foot* are the sidebar as it was, kept for their history; a project's state is still read as they say.

**Proposed, not built: recent projects and chats from the launch icon and the menu.** File > Open Recent, and the
list the system shows for the app's icon: the taskbar's Jump List on Windows and the Dock's menu on macOS (each opened
with a right click or a long press; a left click opens or brings forward the window). Linux has no list the desktop
fills while the app runs (a `.desktop` file's actions are fixed when it is installed), so the shared design must name
Linux's way before either is built. All of this is from recall, not yet read from the platforms' or Electron's
documentation, and is checked there before the design.

- **Its width and its fold are the person's** (4.10): the edge is dragged, and the button at its top folds it to a
  rail of icons and opens it again. *Since 2026-11-29 the sidebar is a view in a dock site* (`AssistantProjects.md` 5),
  and its width and fold are its site's. *Since 2026-11-30* its head has no buttons while it is open (Ctrl+B and View >
  Sidebar fold it), and the folded rail keeps the button that opens it; nor does it have the menu that moved it to the
  other site.
- **There is one workspace, so nothing switches it** (question C), and nothing heads the sidebar: *Workspace* among the
  places opens the overview. Until 2026-11-25 a button at the top said *Your Workspace* and *Mila Assistant* beside
  Mila's mark and opened the same overview, which duplicated *Workspace* among the places.
- **Search** with its shortcut (Command+K, Ctrl+K): jump to any project, chat or file by name (section 4.11).
- **The four places**, each with its count where it has one: *Workspace* (the overview, 4.3), *Projects* (4.4),
  *Chats* (4.6), *Activity* (4.8). The one shown is marked.
- **Projects**: the five most recently active, each a dot of its state (amber waiting on you, teal active, grey
  quiet) and its name, the open one marked; then *New project*, which asks Mila to start one. Left out when the
  workspace has none.
  **A project's state is read from its chats' records,** with no span of time in it (phase 4): *Waiting on you* when
  one of its chats is under *Needs you* (4.3: a plan stopped short of its end, or a last reply cut short); else
  *Active* while a reply is being written in one of its chats; else *Quiet*. A plan with steps unfinished in a chat
  nobody is replying in is a stopped plan, so it waits on the person rather than counting as active. While the session
  holds one stream at most one project is active.
  **Until phase 6** gives Mila `propose_project`, *New project* opens a sheet: a name, a purpose that may be left
  empty, and *Create*, which sends `project.new`. At phase 6 it asks Mila, and the sheet stays as the way to make one
  without asking. *As built at phase 6:* the sidebar's *New project* begins a chat in no project from the bar, which
  says *Tell Mila what the project is for* until something is sent; *New project* on *All projects* opens the sheet.
  **A project is a container** (walk 11: it did not look like one, with no tree of what it holds, as Visual
  Studio's explorer has): each row has a disclosure arrow, and opened it holds two groups, each
  with its own arrow and count: *Chats*, the five most recent then *All N chats*, and *Files*, the files Mila wrote in
  the project's chats, each path once at its latest write, the five most recent then *All N files*; both *All* rows open
  the project. A file opens in the Made drawer (4.9). *Chats* starts open and *Files* closed, and a group opens while
  what it holds is open; the person's own opening and closing stands. **Each kind has its own icon** (walk 12: nothing
  told a chat, a project and a file apart): a project is a folder, open while its arrow is, with its
  state as a badge on it while it waits on the person or is under way; a chat is a speech bubble, here and in *Recent
  chats*; a file is a page. Each level hangs on a faint guide line. Only Mila's files are listed: the project's folder, with its build output and repository, is browsed where it lives. *Replaced
2026-11-29* by the Project Explorer, which shows the whole root (`AssistantProjects.md` 4.5): the *Files* group is gone,
and a project's row has *Show its files*, shown on hover and for the project the person is in. The
  project of the open chat is opened and its name marked, with the open chat marked beneath it, so where the person is
  shows in the tree; on the project's own page its row is marked as a place is, and a file open in the drawer is marked
  in its group. A project the person closes stays closed until they open it or open one of its chats. More projects
  than five end the list with *Show all*, which opens *All projects*.
- **Recent chats**: the four most recent in no project, since a project's chats are under it; the open one marked; more
  than four end the list with *Show all*, which opens *All chats*. *As built until 2026-11-28:* chats in any project or
  none.
- **Each list's heading shows and hides it** (walk 11), with an arrow pointing up while the list shows and down while it
  is hidden; the page keeps both in the window's storage, as it keeps the width and the fold (4.10).
- **At the foot**: *Settings* (Command+, or Ctrl+,), the window of `MilaAssistant.md` 3.7. The model is the bar's
  (4.2).

**No person at the foot**. Until then the foot also held the model's row and the person, named by
the computer's login name, *Workspace owner* and a menu of Settings, What Mila can reach, Mila's License, About Mila
Assistant and Quit Mila. *Workspace owner* came from team workspaces, where several people share one and each has a
role; Mila has one workspace per person, so the role said nothing, and the menu gathered unrelated items that had no other
place. Its items moved: Settings is at the foot; What Mila can reach, Mila's License and
About Mila Assistant are lines in Settings' *About*, each closing Settings and opening its own; Quit is closing the
window on Windows and Linux, and the application menu's Quit and Command+Q on a Mac. A person's entry could return
with a job of its own: what Mila knows of the person, which the interview begins (`AssistantOnboarding.md` 4.4).

*About Mila Assistant* opens a dialog with Mila's mark, the version and *Licences*: Mila's, then each the app carries
-- Electron, Chromium, and the session's by NOTICE.md's names (`nlohmann/json`, `CUDA`) -- each opening its text in the
dialog with *Back*, except Chromium's, which opens in the browser (`MilaAssistant.md` 4, `licence.open`; as built
2026-11-17, +153).

### 4.2 The bar

Where the person is, as a path they can step back along: *Workspace / Projects / Calculator app*, or *Workspace /
Kyoto in November / Plan a three-day trip to Kyoto* for a chat. Each part but the last opens its place.

**At its end, the model**, part of the top status: a ring filled by the open chat's
share of the context, empty with no chat open, the model's name and the share in its tooltip; while the app loads,
installs or restores, a turning ring and what it is doing take its place. A click opens what Mila is running on --
the model, the context used and its window, where it compacts, what is left, thinking -- and *Manage models...*, which
opens Settings at *Models*; a click elsewhere or Esc closes it. It moved from the sidebar's foot. Nothing else: no
switch of view, no search.

### 4.3 The workspace overview

*To become the Workspace's dashboard*, once the Workspace Explorer finds and selects nodes
(`AssistantWorkspaceNodes.md` 5.1); what it shows then is that document's question F.

What the window opens on. Top to bottom, a section left out when it has nothing:

1. **The date and *Workspace*.**
2. **At a glance**: a row of figures, each a number, a word and a line, each opening what it counts. With projects:
   *Projects* (*2 with work under way*), *Waiting on you* (the projects, by name; amber when not zero), *Chats* (*5 not
   in a project*). With none: *Chats* (*Newest: ...*) and *Waiting on you*.
3. **Needs you, and what Mila noticed**: a setup left part way (*Greetings*, *Still to do: ...*, *Continue*;
   `AssistantOnboarding.md` 4.4, round 11), a plan stopped for the person (*Stopped at step 3 of 5: ...*, *Answer and
   continue*), a reply cut short (*Ask Mila to finish*), a file changed on disk after Mila wrote it (*Where it came
   from*), instructions Mila suggested (`AssistantWhatTheModelIsTold.md` 6), and Mila's suggestion of a project (section 6). Each names its
   project.
4. **Recent projects**: the three most recent as cards, each its name, purpose, state, a strip of its last fourteen
   days of activity, its latest event and its counts (*2 chats · 3 made*); *All N projects* beside the heading.
5. **Chats**: the five most recent not in a project, each its title, the start of Mila's last reply, and when; a
   dashed mark on those Mila sees as belonging together. *All N chats* beside the heading.

Not on it, trimmed the same afternoon: the files made (*Recently made*), and any buttons of suggestions beside
the Mila bar. Phase 1's panels give way to this at phase 2: their data stays, their layout goes.

*As built at phase 6, revised 2026-11-28:* a project Mila made is a card in the same section, after what needs the
person and before what Mila noticed, headed *Mila made* when nothing needs the person: *Made from Mila's suggestion*,
its name, the chats it gathered, *Open* and *Undo*, while the project can be undone. It waits on nobody, so it is not
counted in *Waiting on you*. ~~Mila's suggestion waiting for an answer, with its name in a field, *Make the project* and
*Not now*, and a dashed mark on the chats it gathers~~ -- gone, since a suggestion is now a question in the
conversation and nothing waits on the overview.

*As built at phase 8:* a file changed on disk since Mila last wrote it is a card of its own, *Mila noticed*, after
what needs the person, with *Where it came from*; the section is headed *Mila noticed* when it holds nothing else. It
waits on nobody, so it is not counted in *Waiting on you* and turns no project amber. It stays while the file differs
from Mila's last write: nothing yet lets the person say a change was theirs and set it aside (section 11, question I).

### 4.4 All projects

Every project: a search, a filter (*All*, *Waiting on you*, *Active*, *Quiet*), a sort (most recent, by name), and one
row each: name and purpose, state, latest event, counts. Choosing a row opens the project.

### 4.5 A project

A project opens on its summary, so the person knows where it stands before anything else:

- **The head**: *Project*, its name, its purpose, its state, its folders, and its latest event.
- **At a glance**: *Chats*, *Made*, *Plans*, *Findings*, each with a line and opening its section.
- **The summary**: *What Mila understands* (a paragraph, then *Open questions*) beside *Next* (one sentence and, where
  there is one, the one action that moves it: *Answer and continue*, *Ask Mila to finish*).
- **Then its contents**: *Chats*, *Made*, *Plans*, *Findings*, *History*. On a wide window a column beside them lists
  *In this project* with counts; the sidebar already lists the other projects.

*The plan, 2026-12-26:* the page lists the project's one plan under *Plan*, its steps as they stand, or one line once it is
finished; there is no *Plans* figure.

*As built at phase 4:* the head has the name and purpose, each edited in place, the state and the latest event, and a
menu of *Rename*, *Change what it is for*, *Add a folder* and *Delete project*. Deleting asks, with *Delete, keep its
chats* first and the words *Its folders and the files in them are not touched*. The figures are *Chats*, *Made* (files
Mila wrote in its chats) and *Plans*, the last two opening nothing until phases 8 and 9; *Findings* and the summary come
with phases 10 and 7. Then *Folders* (each with *Read* or *Read and change* and *Remove*, and *Add a folder* through
the window's picker), *Chats* (each with the chat menu, *Move to…* among it), and *History*. The column beside the
contents is not built. *All chats* has the menu's *Move to…* too, listing each project and *No project*.
*To be replaced* (`AssistantProjects.md` 2 and 3.6): *Folders* becomes the project's one root, with its access, and
*History* becomes the root's versions with *Restore*, the event list moving under *Activity*. *Chats* becomes the
project's timeline, each ended chat with its summary and what it left (`AssistantProjects.md` 7 and 8), and *What Mila
understands* is rewritten at the end of each chat in place of `note_understanding`.

*As built at phase 8:* *Made* (*Created* since 2026-12-01) counts the files its chats wrote, and opens a section of
them between *Chats* and *History*, the most recent first: each a file's name, with its chat,
*Changed on disk since* or *No longer on disk* where that is so, and when; each opens its drawer.

*As built:* under the project's purpose stand Mila's notes, at most two (`AssistantWhatTheModelIsTold.md` 5.1): the one written before anything
was read from outside, and the one written *after reading files or pages*. Each has its summary, its open questions, its next step, the chat and
day it came from, *edited by you* once the person changed it, and *Edit note* and *Clear note* of its own. Neither waits for the person. Then *Instructions*,
written in place, and under them any that Mila suggests, with *Use instructions* and *Decline instructions*. The same two are on the call in the chat, and on
the overview under *Needs you*, where a suggestion makes its project wait. With nothing noted nothing is shown. The column beside the contents is
still not built.

### 4.6 All chats

Every chat, newest first: a search, a filter (*All*, *Not in a project*, *In a project*) when the workspace has
projects, and one row each with its project, or *No project*, the start of Mila's last reply, and when.

*Changed 2026-12-01 and 2026-12-07:* a chat is a conversation in no project, and a project's are its sessions,
listed with it, so this place lists chats alone, with no filter, and is
called *Chats*, as the Workspace's section and the path are (it listed only chats in no project but said *All chats*).

### 4.7 A chat

A chat opened from anywhere has the pane to itself: *Chat*, its title, where it is (*In Kyoto in November*, or *Not in a
project*) and when, then the conversation in a reading column, the transcript of `MilaAssistant.md` 3.5. The Mila bar
below becomes its reply box (*Reply to Mila*). A chat begun in the risen conversation (section 5) opens whole from that
conversation's expand control.

**The active chat, and any other viewed at any time** (after a test where clicking *Greetings* while the
frogs session waited on a plan's card showed the frogs session under Greetings' name, because opening a chat waited in
the session's queue behind the reply, which waited on the card): one chat is active, and an inactive or ended chat
can be viewed or switched to at any time.

- **The active chat** is the one Mila works in, the conversation the session holds. *Its green mark went 2026-12-12*, as a
  mark whose meaning was not obvious; until when a chat is active is decided, its tooltip alone says *Active*. As
  built before then, it carried a green mark wherever a chat or session is listed: the Navigator, the Project Explorer,
  the Workspace and *Chats*. The green is the mark's teal-green, `--accent-2`: the window's colours are the mark's blue and
  teal-green, with amber for what waits on the person and red for errors; a green of its own, used until then, is
  gone.
- **Opening a chat only shows it, and never waits.** The session reads the chat asked for from the store at once, on
  the thread that reads requests, and the window shows it; the active chat stays the active one, a reply in it going
  on and a card in it still waiting. Opening the active chat again shows it as it stands.
- **An earlier chat is only read** (`AssistantMasterSession.md` 5 and 7, 2026-12-15): what the person writes there goes on in
  the current chat. The setup's *Greetings* ends the same way, and the next message starts the person's first chat
  (`AssistantOnboarding.md` 4.4). *For a week before it, every chat could be resumed by writing in it.*

**Mila names the chat** (walk 9). Until it is named, a chat is *New chat*: a chat's title is not the app's to make. As
its first reply ends, the model is asked for a name of two to five words in a prompt of its own, which holds only what the
person wrote (`../../Agents/QuestionAside.md`; revised 2026-12-22, in place of a `name_chat` tool, which models skipped and
which changed the system prompt when it went). A chat of only a greeting stays *New chat* until the next reply. The
person's *Rename* names it too, and Mila never names a chat that has a name. A chat stored before 2026-11-28 counts as
named. The setup's chat stays *Greetings*: it ends with the setup, and the next message starts a new chat
(`AssistantOnboarding.md` 4.4, revised 2026-11-29). The stored chat says `named`: `false` until either names it, and
`named_by`, `mila` or `person`. **Who named it is shown** (walk 15, 2026-11-29): the name is stored as a `name_chat` call of the
reply, which reads *Mila named this chat "…"* in the transcript, and the chat's head says *Named by Mila* beside the
title, with *Rename*, which edits the title in place.

### 4.8 Activity

Everything that happened across the workspace, by day, newest first: the person's decisions, what Mila made, plans
approved and stopped, findings, chats started. A filter by kind. Each entry says who (Mila or *You*) and where, and
opens what it names.

As built at phase 2, from what the store says today: each chat started, at its `created`; and in a chat the files Mila
wrote and how far its plan came, each at the chat's last change, since the store keeps no time for either. The
filters are *Everything*, *Chats*, *Files* and *Plans*. Its own events, with their times, come with the store's
`activity.jsonl` and `history.jsonl` at phase 4.

*As built at phase 8:* the filter *Files* is *Made* (*Created* since 2026-12-01). Each file Mila wrote is an entry at
its last write's time (*Wrote* or *Changed*, opening its drawer). Files written before calls kept a time are one entry
at their chat's last change, as before.

**Activity is also the trace of what left the computer** (*proposed*, section 5.7). A filter, *Sent from this computer*,
lists each page read, search, link opened and network command: exactly what went, where, when, from which chat, and who
allowed it.

### 4.9 Drawers

*Changed 2026-12-07 (tested on a guide Mila wrote), for the file view in the main
pane that replaced the drawer on 2026-11-30:*

- **A Markdown file's own links go to its headings.** Each heading is anchored as GitHub and most viewers make it, its
  words lowercased, punctuation dropped and spaces made hyphens, a repeated one numbered; a link to `#anchor` scrolls to
  its heading in the same document and leaves nothing.
- **Markdown is drawn as it reads, with *Source*** in the file's head to see it as written, numbered and coloured.
- **Properties is folded until asked for,** folded by default: a
  button in the file's head opens and folds it, and the person's choice is kept; a layout kept before starts folded.
- **A write's line in the conversation opens the file** (*Open*), and its details give the path, not the whole text it
  wrote; a write waiting on the person's grant still shows all of it.

Over the pane, from the right, closed by Esc or outside it:

- **Made**: the file's name and path, its contents where the page can show them, *Changed on disk after Mila last wrote
  it* when it did, and *Where it came from*: for which project, in which chat, during which plan step, what Mila read
  first, by Mila with which model, and every write.
  *As built at phase 8:* the drawer is a dialog the height of the window, 520 px wide or the window's width. It opens
  from the overview's *Mila noticed* card, a project's *Made*, Search, Activity, and *Where it came from* under each
  file a call wrote in a chat's transcript, shown once the reply is stored. A text file up to 256 KB is shown, markdown
  as markdown; anything else is named only. *Where it came from* gives the project, the chat (opening it), the plan step
  in progress at the first write, the model, when it was made, the latest 20 calls that read before the first write
  (and how many came before those), *You did not write what Mila read here, and it may have shaped what Mila wrote*
  when one of them exposed the chat (5.6), and every write. *Keep* under a reply, which kept it as made, was taken out
  on 2026-12-01; a reply worth keeping is written to a file in the project.
- **A plan**: its goal, its steps and their state, its runs and how each ended, *Continue this run* and *Run again*.
- **Settings**, until the app's Settings window takes the place (`MilaAssistant.md` 3.7).

### 4.10 Narrow windows

Below 900 px the sidebar leaves the window and slides over it from a menu button in the bar, closing once the person
has gone somewhere from it. *Since 2026-11-29 both dock sites do, each from a button at its end of the bar*
(`AssistantProjects.md` 5). The overview's figures go two to a row, a project's column of contents goes, and the
conversation may rise higher. Nothing scrolls sideways.

**A wide window's sidebar is the person's to size and fold** (walk 9: it could not be resized or
folded to icons; the rule it replaces, *A wide window's sidebar does not collapse*, was a round-2 draft at +149 with
no reason recorded). Its right edge is dragged between 200 and
400 px, or moved 16 px at a time by the arrow keys once focused, and a double click on the edge returns it to 256 px. A button at its top, and Ctrl+B (Command+B on a Mac),
folds it to a rail of icons: Search, the four places, *New project* and Settings, each with its name as a tooltip and
the place shown marked; the lists of projects and recent chats are left out, and the same button opens it again.
*Since 2026-11-30 (4.1)* the rail is Search and the four places, and the open sidebar's head has no button: Ctrl+B and
View > Sidebar fold it, and the rail's button opens it. The
width and the fold are the page's own settings, kept in the window's storage on each platform, and a narrow window
ignores both while it is narrow.

### 4.11 Search

Command+K or Ctrl+K, or *Search* in the sidebar: one box over the pane, projects first, then chats and files, each with
where it is; arrow keys and Enter.

### 4.12 What Mila can reach

*Proposed; the name is a working one, and open.* One place for what Mila has been given, opened from
Settings and from a chat's head. A new kind of source becomes one more row here, not a screen of its
own (`../../Direction/MilaVision.md` section 2).

- **Folders and other sources:** each with the chats or project that hold it, how far Mila may go (*Read*, *Read and
  change*), and *Remove*.
- **This chat:** what the person allowed for it, each with *Remove*, and what it has read from outside (section 5.6).
- **The internet:** that every page and search is asked about, whether commands are on, and whether a search key is set.

A removal applies once any reply being written has ended, since the session takes requests between replies. The view
holds nothing of its own (rule 5). *As built at T1:* the view is a place, *reach*, opened from the person's menu and from
the head of a chat with a folder; since 2026-11-25 Settings' *About* opens it in the menu's place.

## 5. Mila: the bar, and moving through the workspace by talking

### 5.1 The bar and the conversation

*How it looks is `AssistantMasterSession.md` 7's, and the window's own sessions'. This section records what was built
first.* The conversation is in the main area, never in a side panel, with one input wherever the person is.

**The Mila bar** sits at the foot of every screen, centred in the pane: Mila's mark and one line saying what can be
asked here (*Ask Mila: open a project, see what changed, or start something new*; in a project *Ask Mila about
Calculator app, or go anywhere in your workspace*; with no projects *Ask Mila anything, or open one of your chats*). The
pane fades out beneath it, so it never sits over a card. *Revised 2026-11-30 (walk 20: the bar overlapped the area above, and was narrower than
it):* the fade did not keep a card from showing under the bar, so the bar
has its own strip at the pane's foot and the pane scrolls above it, never under it; and the bar is as wide as the
column above it, a place's or a chat's narrower one, where it was 760 px against a place's 912 and a chat's 688. The
conversation still rises over the pane, from the top of the bar's strip, at the bar's width.

**The conversation rises** above the bar when the person sends something, no higher than about half the window, so the
place Mila takes them stays in view. Its head says what it is about (*Talking about your workspace*, *In Calculator
app*, *Not in a project*), with *Open as a whole chat*, *New conversation*, and lower. Esc lowers it; while a reply is
being written, Esc stops the reply first. A chat left while its reply is being written rises over the next place, so
the reply is never out of sight. As built at phase 2 its head names the chat, *New chat* until it is stored, above *Not
in a project*.

**No buttons of suggestions.** Nothing is offered beside the bar or under Mila's replies; the person types (2026-11-16).

### 5.2 Going somewhere by asking

The person can move through the workspace by asking: *show all my projects*, *which projects are waiting on me?*, *open
the calculator project*, *what's next here?*, *what did Mila make here?*, *show all my chats*, *back to my workspace*.
Mila answers in a sentence or two, takes the pane there, and leaves a line in the conversation saying where it went
(*Opened Calculator app*).

**In the app this is the model's, through two tools of the app's own.** The prototype's keyword routing only stands in
for them. They differ in what they can bring into a chat, so they are kept apart:

- **`open_place`** (`place`: *workspace*, *projects*, *chats*, *activity*, or words naming a project or chat) moves the
  pane. The app matches the words against the store and returns the place it opened, or, when several fit, up to five
  to choose from. **No name is listed in the system prompt:** names are the person's data, and one unchanging prompt
  keeps the start every chat reuses (section 5.5, *Measured*). It runs without asking. In an exposed chat (section 5.6)
  a match of several returns no names, and the window asks the person which they meant.
- **`search_chats`** (`words`; `find_records` until 2026-12-22, when *records* came to mean a project's files alone) is the read-only *find it* of the vision's step 9, over past chats first and then a
  folder the person has given. It returns each match, where it is, and the passage that matched, so an answer can cite
  it. It runs without asking in a chat not yet exposed and is asked, with its words shown, in one that is. A match from
  an exposed chat, or from a file, exposes the chat that reads it. (Not `find`, which sits too close to `find_files`.)

**To be replaced** (*decided* 2026-12-30, not built): for the model, `search_chats` and `search_records` become one search over the workspace, which also lists
the projects without moving the pane, and one tool that opens what it found (`AssistantWhatTheModelIsTold.md` 5). `open_place` stays, for taking the person somewhere.

Whether models call them well, and do not call them when the person is only talking, is measured on Gemma 4 12B Q4_0
before they are on by default, and on every model in a final run (`ToolCalling.md`'s working model; Llama's
over-calling, 2026-10-25, may make its default differ). `search_chats` is also measured on what it is for: found, cited
correctly, and honest when nothing matches.

**As built at phase 5** (`0.21.0-dev+160`): `Assistant.Places` matches the
words and says what a place shows, and `Assistant.RecordSearch` searches the stored chats; both are the session's, in
`Apps/Assistant/Session/Src/Tools/`. A view is named by its own word (`workspace`, `projects`, `chats`, `activity`,
`reach`); a project or chat by its exact name, or else by each word left once *the*, *my*, *project* and *chat* are
dropped being the start of a word in its name. A list's result gives names and whether each waits on the person, the
chat asking never counting as waiting; in an exposed chat it gives only how many, so no list of the person's names
enters a chat that has read from outside. The session sends `turn.went` before the call's result and keeps it on the
stored call, so a chat opened again shows *Opened Calculator app* and goes nowhere. A chat other than the one replying
opens once the reply ends. `search_chats` drops a few common words and needs every
other word in an exchange, a message of the person's and Mila's reply to it searched together, since an answer seldom
repeats the words of its question: searched message by message, Q4_0 on the Mac found *Which tomatoes did we choose for
the south bed?* without its answer and went on searching and opening places. It says per match when its chat had read
from outside, which the model reads as well as the gate.

**Measured** (2026-11-20, Gemma 4 12B Q4_0 on the M1 Pro, its defaults, thinking on; 34 questions asked twice in new
chats of a seeded workspace of three projects and six chats, each chat deleted after its question so no later search
found it; every call the person would be asked about declined; at most five calls a chat; 68 chats in 1,499 s). On the 16 needing no tool, 30 of 32 made no call; both calls were on *How
should I organise my notes about the garden?*, a project's name (`find_files` twice, `search_chats` once). Asked to go
somewhere, 14 of 18 went where asked: *Which of my projects are waiting on me?* opened *All projects* and then every
project and Activity in turn, both times, until the limit stopped it; *Open my chat about the weekend in Lisbon* found
the asking chat by its own title, a defect fixed the same day (the asking chat is never a place); *Open the house bills*
tried `list_folder` in a chat with no folder first, whose refusal marked the chat as having read from outside (the
defect filed at T2, *A tool call that fails still marks the chat*), so the list of projects then gave no names and
the reply ran out of calls. *Open the calculator*, which a project and a chat fit, was not asked about either time: once
Mila said it had no calculator, once it walked from the workspace to the project. Of 10 questions whose answer an
earlier chat held, 8 were found and cited; *Find the electricity invoice from about six months ago* went to the file
tools and `request_folder` first and ran out of calls both times. All 6 with nothing to find said so, with no guess.

**Measured again after the changes it pointed to** (the same day and conditions, 68 chats in 1,283 s): the asking chat
never a place; the two passages saying to open one place and answer from it, and to look in earlier chats before
anywhere else; the file tools offered only once a chat holds a folder (5.5); and a call its grant refused exposing
nothing (`../../Agents/ToolCalling.md` 3.3). Needing no tool, 30 of 32 made no call: both calls were `search_chats` on *How should
I organise my notes about the garden?*, which found nothing and answered, a read-only search the person sees and that
moves nothing. Going somewhere, 18 of 18, with *Open the house bills* searching the chats and opening *All projects*
before the project both times. Both choices between a project and a chat that fit were asked about. Finding, 10 of 10
by reading each answer (the script's literal check passed 8: one answer was cut where the record ends, one wrote *Belém*
for *Belem*). Nothing to find, 6 of 6. On this, both tools stay in every chat's prompt.

**A request to go somewhere is part of the one conversation.** Mila taking the person to a project changes the focus, and
the conversation goes on there (`AssistantMasterSession.md` 4.2).

### 5.3 Starting something new

The person writes, wherever they are. In the Workspace the chat is the Workspace's; in a project it is that project's.
When work in the Workspace turns out to need a project, Mila asks (5.4), and on a yes the chat becomes the project's
(`AssistantMasterSession.md` 4.2).

### 5.4 Decided together, in words

Mila suggests structure as a person would: it asks, in its own words, at the end of its reply, and stops. Nothing reads
the person's answer but the model, and nothing waits on a card or a button.

- **When Mila proposes a project:** it says in a sentence why the work needs one, and asks. On a yes it calls
  `make_project`, which makes it at once, and goes on with the work in it; on a no it helps as far as it can without one
  and does not ask again; on anything else the conversation carries on.
- **When the person asks for one,** in any words, they have asked: Mila makes it and says what it made (walk 15,
  2026-11-29: a request for a project got a question about a project).
- **The model decides only what can be undone.** A project Mila made is undone from the overview (4.3). Nothing that writes
  a file, sends anything or widens what Mila can reach is decided in words: those are the gate's (5.6, 5.7). A deletion is
  asked on its card every time (`AssistantWorkspaceNodes.md` 5.2).
- **In a chat that has read from outside** (5.6), what came in may have asked for the change, so the person's yes in words
  is not enough and the call is asked through the gate, in view.
- **What the app keeps** is the record of what was done, on the call that did it (section 10), from which the transcript,
  the overview's *Undo* and Activity are drawn.
- **What is given up:** the app does not know that the person declined a project, so nothing refuses the same suggestion
  in a later chat.

*Tried and dropped:* an offer answered by app code reading the person's words, which missed *That sounds good* and left
Mila believing a project had been made (2026-11-28); and a card for every project, for a day (2026-12-06).

### 5.5 A general-purpose chat

There are no activities, modes or cards: a chat is not started as a kind of work.

**Every tool the app has is offered in every chat, in the Workspace and in every project alike** (2026-12-15,
`AssistantMasterSession.md` 4.1), so a move between them reads nothing again. A call that needs what the place in focus lacks
is not asked about: its result says what is missing. A tool whose work cannot be done on this computer is left out: search
without a key, commands with the setting off or no container (`../../Agents/ContainedPrograms.md` 5), and the file tools where
the library cannot hold a grant to a folder.

**What a tool may reach is the grant's** (`Session::withGrant`, `../../Agents/ToolCalling.md` 3.4), set by the app from where the
person is, and only ever narrowed for a call:

- **In the Workspace, no folder.** Work that needs files or commands is a project's (`AssistantProjects.md` 7.4).
- **In a project, the project's own folder,** at *Read and change* unless the person narrowed it to *Read* on the project's
  page. The project's work asks for it once, with `request_folder` and a line saying why; the project's folder is then used
  with no question, since the person agreed to it with the project.
- **The network, for reading public pages and searching,** each page and each search asked about (5.7).

Which calls run unasked is 5.6's table.

**One system prompt** (`Apps/Assistant/Prompts/general.json`): how Mila behaves, in passages each kept only while the tool it
names is offered (`Assistant.PromptFile`, `Assistant.PromptPart`), since a prompt naming a tool not offered draws calls of
it. What belongs to one tool is said once, in that tool's description.

**The cost, measured before it ships:** every tool's definition is in every chat's prompt, prefilled once per chat and
then kept by the cache; and a model offered tools it does not need may call them. Both are measured against today's
offering per activity, on Gemma 4 12B Q4_0, the working model for tool calling, then on every model in a final run:
the prompt's length in tokens, the time to the first token of a new chat, and how often a model calls a tool the
request did not need, on questions that need none. Llama's over-calling is already known (2026-10-25), and its default
may differ.

**Measured** (2026-11-17, Gemma 4 12B Q4_0 on the M1 Pro, its defaults, thinking on; 18 questions asked twice in new
chats, every call declined so none ran). On the 13 questions needing no tool,
three of them near the tools' subjects: Ask & Explore's prompt with no tools, 0 calls in 26; the draft prompt offered
every tool but search and commands, 0 in 26; with the Mac's tools alone (plan and page reading), 0 in 26; Get Things
Done's prompt, 2 in 13 (`list_folder` for *Who wrote Pride and Prejudice?*, and a malformed plan). The prompt and a
short question came to about 73 tokens with no tools, 600 with the Mac's, 1,340 with every tool (*arithmetic*, the
context after a one-round reply less its tokens); the first chat after a load took 1.1 s to its first token with no
tools and 9.3 s with every tool, and every later chat 0.7 to 0.75 s in all four, as the session keeps the prompt's start
from chat to chat. Given a page's address, every-tool read it 6 times in 6; the Mac's set proposed a plan first 5 times
in 6, until the prompt said *a question that one page or one tool call answers needs no plan*, then read it 6 in 6, still
0 in 26 needing none. Get Things Done's prompt ran one reply into a loop of 132,843 tokens (`../../Agents/RepetitionGuard.md` 1).
Not yet measured: every model's final run; until then every model is offered the same.

**Kept short** (2026-12-22): the prompt is read before the first reply of every chat, so its length is time the person
waits. It had grown to 7,558 tokens with the tools, a passage for each thing a walk found wrong. What belongs to one tool
is now said once, in that tool's description, and the prompt keeps how Mila behaves, in some 550 tokens in place of 3,000;
a first message is 4,696 tokens in all. On Qwen 4 35B-A3B its first token came in 3.0 to 3.5 s, where it was 5.1 to
5.5. `PromptFileShipped.ThePromptStaysShort` bounds it, so a passage added is a decision.

**On every platform.** The grant's file checks exist on Windows, on macOS (`0.21.0-dev+152`) and on Linux (`+153`, tested
in WSL, where the window cannot run, so the window on Linux is unverified; `../../Agents/ToolCalling.md` 3.4). A computer where the
library cannot grant a folder is offered neither `request_folder` nor a tool that needs one, rather than tools that can
only fail. The session finds this by asking the library for a grant of one.

### 5.6 What content may cause

*Decided (questions E to H as section 11 records); the mark and the gate's part built as phase T2
(`0.21.0-dev+156`), in `Mila::Agents` (`../../Agents/ToolCalling.md` 3.3, *What a result may cause*).* This is as much of
`../../Direction/MilaVision.md` section 8 as the phases below need. The vision's wider questions stay there.

**A chat is *exposed* once anything enters it that may not direct Mila:** a page, search results, a file or a file's
name, a command's output, anything the person pastes, drops or attaches, a match from another chat, or a marked note. The words the
person types and the app's own prompts and answers (`request_folder`'s, the plan's, a refusal) do not expose it. The person's own files count until
question E is settled, because the cost of counting them is more questions and the cost of not counting them could be
harm.

**Only the words a person types direct Mila** (*decided* 2026-12-28, *built* `0.21.0-dev+237`). Text, code, pictures and files that are pasted,
dropped or attached are outside content, however they arrive. Before, pasted text counted as the person's words, because the
app could not tell it apart. Now a paste is a part of its own in the message, marked as pasted, and the mark
survives storage, compaction and a change of model (`../../Agents/Messages.md` 5). A chat stored before the mark cannot say what was
typed, so none of its messages counts as the person's words. **Choosing a project decides where Mila works** (*decided* 2026-12-30); what else the
person does in the window informs Mila, and none of it is permission (`AssistantWhatTheModelIsTold.md` 7).

**The mark is on the chat, not on each passage.** What the model writes after reading something takes the least trust
of what it read, so everything after the first exposure is exposed anyway. A mark on the chat survives storage,
compaction, a restart and a change of model by construction, which is the vision's invariant 3. The list behind it says
what was read, from where and when. The price is coarseness: the mark stays until the chat ends, and a new chat starts
clear. Tracking passages can come later if the questions prove too many.

**That is the mark on what Mila may do. What is stored carries its own** (*decided* 2026-12-30, not built): what the person typed is clean, what Mila wrote before anything came in from outside is clean, and only the rest is marked, whichever
chat it is in (`AssistantWhatTheModelIsTold.md` 5.2). So reading a page marks nothing that was said before it.

**What the mark changes,** in ordinary code at the gate (the vision's invariant 4):

1. **A call that writes, sends or runs is asked every time.** No rule and no *for this conversation* covers it, and one
   given earlier stops applying when the chat becomes exposed. Reads inside a granted folder may stay allowed, since what
   they bring in cannot leave without its own approval.
   **Except a file written in the project's own folder** (walk 12, option A of two: the
   project is read and write by default, where otherwise the harness asks for each file write): in a chat holding its project's
   folder at *Read and change* (5.5), `write_file` and `edit_file` there run without asking, in any chat, exposed or
   not. Each write stays in the transcript, its file in the Made drawer with every write (4.9). **Reads there run
   without asking too**, at either access (walk 15, 2026-11-29, too many questions: a
   `list_folder` of the project's own folder was asked). **Commands, option B, decided 2026-11-29:** a
   command with no network in the project's own folder runs without asking **once history records what it changes**
   (`AssistantProjects.md` 3, phase 2), since then anything it did is restored; **until then** its question offers
   *Allow for this chat*, which the session keeps (the gate keeps no such answer for `run_command`, which can reach the
   network), lists under *What Mila can reach* and drops when the chat is opened again; a command with the network is
   asked every time. *What it costs:*
   text that came in from a file, a page or a command's output may get Mila to overwrite or empty files in that folder
   without a question, bounded by the folder and by the record of every write. Walk 12's first exposure was
   `list_folder` of the empty folder, after which every write was asked; a listing that finds nothing still exposes the
   chat, filed rather than changed.
2. **The question says why:** *This chat has read* and its latest sources. For an address or search words it also says
   when they do not appear in the words the person typed, by literal comparison in the app. Pasted text does not count.
3. **The app's own tools follow the table below.**
4. **What the chat writes to a lasting record carries the mark** (section 8).

| Tool | In a chat not exposed | In an exposed chat |
|---|---|---|
| `where_and_when`, `open_place` | Runs | Runs; `open_place` with several matches goes to the person, not the model |
| `search_chats` | Runs, read-only | Asked, its words shown |
| `read_file`, `list_folder` and the other reads in the project's own folder, and its records | Runs | Runs |
| `search_records` across the workspace | Runs | Asked |
| `write_file`, `edit_file`, `write_app` in the project's own folder at *Read and change* | Runs (rule 1's exception) | Runs, each write on record |
| `run_command` with no network in the project's own folder at *Read and change* | Asked, with *Allow for this chat*; runs unasked once a change it makes can be restored | The same |
| `run_command` with the network, `run_program` | Asked every time | Asked every time |
| `make_project`, `change_project`, `rename_chat` | Runs, as the person asked or agreed in words (5.4) | Asked |
| `change_project` with instructions alone | Runs; the instructions wait for the person | The same |
| `delete_from_workspace` | Asked every time | Asked every time |
| `note_understanding` | Runs; it becomes the project's clean note | Runs; it is kept beside the clean note, marked |
| `read_project_notes` | Runs; gives the clean note, and says when there is a marked one | The same |
| `read_marked_notes` | Runs; the chat is marked before the note is read | Runs |
| `remember_about_user` | Runs; the entry reaches every new chat's system prompt | Runs; the entry waits for the person, in one list (`AssistantPersonRecord.md` 3.1) |
| The plan's tools | Run | Run |
| `read_web_page`, `web_search` | Asked every time (5.7) | Asked every time |

**Searching will never ask** (*decided* 2026-12-30, not built), since it sends nothing out. It waits until a conversation that has read outside
content and looked beyond its project is refused a command with the network, and tests have shown that this holds (`AssistantWhatTheModelIsTold.md` 5.4 and 9). Until then the two
search rows stand, and once the one search replaces both tools, it and the opening of what it found run unasked only in what is kept in the focus itself (its section 5.4).

**One function decides what runs unasked** (`unaskedRule`, `Session/Src/Tools/Assistant.CallSituation.ixx`): given a call and
where it was made, it names the rule that lets it run, or none, and none is asked. Each rule has a test beside the nearest
call that is asked.

**What reaches a new chat.** Nothing of a project goes in the system prompt, which is the same everywhere, so the prompt's
start is reused. The app tells the day and the focus in its own name, before the person's message and only when they
have changed: a project's name and purpose, and the instructions for it that the person wrote or agreed to. The model reads the rest itself, the project's note with
`read_project_notes`, as data (`AssistantWhatTheModelIsTold.md` 4). Instructions Mila suggests reach no other
chat until the person has agreed to them (its section 6). A note from an exposed chat never replaces the clean one, and a chat reaches it only
through `read_marked_notes`, which marks that chat (its section 5.1).

**What this does not do.** A label does not stop a model from following what it read. The protection is that the
consequences are held by code: what leaves, what changes and what lasts each pass a check the model cannot talk its way
past. It does not stop a wrong answer, nor a file changed in the project's own folder, which runs unasked by rule 1's exception.
A program that types for the person looks like typing.

**What a paste or an attachment adds.** From then until the chat ends, these are asked where they were not: making or changing a
project, renaming a chat, searching past chats, searching every project's records, and each file written outside the project's
own folder, which *Allow for this chat* no longer covers. The person chooses when several places match, and what Mila remembers about them
waits for them. A project's note is kept apart from the clean one. Nothing else in the table changes: the web, commands with the network, programs and deletions were asked every time
already, and the project's own files, records, app and plan still run unasked. `../../Agents/Messages.md` 5.4 has the full list.

**Checked by** tests with a scripted model that obeys a hostile page, needing no real model: it cannot write, send or
run without a question; an earlier allowance stops covering it; its note never becomes the clean one, and reaches a chat only by marking it (`AssistantWhatTheModelIsTold.md` 11.1); the mark
survives storage, compaction and a change of model. Each test fails with its check removed. For what a person pastes, drops or
attaches, `../../Agents/Messages.md` 9 and 11 list the tests, and its section 9 says which have run; the planted instructions on real models have not. How many extra questions a
real folder task costs is counted before question E is settled.

### 5.7 What leaves this computer

*From the vision's section 3 and steps 2 to 4; decided 2026-11-18, and built as phase T1 (`0.21.0-dev+155`).*
Nothing outward is covered by an earlier answer. *For this conversation* is never offered for a tool that uses the network, which the gate can tell
from the tool's declared needs, so a developer's program gets the same rule.

| Path | The person sees, before it goes | Rule |
|---|---|---|
| `read_web_page` | The whole address | Asked each time. A redirect to another host, or from `https` to `http`, does not follow: it returns to the model, and going there is a new call and a new question. `http` is said to be unencrypted |
| `web_search` | The exact words, and that they go to the search provider | Asked each time |
| `run_command` with the network | The command, and that it can send anything from the folder to any address | Asked each time. The question cannot show what will be sent; `AssistantWhatTheModelIsTold.md` 9 is how that is closed, *decided* 2026-12-30 and not built |
| A link in a reply | The whole address, host first, or a `mailto:` address's recipient, subject and body, in full and never shortened | A click opens a sheet in the page with *Open* and *Cancel*, every time |
| Listing and installing models | `AssistantOnboarding.md` 4.2 | Only on the person's press |
| The window's proxy discovery | Nothing, because it stops | The window uses no network and looks for no proxy |

**Each thing sent is recorded** with what went, where, when and from which chat, and appears in Activity (section 4.8):
each call's stored record now has its time, and a link opened is kept with the chat. The record is private data like any
other, and is deleted with its chat.

**Checked by** tests on the gate, the web reader and the summary of what was sent, each with a scripted transport or
stored record, and by the page's tests of the sheet's and the question's words. The sheet, the question and the first-run
press are checked in the window on Windows and macOS; on Linux the code and its tests run in WSL, and the window is
unverified. **Not built yet:** the conformance test of the vision's step 4, which drives a whole turn with no approval
through a scripted transport.

**Outside what Mila can see:** a file written into a folder a sync client watches, and text copied to a clipboard the
system syncs (`../../Notebooks/MilaVisionEvidence.md` 4.4). Public wording of the promise must not claim otherwise.

## 6. Mila works on the structure

The app's own tools, offered in every chat. What each does to the workspace is `AssistantWorkspaceNodes.md` 5.2's; which
run unasked is 5.6's table.

| Tool | What it does |
|---|---|
| `make_project` | Makes a project, for this chat's work or to hold other work |
| `change_project` | Changes a project's name, purpose, instructions or what holds it |
| `rename_chat`, `delete_from_workspace` | Rename a chat; delete a project or a chat |
| `note_understanding` | Rewrites the project's *What Mila understands* (5.6, 8) |

There is no tool that moves a chat into a project: a chat has one context, and is a project's when it was begun there or
the project was made from it (`AssistantMasterSession.md` 4.2).

- **The guidance is in the system prompt:** a question, a discussion or a rough idea needs no project; work that goes on
  beyond the conversation, or needs files, belongs in one.
- **A project is named for the thing being made or done,** in the person's own words, never for the language, tools or
  method: asked for "a simple c++ helloworld project", a model offered "C++ 23 Exploration", and later "C++ 23 Modules"
  (walks of 2026-11).
- **Every project Mila makes and every change is an event,** and a project Mila made can be undone from the overview until
  the next change.

## 7. A project's plan

**A project has one plan** (2026-12-26), saved in its `.mila` and worked on by any of its chats: `AssistantMasterSession.md`
4.4 decides it, and the long session that works through it. A plan stored in a chat before then stays readable there.

- **`make_plan`** gives the steps, two or more, and starts the first; **`update_step`** marks them; **`change_plan`** changes what
  is left, keeping what is finished; **`read_plan`** reads it. All run unasked: a plan reaches nothing, and each file it changes
  and command it runs is asked through the gate as before.
- **One call a step.** A step marked done or skipped starts the next, and closes every earlier one still open as done, its
  result naming them. Before that, a model with three steps to catch up on repeated "I'll mark 6 as done. Then 7 as done."
  for about 16,000 tokens until it was stopped. The cost: the plan says what the model implied rather than what it checked.
- **When there is a plan:** for work of several steps in a project. A question or a discussion has none.
- The result that finishes a plan asks for the project's note.

*Not built:* a finished plan worked through again as a new run beside the old one. When the library has tasks
(`../../Agents/AgentTasks.md` 8), a worker's run of a step is a task and its record the trace.

## 8. The store

The session owns it (`MilaAssistant.md` 6.3), so every window sees the same work. Where things are kept is decided in
`AssistantProjects.md` 10.1; this is the layout as built:

```
<the Assistant area>/            the workspace; one per person
    Chats/<chat id>.json         each chat, with "project" (its context, or null), "project_sessions", "exposure"
                                 (what it read from outside) and each call's time
    Projects/<project id>/
        project.json             a snapshot rebuilt from the journal (AssistantWorkspaceNodes.md 4)
        understanding.json       the clean note and the marked one, each a record
        suggested.json           instructions Mila suggested, while they wait
        history.jsonl            the project's journal, one entry a line
    Commands/<id>/, Programs/<id>/
                                 the homes of a project's commands and of the programs its builds made
                                 (../../Agents/ContainedPrograms.md 4.7)
    activity.jsonl               the Workspace's journal
    person.json                  what Mila knows of the person (AssistantPersonRecord.md)
    settings.json
<the project's own folder>/      chosen when the project is made
    .mila/                       its plan and its history; closed to commands and to the file tools
    App/, Data/                  its app and its records (AssistantProjectApps.md)
```

| Platform | The Assistant area |
|---|---|
| Windows | `%LOCALAPPDATA%\Mila\Assistant` |
| macOS | `~/Library/Application Support/Mila/Assistant` |
| Linux | `$XDG_DATA_HOME/mila/assistant`, else `~/.local/share/mila/assistant`, its folders' names in lower case |

**Each Mila program keeps its own area of the person's Mila folder** (`Mila/Assistant`, `Mila/Server`, `Mila/Store`): the
window's Electron data is `Assistant/Window` (MilaAssistant.md 6.2), the model store is `Store` (ModelDistribution.md), and
Chat's settings are its `Chat` area (ChatConfiguration.md 7). The folder and an area's name come from the library,
`resolveMilaFolder()` and `resolveMilaArea()`.

**A project's name, purpose and instructions** reach a chat in the app's turn, before the person's message, and **its notes and records** through the
model's own calls (`AssistantWhatTheModelIsTold.md` 4). Neither is ever in the system prompt, which is the same everywhere (`AssistantMasterSession.md` 4.1).

**Every lasting thing Mila derives is a record of one shape** (*proposed*, the vision's section 6), so `search_chats`, the
drawers and deletion read one form:

```
{ "id", "kind", "made",
  "source":       { "kind": "person|app|model|web|search|file|command|chat", "ref", "when", "author" or null },
  "may_direct":   false,
  "may_leave":    "ask",
  "derived_from": [ the records, chats or calls it rests on ],
  "exposed":      true or false,
  ...its own fields }
```

**One layer owns the files** (`Apps/Assistant/Session/Src/Store/`): nothing else opens them, it deals in whole records, and it
never puts content in a file's or folder's name, so encrypting them would change one place. `settings.json` holds no
conversation content and stays the settings file's. The search key is in the operating
system's credential store on Windows, macOS and Linux (`MilaAssistant.md` 3.7).

**Encrypting what is at rest** is undecided (2026-12-27). `AssistantStoreProtection.md` holds the proposed design, which
replaced the one written here on 2026-11-19. One question of that design is this document's: whether *Search* (4.11)
reads sealed files whole or keeps an index, which would need sealing too.

**Deleting is designed in** (*proposed*; the vision's *see, trace, delete*):

- **Deleting a chat or source removes what was derived from it.** A finding left with no source goes. A finding with
  others loses that one.
- **An understanding is cleared** when something it was drawn from is deleted, because a paragraph cannot be unmixed. Mila
  writes it again at the next turn that needs it.
- **Events are appended in ordinary work.** A deletion rewrites the file: an event that names what went keeps its kind and
  time, and loses the name and text.
- **A file in the person's folder is never touched.** The question before deleting says so, and the file's record goes.

- **A creation is read from the call that wrote it** (`write_file`, `edit_file`), and there is no
  `creations.json`: the stored call keeps `written` (`location`, `sha256`, `size`, `modified`, the file as the write left
  it), `model` and `step`. A file changed outside Mila is noticed when its drawer opens or the conversations are listed,
  by size and time and then its digest; Mila never watches the disk.
- **Ids** are made as the conversation store makes them, `project-<UTC time>-<hex>`, and are folder names only when made
  of those characters.
- **Chats of an earlier build** in `Conversations` are left unread (`AssistantMasterSession.md`, decision 12).

## 9. Findings, and links if they are ever needed

*Not built, and in no release. The journal's envelope (`AssistantWorkspaceNodes.md` 3) is where a finding would be written: a
model's entry with its standing and what it rests on. What follows is the first proposal.*

**Findings**: `record_finding` (`text`, `sources`: pages or files read in this chat) runs without asking, since it changes
nothing outside Mila, and the app refuses a source the chat's stored calls do not show it read. From an exposed chat the
finding waits for the person (section 5.6). The person adds, edits and removes findings in the project. A project's
understanding and findings reach each new chat as section 5.6 says, the newest first, within a share of the context the
app sets and the context ring counts.

**Links between projects are held back** (*proposed*). Round 2 had a link join two projects as *related to*, *depends on*,
*derived from*, *part of* or *supersedes*, through `link_projects`. The vision puts a graph of relationships after
records that already exist, because a local model's errors would become stored facts. So no link, tool or `relations`
field is built until real use asks for one, and then it points at its evidence and can be deleted.

## 10. What is stored

The messages between the page and the session are `MilaAssistant.md` 4's. This section holds the stored shapes behind them.

**A chat** (`Chats/<id>.json`, `MilaAssistant.md` 6.3): `project`, its context's id or null; `project_sessions`, the work it did
in each project; `exposure`, what it read from outside (5.6); and `links_opened` ([{`url`, `time`}]). A stored call has `time` and
`exposes`, and by its kind:

- A write: `written` ({`location`, `sha256`, `size`, `modified`}, or null when the file could not be read after it), `model`
  and `step`, the plan step in progress or null.
- `open_place`: `went` ({`place`, `text`}).
- `make_project`: `offer`, the record of what it did (`kind` `project`, `state` `accepted`, then `undone`, `name`, `purpose`,
  `chats`, `project`, `time`, `decided`). The field keeps the name it had when a project was offered on a card; a chat
  stored before 2026-11-28 may hold other states, drawn as not made.
- `change_project`, when it suggested instructions: `offer` ({`kind` `instructions`, `id`, `project`, `name`, `state` `waiting`, `used`, `declined` or
  `replaced`}), without their text.
- `note_understanding`: `note` ({`id`, `state` `current` or `marked`}); `read_project_notes` and `read_marked_notes`: `given` ({`id`,
  `derived_from`}, or null when there was no note). A chat stored before `0.21.0-dev+246` may hold calls with `placed` true, which the app
  made and the transcript leaves out.

**Call ids are a chat's own:** a chat opened again numbers its calls on from the highest it holds.

**A project's note** (`Projects/<id>/understanding.json`): `v` 2, `current`, the clean note, and `marked`, the one that rests on
outside content, each a note or null. A note is section
8's record: `id`, `kind` `understanding`, `made`, `source` ({`kind` `model`, `ref` {`conversation`, `call`}, `when`, `author`
null or `person` once edited, `model`}), `may_direct` false, `may_leave` `ask`, `derived_from` ([{`conversation`}]: the chat that
wrote it and what the note it was given rested on), `exposed`, `summary`, `questions` ([text]), `next`, and `edited` where so. A note replaces the whole of its own kind, so one from a chat that
has not read what it would replace is refused, its result naming the tool to call first; a note the
person edits takes a new id, so a chat that read it before must read it again. A file of version 1, where one note was `waiting`, is sorted once, at the
session's start: a note that cannot be shown to rest on typed words alone becomes the marked one.

**Suggested instructions** (`Projects/<id>/suggested.json`): `id`, `instructions`, `made`, `conversation` and `exposed`, gone once the person has used or
declined them, written instructions of their own, or deleted the chat. A project whose instructions came from one holds `instructions_from`
`mila`, so the app can say whose they are.

**The project's record and the journal** are `AssistantWorkspaceNodes.md` 3, 4 and 10's.

## 11. Questions

### All decided. A and D to H: 2026-11-18, each as the recommendation below

A. **May Mila file a chat into a project by itself?** The question went with the thing it asked about: a chat has one
   context, and is a project's when it was begun there or the project was made from it (`AssistantMasterSession.md` 4.2). Mila
   makes a project on the person's yes in words (5.4).

B. **No activity cards.** *Decided, option 1:* Mila Assistant has no cards. It is general purpose and works with the
   person to do the work, and projects take on structure as they evolve. Every chat is offered every tool, and each grant is asked for when the work first needs it (section 5.5).
   Not chosen: Mila choosing a chat's tools from its first message, which `MilaAssistant.md` 3.1 had rejected as "a
   model call before the first token, or a guess".

C. **More than one workspace.** *Decided: for now there is one workspace for the person.* The
   sidebar names the workspace and switches nothing, and the store has no level above it (section 8). More than one is
   a later decision, and would be a folder per workspace with the person's settings and the model outside them.

D. **How is a suggestion answered?** In words, in the conversation (2026-11-28, 5.4); the overview shows only what was made.

E. **Does reading the person's own files expose a chat?** The vision leaves this open (section 8; its question 2).
   Taken as yes to begin with, since a file may have come from anywhere. The cost, a question for each write after the first
   read, was met in the walks and answered for the project's own folder by rule 1's exception (5.6).

F. **Do the mark and its enforcement belong in `Mila::Agents`,** with the store and connectors in the app? Recommended:
   yes, so the gate can read the mark and a developer can build the same thing. This amends `../../Direction/Direction.md` 6.4 (the
   vision's question 4).

G. **Does a folder start read-only?** A project's own folder starts at *Read and change* (5.5); any other source starts
   read-only.

H. **Does a note from an exposed chat wait for the person?** No. It is kept beside the clean one, which it never replaces, and read only by a chat
   that is marked for it (`AssistantWhatTheModelIsTold.md` 5.1). Waiting left a project's notes stale until the person had read each one.

### Open

I. **May the person set aside a change on disk?** (Phase 8.) A file Mila wrote and the person then edited stays
   under *Mila noticed* for as long as it differs from Mila's last write, though the change was theirs. Proposed: a
   *That was me* on the card and in the drawer, stored on the chat as the digest the person accepted, so a later change
   is noticed again. Not built until decided.

### Carried, with answers

1. *Is everything in a project?* No: a chat needs no project, and a workspace may be chats alone.
2. *Does a project own one folder?* Exactly one, its root, chosen when it is made (`AssistantProjects.md` 2).
3. *What a project holds:* chats, instructions, understanding, what was made, its plan, its app and its data.
4. *The first run:* makes no project; the setup's chat ends with the setup (`AssistantOnboarding.md` 4.4).
5. *Deleting a project:* asked, *Keep its chats* the default; its folder never touched.
6. *Who writes What Mila understands:* Mila, through `note_understanding`, in a turn that changed it, before its reply,
   and again when a plan's last step is done; the person can edit it. From an exposed chat it is kept apart (question H). What a
   chat's end does for it is `AssistantProjects.md` 7.2's.
7. *Work under way while the person is elsewhere:* workers (`AssistantMasterSession.md` 4.3). *With the window closed:*
   undecided.

## 12. Phases

Numbers are kept, since commits and other documents cite them. What each was checked with and what was measured is in the
journal. **On macOS and Linux:** the phases below ran on Windows and the Mac, and their tests in WSL; the window on Linux is
unverified. What came after them on Windows alone is in `AssistantMasterSession.md`'s and `AssistantProjects.md`'s phases.

| Phase | What | State |
|---|---|---|
| 1 | The overview's data from the stored chats | Built (`0.21.0-dev+147`) |
| 2 | The window's shell | Built (`+149`); its look since revised by eye |
| 3 | General-purpose chats (5.5) | Built (`+150`) |
| T1 | What leaves, and what Mila can reach (5.7, 4.12) | Built (`+155`) but for the conformance test through a whole turn |
| T2 | The mark, and one store (5.6, 8) | Built (`+156`, `+157`) |
| 4 | Projects | Built (`+158`); a project's folder is `AssistantProjects.md`'s since |
| 8 | What was made and where it came from (4.9) | Built (`+159`); setting aside a change the person made is question I |
| 5 | Going somewhere, and finding things by asking (5.2) | Built (`+160`), measured |
| 6 | Mila proposes structure (5.4, 6) | Built (`+161`), revised 2026-11-28 to asking in words; the revision not measured |
| 7 | What Mila understands (5.6, 8) | Built (`+162`), measured |
| 9 | Plans kept by the project | Superseded: a project's plan is `AssistantMasterSession.md` 4.4's |
| 10 | Findings (9) | Not built, in no release |
| 11 | Work while you are elsewhere | Superseded: workers are `AssistantMasterSession.md` 4.3's |

Calendar, mail and acting on them are connectors (`AssistantProjectApps.md` 6), each a source in section 4.12.

## 13. Relationship to other specs

- **`MilaAssistant.md`** is the application's top document: every feature and the spec that decides it, the session, the
  messages, Settings.
- **`AssistantMasterSession.md`**, **`AssistantProjects.md`** and **`AssistantWorkspaceNodes.md`** decide the parts the head of this
  document names.
- **`AssistantOnboarding.md`** 4.2 is this design's rule on contacting the publisher.
- **`../../Agents/Compaction.md`** must keep a chat's mark (section 5.6).
- **`../../Agents/ToolCalling.md`** owns the gate every call passes through and the grant.
- **`../../Direction/Direction.md`** 6.4 is why projects, creations and findings are the app's.
- **`../../Direction/MilaVision.md`** is where this design is going: a personal assistant for a person's digital life, of
  which projects are one part.
