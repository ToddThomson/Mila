# Mila Assistant Interface: Journal

How `AssistantInterface.md` was designed and built, in dated entries, with what each phase was checked with and what was
measured. It decides nothing; the spec does. The entries of November 2026 were written as each phase was decided and
built, and were moved here unchanged on 2026-12-27; names in them, such as `move_to_project`, `propose_project` and the
`Conversations` folder, are of their time.

## 2026-11-16 to 2026-11-18: three rounds and a prototype

Round 1 set out projects, processes and creations around a home screen and a sidebar of conversations. Round 2 was the
layout reached through a working prototype the same afternoon, iterated on the Mac: a sidebar, a workspace overview,
projects that open on their summary, chats that need no project, and Mila as a bar at the foot of one pane. Round 3 held
everything not yet built to `MilaVision.md`: what content may cause, what leaves the computer, and what Mila can reach.

## The decisions of each phase, as they were made

### 2026-11-19: phase 4, projects

*New project* is a sheet until phase 6 (4.1); a project's state is read from its chats' records (4.1); the session is
given the workspace folder, which on macOS moves to `~/Library/Application Support/Mila` (8); one project folder is held
by each of its chats from the start, several are chosen among, and the project's access is where a chat starts (10);
instructions are stored and not shown until phase 7 (8); and the session's and the store's bodies move to implementation
units before any of it is built (12).

### 2026-11-19: phase 8, what was made

**Phase 8's decisions:** what was made is read from
each chat's stored calls, with no `creations.json`, so a chat moved between projects takes what it made with it and a chat
in no project has its own (8); each write's call keeps the file's SHA-256, size and modified time after the write, the
model and the plan step then in progress, and a chat stored before has these as *not recorded*; a file is compared with
its last write by size and time first and hashed only when those differ, when its drawer opens and when the overview is
drawn; *what Mila read first* is the calls that read before that file's first write in the same chat, each with whether
it read from outside; the drawer shows a text file's contents up to a limit, markdown drawn as markdown, and the page
names a creation by its chat and path, never by a path alone; nothing is written into the person's folders (*Keep*,
which kept a reply as made, was taken out 2026-12-01); and *Made* opens from a project's figure and section, Search, a file
written in a chat's transcript, and Activity, where a file written is shown at its call's time.

### 2026-11-20: phase 5, going somewhere by asking

**Phase 5's decisions** (and after the measurement: the prompt's two passages reworded, the file tools offered only once a chat holds a
folder (5.5), and a call its grant refused exposing nothing (`../../Agents/ToolCalling.md` 3.3)): `open_place` opens the
workspace, *All projects*, *All chats*, Activity, *What Mila can reach*, or a project or chat named in words, and *what
did Mila make here?* opens the project (5.2); names are matched as Search matches them, every word and case folded, an
exact name winning and projects before chats, with up to five returned when several fit; its result says what the place
shows, a list's names and states up to twenty, as the app's own words; in an exposed chat several matches return no
names and the window asks the person to choose, as `request_folder`'s picker does; asked inside a whole chat, the pane
goes there and the chat rises over it, keeping one call and one line; a tool's result may name its own origin call by
call, in `Mila::Agents` (`../../Agents/ToolCalling.md` 3.3), so a `search_chats` match exposes a chat only when it came from an
exposed one; `search_chats` reads the person's messages and Mila's replies in every other stored chat, never a call's
result, up to eight matches newest first; a chat's folder is searched by `find_files` and `search_text`, which the
prompt points to, so `search_chats` has no folder search of its own; and both tools are measured on Gemma 4 12B Q4_0
before they are offered by default.

### 2026-11-21: phase 6, offers

**Phase 6's decisions:** an offer is
never a gate approval, so `propose_project` runs, returns that it was offered, and the person's answer reaches the session
as `suggestion.decide` (with the name as edited) from the card or from words, and the library is not changed (6, 10); it
gathers the chat it is called in and chats named by title or words, matched as `open_place` matches, and names that match
nothing are told back to the model, so the app groups nothing itself and a chat is *seen as belonging together* when it
is in an open suggestion (4.3); an offer lives on the call that made it, in the stored chat, with its state, and the
overview reads it from there, with no `suggestions.json` (8); the person's next message after an offer is read by app
code, a bare acceptance or refusal taking or declining it (since 2026-11-25, answers of one kind together count, *No
thanks, not now*; `AssistantOnboarding.md` 4.4, round 12), ~~being stored in the chat with the app's line and starting no
reply~~ -- *revised 2026-11-26, since the app's final line read as confusing: the app still does what
the answer says, then places its own call, `offer_answered`, in the turn the answer begins, whose result is what was done,
and Mila replies in its own words and goes on; with no model resident the app's line is kept as before* -- and anything else closing it undecided, after which it stays on the overview as a card until answered there
(5.4); in an exposed chat the offer is drawn in the transcript with *Make the project* and *Not now* and words do not
count, and elsewhere it has no buttons; `move_to_project` moves only the chat it is called in and only a chat in no
project, is an offer the first time for each project and after the person's first yes for that project runs and is
said, that yes read from the project's history, and is asked through the gate every time in an exposed chat; a project
made from a suggestion is undone from the overview until the person next changes it or makes another, its chats going
back where they were and its folders untouched, and *keep it separate* as the next message undoes a move; a proposal
whose chats are all in a declined suggestion is refused in code; the sidebar's *New project* raises the bar to tell Mila
what the project is for, and the sheet moves to *All projects*; suggestions made, declined and undone are events; and
both tools are measured on Gemma 4 12B Q4_0 before they are offered by default.

### 2026-11-21: phase 7, what Mila understands

**Phase 7's decisions:** a project's note is kept in
its `understanding.json`, not on the call that wrote it, since it outlives that chat and the person edits it; each note
is a record whose `derived_from` is the chat that wrote it and whatever the note that chat was given rested on, so
deleting any of them clears it, and moving a chat out does not (8); a project holds at most one waiting note, a newer one
from an exposed chat replacing it and one from a chat not exposed becoming current beside it; the person edits or clears
the note in place, and an edit keeps the mark of what it was drawn from; the note reaches a new chat after the person's
first message as a call the app places, for which `Mila::Agents` gains a way to respond with a program's own calls after
the message, their results taking the gate's one path for what a result exposes (`../../Agents/ToolCalling.md` 3.3), each family's
prompt rendered both ways first; the person's instructions end the system prompt and notes never go there, and a chat
moved into a project is given the instructions from its next turn and no note; `note_understanding` is offered only in a
chat in a project; its lengths are limited and a note over them refused back to the model, the limits starting at about
1,200 characters of summary, five questions and one sentence of *Next*, and set from the measurement; the action beside
*Next* comes from the app's own records, never the model's words; a waiting note is under *Needs you*, counted in
*Waiting on you*, and answered by *Accept* and *Decline* on the project's page; the summary shows *What Mila understands*
beside *Next* and the project's *Instructions*, edited in place, and the placed call is one quiet line in the transcript;
and `note_understanding` is measured on Gemma 4 12B Q4_0 before it is offered by default. After the real runs and the
measurement: a note is refused from a chat that has not read the project's current
note, and told to read it first, since a note replaces the project's whole and a chat never given it dropped what it
held; a note the person edits takes a new id, so a chat that read it before must read it again; and every chat in a
project has the project's name and purpose at the end of its system prompt, its instructions after them, since a chat
in a project with no instructions asked which project it was in.

### 2026-11-28: phase 6 revised, and walks 9 to 12

**Phase 6 revised: Mila decides with the person.** The model makes decisions with the person; the app is involved only
where a mechanic belongs in the path. In a test the same day Mila called `propose_project` and replied "I've suggested a project... Once you've decided, we can get started!", asking
nothing; the reply *That sounds good* was not one of the acceptances app code knew, so nothing was made and Mila, told
nothing, called `offer_answered` itself, wrote that the project was started, and typed its plan instead of proposing it.
So Mila asks in its own words and the person answers in theirs, which Mila reads; on a yes Mila calls `make_project` or
`move_to_project`, which do what they say at once. Nothing reads the person's words but the model, and the app is in
the path only where a mechanic belongs there: the gate's question in a chat that has read from outside (5.6), the
record of what was made and the overview's *Undo* (4.3), and the folder picker (5.5). Gone with it: the offer as a
record waiting on an answer, `Assistant.OfferAnswer`, `offer_answered`, `suggestion.decide`, the overview's card of a
suggestion waiting and the dashed mark of chats seen together, and the refusal of a project for chats the person
declined one for, which only the app's reading of a *no* could know. Sections 4.3, 5.3, 5.4, 5.6, 6, 10 and 11 say
what replaces each.

**Walk 9, the same day:** Mila asked *Would you like to create a project for "simple c++23 project to output
'Hello World!'"?*, which was thin, since the offer it replaced had said what a project would do; and the chat was
listed as *Okay, let's start a simple c++23 project to output "Hello*, the app's cut of the first message with nothing
to say it was cut. The sidebar was also fixed in width and impossible to close. So the question names the project
in a few words and says what a project keeps (5.4), Mila names each chat (4.7), and the sidebar is resized and folds to
a rail of icons (4.1, 4.10). Walk 11 made a project in the sidebar a container of its chats, with the open chat's
project marked, and each list shown and hidden from its heading (4.1).

**A project is its root folder** (after walk 12: a project has a root directory and is driven by its
files, with git built in). `AssistantProjects.md` designs it: one root per project,
history of every change in it with restore, the Project Explorer showing the root, and two dock sites, left and right,
that the sidebar and the explorer move between. The same evening it gained a chat's lifetime (a chat in a project is a
session that ends, and its end updates the project) and the project's timeline of chats. It is in v0.21.0, and it
replaces this document's project folders:
4.1's *Files* group, 4.5's *Folders*, 5.5's project folder, section 8's `folders` and 11's carried answer 2. Each of
those says so where it stands; where the two disagree on a project's folder, its history or the window's sites,
`AssistantProjects.md` decides.

## The phases as built, and their checks

1. **The overview's data, from today's records** (built). Each conversation's summary in `conversations.list`; the
   page's sections. Checked: page tests 87/87, session tests 28/28, the real session's list over stdio, the screen over
   the mock at both widths in both themes.
2. **The shell, on today's conversations.** The sidebar (4.1) without projects, the bar (4.2), the overview (4.3) as a
   workspace of chats, *All chats* (4.6), a chat with the pane to itself (4.7), *Activity* (4.8) from what the store can
   say today (chats started, files written, plans approved and stopped), Search (4.11), narrow windows (4.10), and the
   Mila bar with its rising conversation (5.1). Clicking takes the person everywhere; asking does not yet. Replaces
   `MilaAssistant.md` 3.3 and 3.4. Built (`0.21.0-dev+148`, `+149`). The activity cards went here rather than at phase
   3 (2026-11-16): until phase 3 the bar starts *Ask & Explore*, and a conversation stored
   in another activity opens with its tools and folder. Checked: page tests 91/91, window tests 5/5, session tests
   31/31 (`x64-claude-verify`, every target built); the mock at 1280x800, 900 and 860 px in light and dark, with no
   console error and nothing scrolling sideways; the real session's `conversations.list` over stdio after a turn on
   Gemma 4 12B FP4, and the window on the real session with the same model, in a scratch store: setup, a turn risen
   over the overview, lowered, Activity, and the chat opened whole. Not yet: a look on the Mac.
3. **General-purpose chats.** Section 5.5: every tool in every chat, `request_folder`, the merged rules, one system
   prompt, stored conversations opened as general chats. The measurement of 5.5 comes first, and decides each model's
   default. Replaces `MilaAssistant.md` 3.1. Built (`0.21.0-dev+150`) after 5.5's measurement on Gemma 4 12B Q4_0.
   Checked: session tests 35/35, page tests 92/92 (mock scenario 14, Mila asks for a folder), window tests 5/5, every
   target built in `x64-claude-verify`; scenario 14 over the mock at 1280 and 900 px in light and dark; the real session
   over stdio on Q4_0 in a scratch store: a chat asked about a project, Mila asked for a folder, was given one, listed
   and read it, and answered. On the Mac (packaged, Q4_0) the same question was answered without files, since no folder
   could be granted there then. *Built 2026-11-17 (`0.21.0-dev+152`):* the grant's macOS file checks
   (`../../Agents/ToolCalling.md` 3.4); the session on the Mac, staged, over stdio on Q4_0: asked what was in its project folder,
   Mila called `request_folder`, was given a folder, listed it and read `notes.txt`. **Not done:** the same through
   the window's open panel on the Mac, and a chat reopened with its folder after the app restarts (`../../Agents/ToolCalling.md`
   3.4, *Not measured*); `request_folder` measured on questions needing no files; every model's final run; the window
   on the real session.

The rest, in the proposed order:

- **The prototype's next round** is set aside: T1 is judged in the real app on the Mac (2026-11-18). The
  prototype's example work and chat kinds are still to be brought up to this design when it is next used.
- **T1. What leaves, and what Mila can reach** (the vision's steps 2 to 4). Section 5.7; folders read-first (5.5); section
  4.12 for folders and what a chat was allowed; each call's time stored, and *Sent from this computer* read from the
  stored calls. *Built 2026-11-18 (`0.21.0-dev+155`).* Checked: page tests 103/103, window tests 9/9 and session tests 36/36 on
  Windows and macOS; the gate, web reader and client tests on both; every screen over the mock in the window on Windows,
  whose network log held no proxy lookup in 25 s where it held four before; and on the Mac, through the packaged session
  on Gemma 4 12B Q4_0, a folder given read-only, the first write asking to change it and then landing, and a page read
  offered only *Allow once* and *Deny*. On Linux nothing was run for this phase. **Not done:** the conformance test through a whole turn, a question
  that says which chat content led to it (T2), and asking before a gated model's download uses the person's account.
- **T2. The mark and one store** (the vision's steps 5 and 7). The source of each tool result and section 5.6's mark
  through the gate, storage and compaction; the store layer of section 8 with conversations behind it; the search key in
  the credential store; the encryption design written. Done when section 5.6's tests pass. *Built 2026-11-19
  (`0.21.0-dev+156`):* the mark in `Mila::Agents` (`../../Agents/ToolCalling.md` 3.3); the session's own tools declared as its own
  answers; `exposure` and each call's `exposes` stored and read back; the question's *This chat has read* and *You did not
  write this address* (or search words); the search key in the credential store, with `search.json` moved in once; section
  8's encryption design, proposed. Checked on Windows: the gate and session tests (138 with the grant's and the file
  tools'), the mark through a compaction and a change of model on Gemma 4 12B, the session's 40 (the key kept, replaced
  and removed in Credential Manager), the page's 106, every target built in `x64-claude-verify`. *Finished 2026-11-19
  (`0.21.0-dev+157`):* the macOS and Linux key stores built, which found two defects Windows could not (the keychain
  wrapper had no move, and libc++ has no `std::chrono::parse`, so a stored time is read by hand), and a third in the
  build: libsecret brings `-pthread`, which Clang refuses against a `std` module built without it, so on Linux the
  module and every importer are built with it (`cmake/StdModule.cmake`). The mark's tests with their checks removed one
  by one: 22 mutants, each failed by a test but one that cannot differ from the code (an allowance checked after it
  is withdrawn); three survivors first, so the gate's read test now reaches files, the file tools' test checks where
  each result comes from, and the agent's tool events are checked to say whether a call exposed the chat. Mila Chat's
  console says what a chat has read, and offers *for this conversation* only where the gate honours it. Mock scenario
  15, a page that tries to direct Mila. Checked: Windows, the gate, session, file and agent tests (170, the agent's
  on Gemma 4 12B), the session's 40, the page's 107, every target built; Linux (WSL, CPU-only), the library's 116 and
  the session's 40, the key kept, replaced and removed in a Secret Service keyring; macOS, every target built, the
  library's 117, the session's 39, the page's 106; scenario 15 in the window over the mock at 1280x800 and 900 px in
  light and dark; the real session over stdio on Gemma 4 12B FP4 in a scratch store: a chat asked to read and change
  `notes.txt` asked for a folder, read the file and asked to edit it with *Allow once* and *Deny* only, saying what it
  had read; the stored chat kept the three sources and each call's `exposes`; reopened in a session started again, its
  next edit was asked the same way. **Not done:** the macOS key store in the login keychain, which SSH cannot reach
  (`~/mila-work/keychain-test.command`, run once at the Mac); the window on the real session; Chat's prompt run live
  (built on Windows and macOS); a note waiting for the person (5.6) has nothing to wait on until phase 7. A failed call
  still exposes a chat (filed).
- **Phase 4. Projects** (the vision's step 8). The store's `Projects/`, its records and its events; the sidebar's
  projects; *All projects* (4.4); a project's head, glance and chats (4.5); *New project*; moving a chat by its menu; the
  overview's projects; a project's folders as sources (section 10); deletion as section 8 says. Built in this order:
  (a) `Assistant.SessionProcess` and `Assistant.ConversationStore` keep their bodies in `Implementation/`, by CLAUDE.md's
  rule for a plain class, moved unchanged and checked before anything else changes; (b) the workspace folder (section
  8); (c) the project store, `history.jsonl` and `activity.jsonl`, and section 10's messages; (d) the page; (e) mock
  scenarios, then the real session. *Built 2026-11-19 (`0.21.0-dev+158`)*, as sections 4.1, 4.5, 8 and 10 record: the
  store layer is `Assistant.StoreFile` (whole-file writes and records a line), `Assistant.WorkspaceFolder`,
  `Assistant.ConversationStore`, `Assistant.ProjectStore` and `Assistant.EventLog` (since 2026-12-09 `Assistant.Journal`,
  `AssistantWorkspaceNodes.md` 3), in `Apps/Assistant/Session/Src/Store/`; the
  page's projects are `views/projects.js` and `views/new-project.js` over `state.js`; mock scenario 16 is a workspace
  with three projects. Checked on Windows: the session's tests (55, the store's 15 new), the page's 122 and the window's
  9, every target built in `x64-claude-verify`; the session over stdio with no model (a project made, a chat moved in, a
  folder given and held by a new chat at the project's access, narrowed and taken back, the project deleted keeping its
  chats, a deleted chat forgotten in the history); scenario 16 in the window over the mock at 1280x800, 900 and 860 px in
  light and dark, with no console error, nothing scrolling sideways and no network request; and the real session over
  stdio on Gemma 4 12B FP4 in a scratch workspace: a chat begun in a project of one folder read `notes.txt` with no
  folder question and its first write asked to change files there; after the project was set to *Read and change*, the
  next chat's write asked without that step; both chats stored with the project. Linux (WSL, CPU-only, where the session
  process is not built without a GPU backend): the session's tests and the page's. macOS: the session and its tests
  built and passing, the page's tests, and the same stdio check against the Mac's session, whose default workspace is
  now `~/Library/Application Support/Mila`. The key store's test skipped on both, which needs a keyring the run could
  not unlock (no display in WSL, SSH on the Mac). **Not done:** the window on the real session; Q4_0 on the PC (it has FP4 only); the prototype.
- **Phase 8. Made and where it came from.** The creations index, digests, the *Made* drawer (4.9), *Keep* under a reply.
  First because it uses the records and asks nothing new of a model. *Built 2026-11-19 (`0.21.0-dev+159`)*, as sections
  4.3, 4.5, 4.8, 4.9, 8 and 10 record: `Assistant.Creations` reads a chat's creations from its calls and compares a file
  with the disk; the page's drawer is `views/made.js`; mock scenario 17 is scenario 16's workspace with files written in
  a plan's step, one changed since, and a reply kept. Checked on Windows: the session's tests (64, the 9 new ones
  `Assistant.Creations`'), the page's 130, the session and its tests built in `x64-claude-verify` (the window's code is
  unchanged); scenario 17 in the window over the mock at 1280x800, 900 and 860 px in light and dark, with every check
  passing, nothing scrolling sideways and no network request; and the real session over stdio on Gemma 4 12B FP4 in a scratch workspace: a chat
  in a project read `notes.txt` and wrote `summary.md`; the list said it was the same on disk at its write's time; its
  drawer named the model, the two reads before it and the file's text as markdown, and the stored digest is the SHA-256
  of the bytes written; after the file was changed by hand the list and drawer said *changed*; the reply was kept and
  opened as a reply. The first such run ended with no file, the model sending `path:="."` and calls not understood, as
  it did in phase 4's run; the second wrote it. macOS: the session and its tests built, 63 passing and the key store's
  skipped as before, the page's 130, and the same stdio run against the Mac's session on Gemma 4 12B **Q4_0**, with
  the same results. Linux (WSL, CPU-only, where the session process is not built without a GPU backend): the session's
  tests, 63 passing and the key store's skipped (no display to unlock a keyring), and the page's 130. **Not done:** the window on the real session; a write during a
  plan step on a real model (the step is checked by the tests only); setting aside a change on disk the person made
  (section 11, question I).
- **Phase 5. Going somewhere, and finding things by asking** (the vision's step 9). `open_place` first, then
  `search_chats` over past chats, `turn.went` (5.2); measured before on by default. This is where a person first feels
  the vision: *find the invoice from six months ago*. A folder is searched by `find_files` and `search_text` (phase 5's
  decisions). *Built 2026-11-20 (`0.21.0-dev+160`)*, as sections 5.2 and 10 record, with `ToolResult` in `Mila::Agents`
  so a result names its own origin (`../../Agents/ToolCalling.md` 3.3). Checked on Windows: the gate's tests with two new ones
  (a result in the program's words exposing nothing from a tool declared Outside, and one from outside exposing from a
  tool declared the program's own), the file, page-reader and grant tests, 137 with one skip for case; the agent and
  session tests on Gemma 4 12B, 99 with Llama's two skipped (its install predates `architecture_version`); every target
  built in `x64-claude-verify`; the session's 85, 21 new; the page's 139, 9 new; mock scenario 18 in the window over the mock at 1280x800, 900 and 860 px in light and
  dark, with no console error, nothing scrolling sideways and no network request, which found the bar beginning a new
  chat in the project Mila had just opened (fixed: 5.2); and the real session over stdio on Gemma 4 12B FP4 in a seeded
  workspace: *Show me all my projects* opened them and answered from the list; *Open the garden project* opened it; two
  questions about earlier chats were found and cited; *my passport number* was said not to be found; in a chat that had
  read a page, *Open the calculator* asked the person to choose between the project and a chat, with no name reaching
  the model, and `search_chats` was asked about, its one match from a chat that had not read from outside exposing
  nothing. Once, after finding the tomatoes, the model also opened that chat unasked; in a later run the same request
  in the exposed chat went to `find_files` instead. macOS: the session, its tests and the library's built; the
  session's 83 with the key store's skipped as before, the gate's 123 with two skipped, the page's 139; and the same
  stdio run on Gemma 4 12B **Q4_0**, every turn right, the exposed chat's list of projects giving only how many, with Q4_0
  sometimes opening *All projects* before the project it was asked for. Linux (WSL, CPU-only): the session's tests, 83
  with the key store's skipped (no display to unlock a keyring), and the page's 139. **Not done:** every model's final
  run; the window on the real session. *Measured 2026-11-20* (5.2): talk-only questions 30 of 32 with no call, going somewhere 14 of 18, finding 8
  of 10, nothing to find 6 of 6, a choice between two places 0 of 2; and after the changes it pointed to (5.5, 5.2's
  two passages, `GrantRefusal`), 30 of 32, 18 of 18, 10 of 10, 6 of 6 and 2 of 2, so both stay in every chat's prompt.
  Checked again after them: the session's 85 on Windows and 84 with the key store's skipped on the Mac and in WSL
  (with the page's 139), the gate's
  with a new test (a refusal by the grant exposes nothing, a tool's own failure still does), the agent tests on Gemma 4
  12B, and every target built.
- **Phase 6. Mila proposes.** `propose_project`, `move_to_project` by question A, the overview's card and the
  answered-in-words offers (5.3, 5.4), undo. *Built 2026-11-21 (`0.21.0-dev+161`)*, as phase 6's decisions, sections 4.1,
  4.3, 6 and 10 record: `Assistant.Offers` and `Assistant.OfferAnswer` in the session, an offer kept on its call, the
  person's next message read by app code, `suggestion.decide` and `project.undo`; the page's card, the offer under its
  call, the app's line and the sidebar's *New project* asking Mila; no change to the library. Checked on Windows: the
  session's tests, 103, 18 new; the page's, 149, 10 new; mock scenario 19 in the window over the mock at 1280x800, 900
  and 860 px in light and dark, with no console error, nothing scrolling sideways and no network request, which found a
  card's name typed being lost to the overview's redraw (the name is kept apart from the redraw's state); and the real
  session over stdio on Gemma 4 12B FP4 in a seeded workspace: the kitchen chats offered as a project and *yes* making
  it with no reply, a project asked for declined by *Not now*, a chat offered into Garden and *yes* moving it, the
  offer in a chat that had read a page answered in the window only (*yes* went to Mila, whose `move_to_project` was
  asked about), and a plain question calling nothing. On FP4 the offer gathered only the quotes chat while Mila's
  reply said it held the worktops too, and asked to file a second chat into Garden it opened *All projects* instead,
  so the move made and said ran in the tests only; one run's reply ran over seven minutes after a `search_chats`
  result and was stopped (`../../Agents/RepetitionGuard.md`). macOS: the session and its
  tests built, 102 passing and the key store's skipped as before, the page's 149, and the same stdio run on Gemma 4
  12B **Q4_0** with the same results in the store: the offer gathered all three kitchen chats, searching for the
  worktops itself. There too the second chat for Garden drew no move but a wander through `search_chats`, `open_place`
  twice and a page it was refused, and after offering the carrots chat's move Mila said it had *added* it, before the
  person's *yes* moved it: the app's records were right and Mila's words ahead of them. Linux (WSL, CPU-only): the session's
  tests, 102 with the key store's skipped, and the page's. **Not done:** every model's final run; the window on the real
  session. *Measured 2026-11-21* on Gemma 4 12B **Q4_0** on the Mac, with the `0.21.0-dev+161` session (33 questions
  twice, each in a new chat deleted after it, 1,846 s of replies): talk-only questions 30 of 32 with no call (both misses
  `search_chats` on *How should I organise my notes about the garden?*, as at phase 5); a project asked for, offered 8 of
  8; chats that are one piece of work gathered 4 of 6 (both misses the worktops question, which found the earlier chat
  and opened it, offering nothing); a chat said to belong in a project offered into it 6 of 8 (both misses *This is for
  the calculator project*, which searched and opened places and moved nothing); and no project or move offered for a
  single question near the subjects 12 of 12. *Revised 2026-11-28* (5.4): `make_project` in place of
  `propose_project`, `move_to_project` moving on the person's yes, and `Assistant.OfferAnswer`, `offer_answered`,
  `suggestion.decide`, `turn.answered` and the overview's waiting card removed. Its checks are in the change that
  makes it; the measurement above was of the offers and is not repeated until asked for.
- **Phase 7. What Mila understands.** `note_understanding`, waiting notes, the project's summary and *Next* (4.5), given
  to each chat as section 5.6 says. *Built 2026-11-21 (`0.21.0-dev+162`)*, as phase 7's decisions and sections 4.5, 8 and
  10 record: in the library, `Agent::respond( message, placed )` and `ToolGate::runPlaced` (`../../Agents/ToolCalling.md` 3.3); in
  the session, `Assistant.Understanding`, the project's `understanding.json`, `note_understanding` and
  `read_project_notes` offered in a chat in a project, the person's instructions ending its system prompt, the note
  placed after a new chat's first message, `note.decide`, the person's edit and clearing, and a note cleared with a chat
  it rests on; on the page, the project's *Summary* and the waiting note under *Needs you*. Found and fixed in the same
  change: a call that changed what the chat is offered (`request_folder`, and now a move into a project) replaced the
  gate's tools while the gate was running one of them; the tools are now replaced once the call's result is in. Checked
  on Windows: the session's tests, 113, 10 new; the page's, 155, 6 new; the library's agent, gate and session tests, 137
  with Llama 3.1 8B's two skipped (its package predates `architecture_version`, `../../../BACKLOG.md`), among
  them a placed call answered from on Gemma 4 12B FP4 and Qwen 3.8 27B FP4; mock scenario 20 in the window over the
  mock at 1280x800, 900 and 860 px in light and dark, clean; and the real session over stdio on Gemma 4 12B FP4 in a
  seeded workspace: a new chat in Garden given its note and following its instructions, a decision there noted resting
  on that chat and the one the note came from, the next new chat answering from the new note, Calculator, whose only
  note waited, giving its new chat none, a chat in no project offered neither tool, and in Garden's chat that had read a
  page the note written as waiting and given to no new chat. There, once, Mila said it had noted the pond without
  calling, and a note written in a chat never given the current one replaced it whole; after the change that refuses
  such a note, the same chat's first note was refused, Mila read the notes and wrote the pond in beside the tomatoes and
  the greenhouse, and the Calculator chat, told its project, read the project's notes itself. macOS: the session's tests, 112
  with the key store's skipped, the gate's 51, the page's 155, and the same stdio run on Gemma 4 12B **Q4_0**, every
  turn's store right: there, Mila read the notes itself in the chat that had read a page, and its waiting note kept
  what the current one held. Linux (WSL, CPU-only): the same tests. **Not done:** every model's final run; the window
  on the real session. *Measured 2026-11-21* on Gemma 4 12B **Q4_0** on the Mac (28 questions twice, each in a new chat
  deleted after it and every note written back before the next, 774 s of replies): a question answered only by the
  project's note, answered from it 12 of 12; a decision told to Mila, noted 15 of 16 (the miss, *make percent a key that
  divides by 100*, asked for a folder and searched until stopped), each note keeping what still held and none over a
  limit; a question in passing in a project, no note written 16 of 16; a chat in no project, neither tool called 4 of 4.
  The cost of a note: Garden's, near the limits, made a new chat's first prompt 2,307 tokens against 1,955 for its twin
  with none, about 350 tokens; Calculator's, of three sentences, about 150. On the M1 Pro the first round's prefill was
  then 3.7 s and 2.0 s, against 0.3 s with no note, the system prompt and tools being reused from the chat before in
  each case; a first round that could reuse nothing, after a chat in no project, took 18 s. The measurement ran before
  the refusal and the project's line in the system prompt were added; their checks are the tests and the real run.

## 2026-12-14 to 2026-12-26: one conversation

The chats this design gave the person to keep, move and resume turned out to be work of their own. One conversation with
Mila replaced them (`AssistantMasterSession.md`), its tools the same everywhere, and with it went moving a chat into a
project, resuming an earlier one, and asking for a folder in a chat of its own. A project's plan stopped being a chat's
and became the project's.

## 2026-12-27: brought to what is built

The spec had grown a layer for each of these, and a reader met four answers to the same question in order of their dates.
It was cut to the current one, and the layers came here.

## 2026-12-28: whose words

A message had been a string, so a paragraph copied from a stranger's web page and a sentence the person had thought of looked alike once sent. A message is now a list of parts, and each says how it arrived. The page
learns this from the browser, which names the kind of every edit; whatever is not plainly typing counts as a paste.

What we had not expected was in the pictures. The kept copy of a photo is meant to lose its place, its time and its camera. The code that dropped those blocks looked right, read right, and dropped nothing: the
compiler answered a search in a small constant list wrongly whenever it stood inside a lambda. No reading of the code would have found it. A test that planted a camera's name in a photo and then looked for it in the copy did.
