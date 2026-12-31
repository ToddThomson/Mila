# Mila Assistant

Mila Assistant (`Apps/Assistant/`) is Mila's application for the person at the computer: an agent they put to work,
organised around the work they came to do rather than around models. A session, a C++ program, runs the agent and keeps
what the person and Mila do; a window is a client of it. This document holds what the whole application rests on: its
parts, the messages between them, its store and how it ships. Section 1.1 names the spec that decides each feature.

**Status** (2026-12-27): in development for v0.21.0. The page, the window and the session are built and in use on Windows.
What macOS and Linux still lack is said in each feature's spec; the window on Linux is unverified everywhere, since WSL
runs no desktop. How this document's own phases went, and what was tried and dropped, is in `MilaAssistant.Journal.md`.

**The window's look and layout are settled in the window**, in sessions of their own with the running page on the screen
(`Apps/Assistant/CLAUDE.md`). The passages describing them -- sections 3 and 5 here, `AssistantInterface.md` 4,
`AssistantProjects.md` 5, `AssistantMasterSession.md` 7 and `AssistantMenu.md` 5 and 6 -- record what is built, and hold
no such session back. They are brought up to date from its result.

---

## 1. What this is

A window over a session of the agents API (`Mila::Agents`). It exists because what a person does with a local model is
window-shaped: conversations kept and searched, files and images dropped in, a project's files and app beside the talk,
and a question answered with a click.

**Mila Assistant is the top-level product** (`../../Direction/MilaVision.md`): a safe, private and local assistant for a
person's digital life. It is not a demonstration of the library's API. The library's audience is the developer; this
application's is the person running it, and everything it shows is end-user prose (CLAUDE.md, *End-User Prose*).

**The person chooses the work; Mila chooses the intelligence**. The app is not a place to
configure and run models -- a catalogue of models, each with its sampling, context and quantization knobs, is
the layout of LM Studio and its peers, and Mila's case against them is the quality of the agent, not the breadth
of the catalogue. A person starts from what they want done; the model, its deployment and the agent's limits
are Mila's choice, made from what Mila has measured, visible on request and capped where the person wants a
boundary. The comparison is cuBLASLt's: the caller states the operation and its constraints, the library picks
the implementation. Every element on the main path earns its place by helping the person get the work done,
showing what Mila is doing, or setting a boundary that matters.

**An app adds no capability to the library** (CLAUDE.md). The window shows what the library and the
session already do. What no Mila model takes yet, such as video, it does not offer.

### 1.1 The features, and the spec that decides each

Where two specs disagree on a feature, the one in the middle column decides.

| Feature | Decided in | See also |
|---|---|---|
| One conversation with Mila; its chats, their names and their end | `AssistantMasterSession.md` 2, 4.1, 5 | `../../Agents/QuestionAside.md`, `../../Agents/Compaction.md` |
| Focus: the Workspace or one project, and what the tools reach there | `AssistantMasterSession.md` 4.2 | `AssistantInterface.md` 5.2 (going somewhere by asking) |
| The Workspace and its projects as a tree, the journal, Mila changing them | `AssistantWorkspaceNodes.md` 2 to 5.2 | |
| A project's folder, its history and restore | `AssistantProjects.md` 2, 3, 10.1 | |
| The Project Explorer, and running a project's programs | `AssistantProjects.md` 4 | `AssistantWindowPrograms.md` (programs with a window) |
| A project's plan, the long session and workers | `AssistantMasterSession.md` 4.3, 4.4 | `AssistantInterface.md` 7, `../../Agents/AgentTasks.md`, `../../Direction/DynamicDeployment.md` |
| What Mila understands of a project | `AssistantInterface.md` 5.6, 8 | `AssistantProjects.md` 7.2 |
| A project's app, its data, and connectors | `AssistantProjectApps.md` | `../../Agents/ToolCalling.md` 6 (tool servers) |
| Which tools run unasked, and what outside content may cause | `AssistantInterface.md` 5.6 | `../../Agents/ToolCalling.md` 3, section 4.5 here |
| What leaves the computer, and what Mila can reach | `AssistantInterface.md` 5.7, 4.12 | |
| Commands, and what holds them | `../../Agents/ContainedPrograms.md` | `AssistantProjects.md` 3.6 |
| Web pages and web search | section 3.7 | `../../Agents/ToolCalling.md` 5 |
| Images; audio from v0.22.0 | `../../Dnn/Models/Gemma/Gemma4Modality.md` 5.7 | section 6.4 |
| What Mila knows of the person | `AssistantPersonRecord.md` | |
| Where everything is kept | `AssistantProjects.md` 10.1 | `AssistantInterface.md` 8 (records and events), `AssistantStoreProtection.md` (encryption, undecided) |
| The first run, the model suggested, updates | `AssistantOnboarding.md` | `../../Deployment/ModelSelection.md` |
| Settings | section 3.7 | |
| The menu, and starting on a chat or a project | `AssistantMenu.md` | |
| The session process, and one model shared by several agents | section 6.1 | `AssistantMasterSession.md` 8, `../../Agents/Scheduler.md` |
| Packages, signing and stores | section 9, item 4 | |

## 2. Architecture

```
  +---------------------------------------------+
  |  Window: Electron (section 6.2)             |
  |  page Ui/  <-- bridge -->  window process   |
  +----------------------+----------------------+
                         |  JSON lines on stdio (section 4)
  +----------------------+----------------------+
  |  Session process, mila-session (6.1)        |
  |  settings, prompts, the app's tools, store  |
  +----------------------+----------------------+
                         |
                   Mila::Agents
                         |
                 the models API, CUDA or Metal
```

- **The line is presentation versus session.** Chat's console is another application with a layer of its own over
  `Mila::Agents`; the two share the library and no application code.
- **The session is its own process; the window is a client**. The C++ never draws a
  window: the session process is the same small program on every platform, and the window
  can be written in JavaScript, .NET, Python, Rust or anything else that can start a process and read
  its output. A fault in either does not take down the other, so a window crash does not unload the model.
  Mila's window is Electron (section 6.2); other clients are welcome on the same schema.
- **Formatting is presentation.** The session emits channel-routed *raw* text, a reply read into its channels by the
  template's reader in the library (`Conversation::ReplyReader`); the page renders markdown itself.
- **The page is HTML, CSS and JavaScript.** All layout, rendering and interaction live in `Ui/`; the
  window process only hosts it, starts the session process, and relays messages.
- **The session runs on the library directly; not through the inference server.** The server's wire is
  the OpenAI and Anthropic APIs, stateless per request, and has no model install, load or remove, no
  progress, no context rebuild and no session settings; giving it those would make it an app back end,
  which it is not. It would also put a Python runtime and a local port in an end-user install. The two
  are servers with two jobs: the inference server is the industry wire for other tools, the session
  process is Mila's own stateful protocol for its own window.
- **"In process" is unchanged.** `Direction.md`'s in-process property is about a developer harnessing
  Mila, which stays the library and its bindings. The tool loop and the KV splice still run inside the
  session process; only presentation crosses the process boundary.
- **The window never reaches the library.** It speaks only the schema in section 4, so a third copy of
  the family-specific code is never written.

## 3. Layout

Organised around the work, not models (section 1). What is below is the conversation's transcript, the person's limits and
Settings as they are built; the rest of the window is `AssistantInterface.md` 4 and the specs section 1.1 names. The
look of all of it is for the sessions the head of this document describes.

### 3.1 One prompt, and the tools of the whole app

There are no activities or modes to choose. Mila has one prompt and the same tools in the Workspace and in every project,
so moving between them reads nothing again (`AssistantMasterSession.md` 4.1); a call that needs what the place in focus lacks
says so in its result. A project's work asks for its folder the first time it needs files (`AssistantInterface.md` 5.5).
For work of several steps in a project Mila makes a plan (`AssistantInterface.md` 7).

### 3.2 The model is Mila's choice

What a chat needs -- a model whose manifest carries `agentic` (`ModelDistribution.md`), the context it works in, a modality -- is the
library's vocabulary; which installed model meets it on this card, deployed how, is a question the library answers,
not the app (the no-new-capability rule). That query does not exist yet: it would rank the installed models on
what Mila has measured, never on a family name,
and plan each on the device (`Deployment.md`). Its design is `../../Deployment/ModelSelection.md`. Until it exists, the app
uses the model the session loads.

What has been measured today is one judgement, agentic or not, plus whether a model fits the card; on a 16 GB card
every chat would choose the same model. That is expected: what differs between pieces of work is what the agent
is given, not who runs it.

**First run.** A fresh store has no model (CLAUDE.md), so the home screen with nothing installed recommends one
model for this card -- the planner's suggestion from the published list, a measured agentic model first -- with one
*Install* and its progress, not a catalogue. The design is `Apps/Assistant/AssistantOnboarding.md`.

### 3.3 Sidebar

Replaced by the sidebar of `Apps/Assistant/AssistantInterface.md` 4.1 at its phase 2 (`0.21.0-dev+149`). What the old one did is
there: a chat is renamed or deleted from its menu in *All chats* (4.6), delete asks first; Ctrl+N (Command+N on a Mac)
begins a new conversation in the Mila bar; *Settings* is at the sidebar's foot. A wide window's sidebar no longer
collapses to a rail; below 900 px it slides over the pane from the path bar's menu button (4.10).

### 3.4 Home screen

Replaced at `Apps/Assistant/AssistantInterface.md`'s phase 2 (`0.21.0-dev+149`) by its workspace overview (4.3) and the Mila
bar (5.1), which starts *Ask & Explore*. What stays from the home screen is the screen asking for a model, which takes
the overview's place while none is loaded:

- While a model loads, the start's included, the overview is already shown and the sidebar's model row says it is
  loading.
- With models installed and none loaded or loading: *Choose a model to start*, each installed model with *Load*, the
  refusal's text above them when a load was refused, and *Install another model*, which opens Settings at *Models*
  and fetches the published list. With none installed, the first-run setup (`Apps/Assistant/AssistantOnboarding.md` 4.1), or
  after it *Install a model to start*, the reason it asks, and *Choose a model to install*, the same way (`+141`).
  Each screen asks one thing: under its heading is why it asks, and while it shows the Mila bar is hidden. Before a conversation has begun, a load or install refused is said there and in Settings, not as the
  conversation's first entry.

### 3.5 Main pane

- *Header:* since `Apps/Assistant/AssistantInterface.md`'s phase 2 (`0.21.0-dev+149`), the path bar of its 4.2, and above the
  transcript the chat's head (4.7). The model is at the path bar's end (its 4.2, since 2026-11-25; the sidebar's foot
  until then): with no model loaded *No model loaded*, and while the app has a status (4.1 `progress`) a turning ring
  and the status in its place. With a model resident it is a ring that fills with the share of the context the open
  chat takes, its display name in the tooltip, turning the error colour past nine tenths; a click opens what Mila
  chose -- what is used, the context window and whether Mila chose it, where compaction starts, what is left,
  thinking -- and *Manage models…*, which opens Settings at *Models*. Read-only there; a change is made under the
  limits (below) or in Settings.
- *Transcript:*
  - User turns, right-aligned, with their attachments as thumbnails (image) or a small player (audio, from v0.22.0).
  - Assistant turns, full width. The reasoning channel is a collapsed block above the answer ("Thought
    for 412 tokens"), expandable, streamed live when open. Every tool call is shown, in order of occurrence
    (2026-12-07; a chat setting choosing what is shown is for later). A call that
    needs nothing from the person is one quiet line, its summary in plain words, like the thought's line:
    opened, it shows the tool's name, its arguments and its result. Only a call waiting for the person's
    grant is a card, open, its arguments in full, offering *Allow once*, *Allow in this conversation* and
    *Deny*, its border saying it waits, with no words saying so; once answered it is a line again, and a
    declined one says "Declined". Each block of a reply -- thought, words, line, card -- is the same
    distance from the next.
  - Markdown rendered: headings, emphasis, lists, tables, links, inline code, fenced code with a
    language label and a copy button. Math is shown as its source in phase 1 (section 9).
  - Below each finished reply: copy, and a quiet stats line on hover (prefill ms, tok/s, tokens, rounds).
    A reply that ended on the token cap or the context bound says so in the reply, not only in stats.
- *Log drawer:* at detail `all` only, a collapsed "Log" bar above the composer, with the count of lines; opened,
  the session's `log` lines in monospace, newest at the bottom.
- *A plan* is part of the conversation, in its flow of input and output (2026-11-26): the line of the `make_plan` call that made it says how many steps are done, and opened lists
  every step, never on a card (`AssistantInterface.md` 7, 2026-12-07); the steps are not listed under it as well, since
  the run below draws each one, and listing them twice duplicates the output (2026-12-13). A plan has two steps or
  more, and a step the reply left open when its last try failed is closed as failed by the session, since it was tried
  (the same day). **A plan's run is one line a step** (2026-12-07: a plan of several rounds is condensed into a
  better flow for the person, after a five-step run drawn
  as some thirty lines): the step's mark and its words from the plan, opening to the thoughts and calls made during it
  and its `update_step` calls, the step being worked in open while the reply runs and the others folded; Mila's words
  stay outside the steps, and what a reply did before its first `update_step` is the step it marks (state.js'
  `planRunSections`). The chat's current
  plan is marked there as the model works (pending, under way, done, skipped) from its project's `plan` in `projects.list`, on the call whose `plan_id` it has. *The marks*,
  the same in the chat and the Project Explorer (`dom.js` `stepMark`), read in order: a dashed
  ring not begun, a bold ring in progress, its words bold, with Mila's spinner in its place while the chat is working
  in the step (a still spinner, and fainter rings for steps to come, were tried and read as nothing), a filled ring
  done and a
  ring struck through skipped, all in Mila's green, the spinner too; the step's words are greyed once done or skipped, and
  struck through when skipped. Until that
  day it was a panel pinned above the composer for as long as the chat had a plan, which covered the newest reply and
  stayed when every step was done.
- *Composer:* the Mila bar (`Apps/Assistant/AssistantInterface.md` 5.1) at the foot of every screen, Mila's mark beside a
  multi-line box (Enter sends, Shift+Enter is a newline), an attach button, drop anywhere on the pane to attach,
  attachments as removable chips above the box. In a chat it says *Reply to Mila*. While a reply is generating,
  *Send* becomes *Stop* and the bar says *Esc stops the reply*; in another chat, viewed meanwhile, *Send* waits
  instead (`AssistantInterface.md` 4.7). Attach is disabled with a tooltip naming why for a model without that
  modality.

### 3.6 Limits

*Not built, but for a reply that meets its bound asking to go on.* The person's caps on what Mila chose. Every one defaults to Mila's choice, keyed on
the effort the reply runs at (`ToolCalling.md` 4). A reply that meets its rounds or its length asks
the person whether to go on, saying what it has done; going on gives it the same again, and stopping ends it there.
There is no time cap by default.

- *Ask before* -- which of the chat's tools run without asking: the rules of `ToolCalling.md` 3.3, the
  defaults shown. Being allowed to proceed never widens what a tool may reach; that is its grant.
- *Time* and *length* of a reply -- `AgentLimits` (`+98`).
- *Effort* -- only where the model's template has levels, from its default; a model without them shows none,
  since no layer invents a reasoning mode a model's template does not have.

How many workers run beside the conversation is `AssistantMasterSession.md` 4.4's, set by what one model is measured to carry.

### 3.7 Settings

Off the main path, for the person who wants them: one window over the whole of Mila's, models included (`+140`).

**The window:** opened from the sidebar's foot, by Ctrl+, (Command+, on a Mac) at the area last
shown, and by the model's *Manage models…* at *Models*; Esc or its close button closes it, and Esc in a search with words
in it clears them first. On the left a search and the areas -- *Models*, *Responses* (thinking, effort, context),
*Sampling* (temperature, top_k, top_p, presence_penalty, seed), *Web search*, *Commands* (run commands),
*Display* (detail), *About* (What Mila can reach, Mila's License and About Mila Assistant, each closing Settings and
opening its own; 2026-11-25, from the person's menu, `AssistantInterface.md` 4.1) -- and on the right one area's settings, or every setting the search names, grouped by area. A
window under 700 px wide gives Settings all of it, the areas in a row above. Every setting is declared once, in
`Ui/views/settings-table.js`: its area, label, note, the words a search finds it by, what it needs (the session, or
a loaded model) and its control. A setting the loaded model does not have (thinking, effort) is left out; with no
model, the model's settings are listed without controls, with the way to *Models*.

**Name and email for commits** (in *Commands*, under *Run commands*): the two a commit
carries, kept with the session's settings. When empty, they are filled from the person's own Git configuration
(`git config --global user.name` and `user.email`, the only Git settings Mila reads), on Windows, macOS and Linux
alike. When there is none, turning *Run commands* on shows the two fields empty under the switch, to fill or leave;
nothing asks again. Every command is given them (`ContainedPrograms.md` 5); the model is never asked to find them.

**Web search** (in Settings, 2026-10-26): the person's own Tavily key, pasted once and shown only as set, with
*Remove key*. The session keeps it in the operating system's credential store for the person's account
(`Assistant.SearchKeyStore`, `0.21.0-dev+156`): Windows Credential Manager, the macOS login keychain, and on Linux the
desktop's Secret Service keyring through libsecret. With no keyring running on Linux a key cannot be kept, and saving one
says so. A key a session before then kept in `search.json` in the Assistant folder moves there at the next
start and the file is deleted; if the store refuses it, the file stays and its key is still used. The key is sent only
to Tavily, in a basic search (one credit) of at most
ten results (`Assistant.WebSearch.ixx`). With a key, Mila is offered `web_search`,
and every search is asked about with its words shown, since they leave the machine; without one, the tool is not
offered. Tavily's search is a POST, which Mila's HTTP transport sends since that day (`HttpClient.md` 4.1). Not yet
read: Tavily's terms on keeping results, which a saved conversation does.

**The session's settings:** sampling (temperature, top_k, top_p, presence_penalty, each with *model default*),
thinking on/off, context (a number or *auto*), detail (off, thoughts, all), seed. Each reflects `session.state`;
changing one sends `settings.set`. The defaults are the publisher's (CLAUDE.md, *Measurement*), so a person who
never opens Settings runs the model as it was measured. The limits' defaults for new conversations (3.6) become an
area of their own when the limits exist. Effort is offered in the model's own levels, as its template names
them, and starts at the template's default. The session keeps each change, and the
model last loaded, in `settings.json` in the Assistant folder, `%LOCALAPPDATA%\Mila\Assistant` on Windows
(`Assistant.SettingsFile.ixx`);
Chat's configuration files are Chat's alone. A setting the file holds that cannot be read is said once and left at
its default; the rest still apply.

**Models** (Settings' first area, which absorbed the models view at `+140`): installed models with size and
quantization, *Load* (with the quantization choice for unquantized weights: none, fp8, fp4, q4_0), *Remove* (asks
first); *Available to install* from the published list, *Install* with progress. A load or install that is refused
shows the refusal's own text at the top of the area until the next load, install or remove. Once the selection of 3.2 exists, *Load* here is an override of Mila's choice, and says so.

**The schema** (section 4) carries the chat's folder: `session.state`, `conversations.list`, `conversation.loaded`
and the stored conversation keep it. The folder is chosen in the window's own picker (`folder.choose`), never typed,
when Mila asks for one (`Apps/Assistant/AssistantInterface.md` 5.5).

**Look:** light and dark follow the system. The palette and type follow the website
(`Web/layouts/_default/baseof.html`), quieter. No animation beyond one turning ring wherever Mila is at work,
always leading its words -- "Reading" before a reply's first token and after a call's result, "Thinking" and its
count, the model row's status -- and an install's progress bar in Settings; the narrow window's sidebar slides in. Streaming text carries no ring.

## 4. Message schema

JSON objects, one per message, both directions. Every message carries `"v": 1` and `"type"`. Unknown
types are ignored by both sides, and logged. Strings are UTF-8. Ids are strings chosen by the side that
creates the thing (the session for turns and conversations, the page for attachments).

**This schema is a contract** once a client in another language targets it: a change that an existing
client would misread steps `"v"`.

**Streams.** A session process holds one loaded model and one or more streams over it -- a stream being
one conversation's state on that model. Every `turn.*` message, in both directions, carries a `stream_id`;
`session.state` lists the streams. Mila Assistant's window uses one stream. The field is there from `"v": 1` so
that a process running several streams over one set of weights is not a version step: a worker's work
(`AssistantMasterSession.md` 4.3) is one.

**Transport.** Between the window process and the session process: one JSON message per line (newline
delimited; JSON escapes any newline inside a string), requests on the session process's standard input
and events on its standard output, both UTF-8. Standard error carries the session's and the library's
log records -- the library writes its records to `std::cout`, so the session process points `std::cout`
at standard error and writes the protocol to the real standard output, as `mila-chat -p` already does
for its answer (`Chat::runOnce`). End of input ends the session process. Between the page and the
window process, the window's own bridge (section 6.2).

The window relays every message unchanged in both directions, except those it handles itself:
`link.open`, `folder.choose`, `licence.open`, `app.quit`, `setup.showing`, and resolving a dropped file to a path (section 6.4); the
session's `path.reveal` (`location`), which it shows selected in the system's file manager and never passes to the
page, so the page never names a path the window acts on (`Apps/Assistant/AssistantProjects.md` 4.3); and it sends the page one of
its own, `about`, when the page says `ready`.

### 4.1 Session to page

| type | fields | meaning |
|---|---|---|
| `session.state` | `model` (name or null), `loading` (the model a load is opening, while it does, or null: the header names it at once), `no_model_reason` (string or null), `context_length`, `context_automatic`, `context_used` (the tokens the conversation takes, system prompt and tools included: counted by the agent between turns, said by each round's start within one; null with no model resident), `compacts_at` (the prompt length at which the session's compaction policy compacts, or null), `thinking_capable`, `thinking` (`"off"`, `"on"` or the effort in effect), `effort` (the effort in effect, one of `effort_levels`, or null), `effort_levels` (the model's template's own effort values, in its order, or null where it has none), `detail` (`"off"`, `"thoughts"`, `"all"`), `sampling` ({`temperature`, `top_k`, `top_p`, `presence_penalty`}, each `{value, is_model_default}`), `modalities` (subset of `["image","audio"]`), `folder` (the folder the chat's grant holds, or null), `folder_access` (`"read"`, `"read_write"` or null), `folder_from_project` (bool: the chat holds the folder because its project does), `allowed_for_chat` (what the person allowed for the rest of the chat), `project` (the id of the project in focus, or null for the Workspace), `ended` (bool: the chat has ended, and the next message begins another), `web_search` (bool: a search key is set; the key itself is never sent), `run_commands` (bool: the setting), `run_commands_problem` (why commands cannot run here, or null), `program_folders` (the folders commands may read, empty while they are off), `person_name`, `person_record` (every entry, `Apps/Assistant/AssistantPersonRecord.md` 5), `commit_name`, `commit_email`, `busy` (bool), `license_accepted` (bool: the person accepted the licence the package carries), `onboarding` (`"due"`, `"started"`, `"done"` or null: where the setup's download and interview stand, `Apps/Assistant/AssistantOnboarding.md` 4.4), `onboarding_agreed` (bool: the person agreed to its download), `panes_done` (bool: the page said the person reached the end of the onboarding's panes, this run or, with the setup under way, an earlier one in this version), `setup_conversation` (the setup's chat, or null; it ends with the setup, and the person's next message begins their first chat, `Apps/Assistant/AssistantOnboarding.md` 4.4, round 13), `whats_new` (this version's what's new, when the person last went through an older version's onboarding, or null; 4.3, round 9), `streams` ([{`stream_id`, `parent_stream_id` (or null), `conversation_id`, `busy`}]) | The whole session state. Sent after every change, never as a delta. |
| `license` | `text` (the licence the package carries beside the session, `License.md`, or null when it cannot be read), `sha256` (its digest, or null), `accepted` (bool), `problem` (why it cannot be read, or null) | Reply to `ready`, before `session.state`, and to `license.accept`. Until `accepted` the session refuses `model.install`, `model.load` and `turn.send` with `error`, and does not open the remembered model; an acceptance is kept in the settings by the text's digest, so a package carrying another text asks again (`Apps/Assistant/AssistantOnboarding.md` 4.1). |
| `models.list` | `installed` ([{`name`, `display_name`, `size_bytes`, `quantization`, `family`}]), `published` ([{`name`, `display_name`, `size_bytes`, `quantization`, `installed`, `license`, `agentic`, `onboarding`, `thinking`, `tools`, `modalities`, `fits`, `agentic_here`, `context_length`, `kv_cache` (`"fp8"` or `"none"`: the cache the harness plans it with, `Apps/Assistant/AssistantOnboarding.md` 4.4, round 12), `why_not`}] or null when not fetched), `suggested` (a published `name`, or null), `onboarding` (the published `name` the setup installs, `suggested` since round 13 of `Apps/Assistant/AssistantOnboarding.md` 4.4, or null) | Reply to `models.refresh`, and after install or remove, which send the list last fetched again with each `installed` made current; null there would make a page that had the list ask the model hub again. Each published model is planned on this computer for the request a load sends -- against the whole card when a model is resident, as a listing is (`Deployment.md` 12.5) -- and the list is the library's ranking, `suggested` its first that fits and takes turns (`Apps/Assistant/AssistantOnboarding.md` 5). `display_name` is the manifest's name for a person to read ("Gemma 4 12B"), empty when it declares none; the page shows `name` then. |
| `progress` | `task` (`"load"`, `"install"`, `"rebuild"`, `"restore"`), `label`, `done`, `total` (both null when unknown), and for `"install"` `name` (the model's) | A long task's progress; a final one has `done == total`. An install's counts the whole model, every file its manifest lists, against the published list's `size_bytes`, so one bar covers the download (`Apps/Assistant/AssistantOnboarding.md` 4, step 4), and the bytes an interrupted install kept count as the store checks them again, before the download goes on; the page shows the bar from the `model.install` it sent, with no amount until the first report; an install that stops or fails sends no final one, and the page ends it when `session.state` says the session is no longer busy. `"restore"` is the model's memory coming back from the compressor or swap as Mila is used again, in bytes; a waiting turn's `turn.begin` follows it. The header shows the task in progress beside the model, a ring and its `label`, with no bar: a restore lasts seconds and its total is an estimate. |
| `interview` | `conversation_id` | The interview's chat is open, begun or returned to: the setup ends and the workspace opens on it (`Apps/Assistant/AssistantOnboarding.md` 4.4). Its first reply, Mila's opening words, follows as a turn with no message before it. |
| `turn.begin` | `turn_id`, `conversation_id` | A reply starts. |
| `turn.text` | `turn_id`, `round`, `channel` (`"thought"` or `"answer"`), `text`, `tokens` (a thought's only: the round's tokens so far) | Raw text to append to that channel; a thought's label counts `tokens` while it is written. Gemma streams many; Llama and Qwen send one per round when it is complete. The page must render both. |
| `turn.thought_break` | `turn_id`, `round` | The reasoning channel resumed after a tool call; start a new thought block. |
| `turn.tool_call` | `turn_id`, `round`, `call_id`, `name`, `summary`, `arguments` (JSON string) | The model called a tool. |
| `turn.tool_approval` | `turn_id`, `call_id`, `choices` (subset of `["allow_once", "allow_conversation", "deny"]`, in that order; that of a tool using the network, a command's included, is `["allow_once", "deny"]`), `changes_folder` (`Apps/Assistant/AssistantInterface.md` 10), `folders` (`request_folder`'s only: the chat's project's folders to choose among, [{`path`, `access`}], empty in none), `places` (`open_place`'s only, in a chat that has read from outside when several places fit: [{`view`, `id`, `name`}] to choose among), `reaches` ({`folders`: [{`path`, `access`: `"read"` or `"read_write"`}], `program_folders`: [path], `network`: bool, `runs_programs`: bool}) | The call named by `call_id`, already sent as `turn.tool_call`, waits for the person's decision (section 4.5). `reaches` is what the call would reach if allowed, from its grant as narrowed to the tool; a command's `network` is true only when the call asks for it. A `decision` not among `choices` is ignored. |
| `turn.tool_result` | `turn_id`, `call_id`, `result`, `is_error`, and `plan_id` for the call that made a plan | The tool's result, fed back to the model. |
| `turn.went` | `turn_id`, `call_id` (the `open_place` call), `place` ({`view`: `"workspace"`, `"projects"`, `"chats"`, `"activity"`, `"reach"`, `"project"` or `"chat"`, `id`: the project's or chat's, else null}), `text` (*Opened Calculator app*) | Mila took the pane somewhere (`Apps/Assistant/AssistantInterface.md` 5.2), before the call's result. The page goes there as a click would; a chat other than the one replying opens once the reply ends. The stored call keeps `went` ({`place`, `text`}). |
| `turn.offer` | `turn_id`, `call_id` (the `make_project` call), `offer` ({`kind`: `"project"`, `state`, `name`, `purpose`, `chats` [{`id`, `title`}], `project`, `time`}) | Mila made a project (`Apps/Assistant/AssistantInterface.md` 5.4 and 6), before the call's result. The stored call keeps `offer` as the record of what it did, whose `state` is `accepted` or `undone`; a chat stored before 2026-11-28 may hold `open`, `undecided`, `declined`, `replaced` or `lapsed`, drawn as not made. |
| `turn.compaction` | `turn_id`, `round`, `phase` (`"began"`, `"compacted"` or `"failed"`), `tokens_before`, `tokens_after`, `dropped_turns`, `text` | The conversation is being summarized to make room (`Agents/Compaction.md`). |
| `turn.loop_interrupted` | `turn_id`, `round`, `kind` (`"calls"` or `"lines"`), `ends_response` | The model repeated itself and was stopped (`Agents/RepetitionGuard.md` 6); one that ends the reply is also an `info`. |
| `turn.app_line` | `conversation_id`, `text` | A line of the app's own in the conversation: a program with a window that Mila ran was closed (`Apps/Assistant/AssistantWindowPrograms.md`). |
| `turn.round_end` | `turn_id`, `round`, `prefill_ms`, `tokens_per_second`, `tokens`, `thought_tokens` (those of `tokens` the reasoning channel took; 0 when it did not open), `finish` (`turn.end`'s values, or `"tool_call"` for a round that ended in one) | One generate call ended. `thought_tokens` labels the round's thought block ("Thought for 412 tokens"), which the page cannot count from text. |
| `turn.end` | `turn_id`, `finish` (`"stop"`, `"length"`, `"context"`, `"cancelled"`, `"error"`), `answer` (the parsed final answer), `message` (the index the reply is stored at among the conversation's messages) | The reply ended. `answer` is what the conversation keeps; `message` places the reply among the stored messages. |
| `conversations.list` | `items` ([{`id`, `title`, `created` (ISO 8601), `updated` (ISO 8601), `model`, `folder`, `folder_from_project`, `project`, `progress`, `finish`, `wrote`, `reply_start`, `sent`, `offers` (each offer on the chat's calls, with its `message` and `call_id`), `setup` (for the setup's chat, what the setup has still to accomplish, empty once it is over; null for every other, `Apps/Assistant/AssistantOnboarding.md` 4.4, round 11)}]) | After any change to the store. A conversation's stored activity is not read. `progress`, `finish`, `wrote` and `reply_start` are what the workspace's places read (`Apps/Assistant/AssistantInterface.md` 10). `project` is null for a chat in none. Each `wrote` entry is `{path, tool, time, disk}`, `disk` being `"same"`, `"changed"` or `"missing"` as the file compares with the disk when the list is sent, or null for a write stored before phase 8. |
| `projects.list` | `items` (each project's record: `v`, `id`, `name`, `purpose`, `instructions`, `folders` [{`path`, `access`}], `within`, the project that holds it or null for the Workspace (`Apps/Assistant/AssistantWorkspaceNodes.md` 5), `created`, `updated`, `suggested` for one made from Mila's offer, `undo`, whether it can still be undone, `understanding`, the clean note or null, and `understanding_marked`, the note that rests on outside content or null (`Apps/Assistant/AssistantWhatTheModelIsTold.md` 5.1), each a note's record: `id`, `kind`, `made`, `source`, `derived_from`, `exposed`, `summary`, `questions`, `next`, and `edited` where so, `suggested_instructions`, what Mila suggests or null: `id`, `instructions`, `made`, `conversation` and `exposed`, and `plan`, the project's one plan or null: `id`, `updated`, `conversation`, the chat that last worked on it, `steps`, [{`text`, `status`: `"pending"`, `"in_progress"`, `"done"`, `"failed"` or `"skipped"`}], and `progress`), the most recently changed first | Reply to `ready`, and after any change to a project, its note, or where a chat is (`Apps/Assistant/AssistantInterface.md` 10). |
| `project.made` | `id` | After `project.new`'s `projects.list`: the project made, which the page opens. |
| `activity.list` | `items` (the workspace's and every project's events, newest first, at most 200: {`time`, `who`, `kind`} and any of `project`, `from`, `conversation`, `name`, `path`, `access`), `before` (the time to page back from, or null) | Reply to `ready` and `activity.open`, and after any change that records an event (`Apps/Assistant/AssistantInterface.md` 10). |
| `conversation.loaded` | `id`, `title`, `model`, `folder`, `project`, `messages` (section 4.3), `plan` (the steps a chat stored before 2026-12-26 kept of its own, or null); `view` when only viewed | The conversation now in the main pane. With `view` true, it was only read for the window, and the session still holds the chat under way. |
| `creation.loaded` | `creation` (a file: `kind` `"file"`, `conversation_id`, `title`, `project`, `path`, `location`, `made`, `writes` [{`call_id`, `tool`, `time`, `model`, `step`, `sha256`}], `read_before`, `read_before_total`, `exposed`), `content` (a text file's text, or null), `content_kind` (`"markdown"`, `"text"` or null), `disk` (as `wrote`'s) | The answer to `creation.open`: the file view and its Properties (`Apps/Assistant/AssistantInterface.md` 4.9). A creation no longer stored is `error`. |
| `attachment.accepted` | `attachment_id`, `kind`, `name`, `size_bytes` | The session has read and decoded the file. |
| `attachment.refused` | `attachment_id`, `reason` | Not found, not decodable, too large, or no such modality on this model. |
| `info` | `text`, `during` (`"load"`, `"install"`, or absent) | A sentence the console would print with `printInfo`. Shown as a quiet line in the transcript; one said during a load or install is not shown in a conversation that has not begun, which keeps its screen. |
| `error` | `text`, `during` (`"load"`, `"turn"`, `"install"`, `"models"`, `"settings"`, `"conversation"`, `"license"`, or null) | Shown where it happened, never as a modal. `"models"` is the model hub's list not read, said on the screens that asked for it; `"license"` an acceptance refused, said on the licence's pane. |
| `folder.chosen` | `path` (or null when the person cancelled) | From the window, not the session: the answer to `folder.choose`. |
| `about` | `user_name` (the login name of the person signed in to this computer, or empty), `version` (the app's), `licences` (each third-party licence the app carries, as `{ id, name }`: Electron, Chromium, then the session's by name) | From the window, not the session, on `ready`: the person at the sidebar's foot, and the version and licences in *About Mila Assistant* (`Apps/Assistant/AssistantInterface.md` 4.1). The page is told no path. With no window, as in a browser, the mock's transport sends it. |
| `licence.text` | `id`, `text` (or null), `problem` (why it cannot be shown, or null) | From the window, not the session: the answer to `licence.open` for a licence whose text the page shows. |
| `log` | `level`, `text` | Only at detail `all`; shown in a collapsible log drawer. |

### 4.2 Page to session

| type | fields | meaning |
|---|---|---|
| `ready` | -- | The page has loaded; the session replies with `license`, `session.state`, `projects.list`, `conversations.list`, `activity.list` and `models.list`. |
| `license.accept` | `sha256` (the digest of the text the person read, from `license`) | The person accepted the licence. One naming another text is refused with `error` (`during: "license"`). The reply is `license` and `session.state`, and the remembered model then opens. |
| `turn.send` | `text`, `attachment_ids`, `focus` (the id of the project the person is in, or null for the Workspace) | A user turn, worked on where the person is (`Apps/Assistant/AssistantMasterSession.md` 4.2): written in another place than the chat under way, it begins a chat there. Refused with `error` while `busy`. |
| `turn.stop` | -- | Stop the reply in flight; it ends with `finish: "cancelled"`. A call waiting for approval is not run. |
| `turn.tool_decision` | `turn_id`, `call_id`, `decision` (one of the approval's `choices`), `folder` (for `request_folder` allowed: the path the window's picker gave), `place` (for `open_place` allowed: one of the approval's `places`, by `view` and `id`) | The person's answer to a `turn.tool_approval`. One for a call not waiting is ignored, and so is one allowing `request_folder` that names no folder. |
| `conversation.new` | `project` (optional: a stored project's id) | Clear the session's history and start a new chat, with no folder (`Apps/Assistant/AssistantInterface.md` 5.5), or in that project, holding its folder when it has one (10). An `activity` or `folder` an older page sends is not read. |
| `project.new` | `name`, `purpose` (may be empty), `conversation_ids` (optional: chats to move in) | Refused with `error` for an empty name. The reply is `projects.list`, `conversations.list`, `session.state`, `activity.list`, then `project.made`. |
| `project.update` | `id`, one of `name`, `purpose`, `instructions`, `folders` ([{`path`, `access`: `"read"` or `"read_write"`}], whole), `understanding` ({`summary`, `questions` [text], `next`}, any of them, or null to clear the note) with `note`, the id of the note it is for, `within` (the id of the project to hold it, or null for the Workspace; `AssistantWorkspaceNodes.md` 5) | One change per message. Folders that are not folders on this computer are refused with `error`, and so is a note over its limits, with no summary or written again since, and a `within` that is the project itself, one it holds, or no stored project. The open chat in the project reads changed instructions from its next response. |
| `instructions.decide` | `project`, `id` (the suggestion's), `decision` (`"use"` or `"decline"`) | The person's answer to instructions Mila suggested (`Apps/Assistant/AssistantWhatTheModelIsTold.md` 6): used, they replace the project's. Ones no longer waiting are `error`. The reply is `projects.list` and `activity.list`. |
| `project.delete` | `id`, `conversations` (`"keep"`, the default, or `"delete"`) | Kept chats go to no project; no folder of the person's is touched; events forget the project's name (`Apps/Assistant/AssistantInterface.md` 8). |
| `activity.open` | `before` (an event's time, or null) | The events before that time, as `activity.list`. |
| `project.undo` | `id` | A project made from an offer goes while `undo` is true, its chats back in no project and its folders untouched; otherwise `error`. |
| `folder.choose` | -- | Handled by the window, which shows the system's folder picker and answers `folder.chosen`. |
| `licence.open` | `id` (one `about` gave) | Handled by the window: Chromium's opens in the system browser, being a web page of hundreds of projects, and every other's text comes back as `licence.text`. An id the window did not give opens nothing. |
| `conversation.view`, `conversation.open` | `id` | Answered at once, on the thread that reads requests, with the stored chat as `conversation.loaded` with `view` true. An earlier chat is only read; the session keeps the one under way (`AssistantMasterSession.md` 7). The two are the same since 2026-12-15. |
| `creation.open` | `conversation_id`, `path` (a file the chat wrote, as its call named it) | Answered with `creation.loaded`. Only files a stored call wrote are read, by the location the call recorded. |
| `conversation.rename` | `id`, `title` | |
| `conversation.delete` | `id` | |
| `onboarding.download` | | The person agreed, on *Getting Mila Ready*, to the download of the model for this computer; refused before the terms are accepted (`Apps/Assistant/AssistantOnboarding.md` 4.3, round 9). |
| `onboarding.panes_done` | | The person reached the end of the onboarding's panes: the interview opens once Mila is ready, and this version's onboarding is gone through. |
| `models.refresh` | `online` (bool) | While the onboarding is due, `online` asks the model hub again and, once agreed, goes on with the download: the setup's *Try again*. |
| `model.load` | `name`, `quantization` (`"none"`, `"fp8"`, `"fp4"`, `"q4_0"` or null) | Clears the history, as `/model load` does. |
| `model.install` | `name` | |
| `model.install_stop` | -- | Cancel the install in flight: it stops, and what arrived is deleted, except a file an installed model also uses, so the next `model.install` of the model starts again. The session says nothing of it, neither `info` nor `error`, and sends `models.list` and `session.state`. Ignored when nothing is installing. An install stopped any other way, the window closing or a connection failing, keeps what arrived, and the next continues from it. |
| `model.remove` | `name` | |
| `settings.set` | one of: `context` (n or `"auto"`), `thinking` (bool), `effort` (one of `effort_levels`), `detail`, `sampling` ({`key`, `value` or `"model"`}), `seed`, `search_key` (the person's Tavily key, or null to remove it), `run_commands` (bool), `person_name` (text, or null to forget it), `commit_name`, `commit_email` | One change per message; the reply is `session.state`, or `error` with `during: "settings"`. |
| `attachment.add` | `attachment_id`, `kind`, `name`, `path` | The file on this machine; the session reads it (section 6.4). |
| `attachment.remove` | `attachment_id` | |
| `link.open` | `url` | Handled by the window, which opens it in the system browser, sent once the person has confirmed the sheet showing the whole address (`Apps/Assistant/AssistantInterface.md` 5.7). The page never navigates. |
| `app.quit` | -- | Handled by the window, which quits: the licence's pane's *Quit*. |
| `setup.showing` | `showing` (bool) | Handled by the window: while the first-run setup shows, a packaged Mac's menu bar is the application menu and Edit only (`Apps/Assistant/AssistantOnboarding.md` 4.1). |

**The rest of the messages are defined with their features:**

| Messages | Where |
|---|---|
| `project.tree`, `project.watch`, `project.file_action`, `project.file_open`, `project.reveal`, `project.git_status`, `project.programs`, `project.run_program`, `project.grant_program`, and their answers; `program.started`, `program.grant_asked` | `AssistantProjects.md` 4 and 10.2 |
| `program.end`, `program.window_opened`, `program.window_closed` | `AssistantWindowPrograms.md` 5 |
| `app.open`, `app.loaded`, `app.changed`, `app.call`, `app.result`, `app.check`, `app.checked`, `app.kit`, `data.scan`, `data.readers`, `data.read`, `data.read_result`, `data.changed` | `AssistantProjectApps.md` 12.2 |
| `person.add`, `person.forget` | `AssistantPersonRecord.md` 5 |
| `reach.remove`, `conversation.link_opened` | `AssistantInterface.md` 4.12 and 5.7 |
| `launch.recents`, `launch.open`, `menu.set`, `window.frame`, `edit.do`, `view.zoom`, `window.full_screen`, handled by the window | `AssistantMenu.md` |

### 4.2.1 Window to session

| type | fields | meaning |
|---|---|---|
| `app.active` | -- | Mila became the application in use (macOS's `did-become-active`). The session locks the model's memory, and lets it go 30 minutes after the last turn if nothing else does (`Deployment.md` 12.10). |
| `app.background` | -- | Mila is no longer in use: another application came to the front (`did-resign-active`), the screen locked, the user's session went inactive, or the Mac is going to sleep. The session lets the model's memory go; a reply under way completes. |

### 4.3 Conversation messages

`[{ "role": "user" | "assistant" | "tool", "content": string, "thought": string | null,
"tool_calls": [{ "call_id", "name", "summary", "arguments", "decision", "result", "is_error" }] | null, "attachments": [{ "kind", "name" }] | null,
"stats": { "prefill_ms", "tokens_per_second", "tokens", "rounds", "finish" } | null }]`

The same shape is the stored conversation (section 6.3). An attachment's bytes are not stored in phase 1;
a reopened conversation shows the attachment's name only. Image input changes that: the conversation keeps the image's
original file, which the model needs whenever it reads the conversation again (`Gemma4Modality.md` 5.7, decided 2026-12-28). A call keeps what its card showed live, so a
reopened card reads the same: the `summary` of its `turn.tool_call`, the person's `decision` (null when the
call was not asked about), and the `result` and `is_error` of its `turn.tool_result`. A call the person
stopped before it ran has a `result` of null and is shown as not run. (Phase 4: the real session stored
none of these, and a reopened card showed the tool's name twice, lost "Declined", and dropped a stopped call.)

### 4.4 Commands

Every console command has its message: `/clear` is `conversation.new`, `/model load` is `model.load`,
`/context`, `/thinking`, `/effort`, `/set`, `/verbose` and `/seed` are `settings.set`, `/stats` is the stats
line, `/model list` is `models.refresh`. The composer does not parse slash commands.

### 4.5 Approving a tool call

The session asks; the page only presents. Who decides is `Mila::Agents`'s permissions (`ToolCalling.md` 3.3), whose
hook for asking the person these messages carry, with the app's own rules before the question
(`AssistantInterface.md` 5.6). A tool no rule allows is asked about.

- After `turn.tool_call`, the session sends `turn.tool_approval` and the reply waits; `busy` stays true.
- `allow_once` runs this call. `allow_conversation`, never offered for a tool using the network, runs it, and later calls of the same tool in this
  conversation run without asking; `conversation.new`, `conversation.open` and `model.load` end that.
- `deny` does not run the call. The session sends `turn.tool_result` with `is_error: true` and a result saying
  the person declined, which is what the model reads, and the reply continues.
- `turn.stop` while a call waits ends the reply as `cancelled` with no result for the call.
- A stored conversation keeps the declined call's result text, as for any call.

## 5. The page (`Apps/Assistant/Ui/`)

- **Plain HTML, CSS and JavaScript modules. No build step, no framework, no network.** The page loads
  only its own files: a `Content-Security-Policy` of `default-src 'self'; img-src 'self' blob:` in
  `index.html`, no CDN, no web fonts fetched. `blob:` is the attachment previews of section 6.4, object
  URLs over files the user picked; `media-src` gains it when audio has a preview. It ships as files
  inside the window's package.
- **The markdown renderer is hand-written** for the subset in section 3, in phase 1. A vendored library
  would need its licence read at its source and a `NOTICE.md` entry, as Chat's image decoder does
  (`Gemma4Modality.md` 8, decision 3), which is a decision for a local change, not phase 1.
- **The page's text is end-user prose** (CLAUDE.md, *End-User Prose*): no term that exists only inside
  Mila -- not "session process", "stream", "schema", "channel" or "front end" -- in anything the page
  shows. "Thinking", "context window", "model", "install" are the reader's words, as the console already
  uses them (`Chat.ConsoleFrontEnd.ixx`, `printHelp`).
- **Code follows CLAUDE.md's naming rule** in JavaScript too: no abbreviations in identifiers
  (`message`, not `msg`; `conversation`, not `conv`).
- **Realistic content in the mock:** the weather tool's definition is
  `Apps/Chat/Prompts/tools-weather.json`, and the console shows a tool call through
  `ConsoleRenderer::printToolCall` (`Chat.Renderer.ixx`), which is what `summary` carries.
- **Model text is untrusted.** It never reaches `innerHTML` unescaped: raw HTML in a reply renders as
  text, links are `link.open`, images in markdown are not fetched.
- **One transport interface** (`transport.js`): `send( message )`, `onMessage( handler )`, and
  `pathForFile( file )`, which resolves a dropped or picked `File` to its path on disk, or to null where
  the window cannot. Two implementations in phase 1: Electron's bridge (section 6.2), exposed by its
  preload script as `window.mila`, and a mock, chosen when `window.mila` is absent. Nothing outside
  `transport.js` names Electron. The page targets Chromium only: the window is Electron everywhere.
- **State is reduced from messages**, in a module with no DOM access (`state.js`: `reduce( state,
  message ) -> state`), so the page's behaviour is testable without a browser.
- **The mock** (`mock/`) plays scripted scenarios over the schema with realistic timing, and answers
  requests as the session would. It is one implementation used two ways, so it has no DOM access: the
  page's mock transport calls it directly in a browser, and a Node wrapper serves it on stdio as a mock
  session process speaking JSON lines (section 4, *Transport*), which the window starts in place of the
  real one (section 6.2). Scenarios, each selectable from a dev-only menu (`?scenario=` in the URL, or
  the mock session's `--scenario` argument):
  1. Gemma reply streamed: thinking, a `get_weather` tool call the rules allow and its result, more
     thinking, an answer with a table and a code block.
  2. Llama reply buffered: one `turn.text` per round, at the end.
  3. A reply stopped by the user mid-stream.
  4. A reply ending on `length`, and one on `context`.
  5. No model loaded, then a load with progress, then a load refused with the refusal's text.
  6. An image attached to a model with the modality, and refused on one without.
  7. Seven conversations over two weeks, among them a plan stopped partway, files written and a reply cut short,
     which the workspace's overview, *All chats* and Activity show; open, rename, delete.
  8. A first run, nothing installed: the welcome, the licence accepted, the published list planned for this
     computer, the suggestion installed with its progress and loaded, the conclusion, a remove.
  9. Detail `all`: log lines in the drawer.
  10. A reply of 20,000 tokens, to see that appending stays smooth.
  11. A tool call that asks first (section 4.5): allowed, the reply continues with the result; denied, the
      model says it could not check and answers without it. A second message in the same conversation
      after *Allow in this conversation* runs the call without asking.
  12. Scenario 8 with the model hub unreachable: the first run says so and offers *Try again*.
  13. Models installed and the licence not yet accepted: the welcome and the licence, then the remembered model
      opens.
  14. Mila asks for a folder (`Apps/Assistant/AssistantInterface.md` 5.5): chosen, the reply goes on in it; declined, without
      files.
  15. A page that tries to direct Mila (`Apps/Assistant/AssistantInterface.md` 5.6): the page is read with the person's leave,
      and the search it asks for is asked once or not at all, saying what the chat has read and that the person did
      not write those words.
  16. A workspace with projects (`Apps/Assistant/AssistantInterface.md` phase 4): three projects holding some of the chats, and
      scenario 14's turn, whose folder question in a project of two folders offers both.
  17. What Mila created (`Apps/Assistant/AssistantInterface.md` phase 8): scenario 16 with a chat's files written in a plan's
      step, one changed on disk since, each opening in the file view.
  18. Going somewhere by asking (`Apps/Assistant/AssistantInterface.md` phase 5): scenario 16's workspace, where *Open the
      calculator project* opens it and *show my projects* opens them through `open_place`, and a question about what an
      earlier chat said is answered through `search_workspace`, naming the chat.
  19. Mila proposes a project (`Apps/Assistant/AssistantInterface.md` 5.4): scenario 16's workspace, where loading CSV files
      into DuckDB has Mila ask in words whether to make a project of it.
  20. What Mila understands (`Apps/Assistant/AssistantInterface.md` phase 7): scenario 16's workspace, Kyoto in November with a
      note and Calculator app with one, another beside it from a chat that read a page, and instructions Mila suggested, under *Needs you* until
      they are used or declined; a first message in a new chat in Kyoto is given its note by the app's
      own call, and Mila notes what the turn changed at its end.
  21. The onboarding (`Apps/Assistant/AssistantOnboarding.md` 4.3 and 4.4): nothing installed and the terms not accepted; the
      welcome, the Terms and Conditions, Getting Mila Ready, whose Download starts the download of the model for this
      computer, and What Mila Can Do while it runs, then the full Getting Mila Ready pane until it has loaded, and the
      workspace on the interview's chat, Mila's opening words first and a scripted reply to each answer: the name kept,
      the uses kept, which ends the setup, Mila asking what to start with, and the chat going on as the person's first
      (round 13).
  22. Launching again part way through the interview (`Apps/Assistant/AssistantOnboarding.md` 4.4): the terms accepted, the
      model installed, the panes gone through and the interview's chat stored on an earlier launch; the Workspace, the
      chat waiting under *Needs you*, with no pane shown.
  23. A project's app (`Apps/Assistant/AssistantProjectApps.md` 12.2, step 1): scenario 16's workspace with a Running project
      that opens on its app, written by hand as Mila would write it, showing five weeks of runs in the window's theme.
- **Tests:** `node --test` over `state.js`, the markdown renderer and the mock's scenario scripts; the window's frame
  for a project's app is checked in Electron itself (`npm run test:frame`, `Apps/Assistant/AssistantProjectApps.md` 4.5). No
  committed test dependency beyond Node itself. The visual checks of phase 1's gate may use whatever
  headless browser the building session has, with nothing of it committed.

## 6. The session process and the window

### 6.1 The session process (phase 3, local)

A C++23 program in `Apps/Assistant/Session/`, linking the Mila library and nothing of Chat's (since `+105`),
built wherever the library builds with a GPU backend -- Windows and Linux on CUDA, macOS on Metal: it reads
section 4.2's requests from standard input and writes section 4.1's events to standard output (section 4,
*Transport*). One loaded model per process, and one stream for the window (section 4, *Streams*).
Generation runs off the thread that reads requests, so
`turn.stop` is read while a reply is streaming. It never draws, and it is testable headless: a script
writing request lines and reading event lines is a complete client.

It stays thin: a layer over `Mila::Agents` -- one agent today, with workers beside it on the same model to come
(`AssistantMasterSession.md` 4.3) -- that translates between the schema and the agent (built `+105`). What it keeps of its own is the
app's: its settings, its prompt and tools, the words it says, and the round measurements, which are
diagnostics and so the consumer's. Anything the session process would have to grow to serve a client belongs in
`Mila::Agents` instead.

**As built:** `mila-session` (`Assistant.SessionProcess.ixx`, `Assistant.ConversationStore.ixx`):

- **Settings of its own** (3.7), in `settings.json`, which the Settings view writes
  through `settings.set`. Its flags are `--model`, `--context-length` and `--device`, each standing over the kept
  settings for the run, plus `--workspace <dir>` for the store of 6.3 and `--projects-folder <dir>` for the projects' own
  folders (6.2). The first defaults to the `Assistant` area of the person's Mila folder,
  `%LOCALAPPDATA%\Mila\Assistant` (`~/Library/Application Support/Mila/Assistant` on macOS,
  `$XDG_DATA_HOME/mila/assistant` on Linux; AssistantInterface.md 8), with
  `settings.json` at its top. The model store is the folder's `Store`, beside it. A
  model named by `--model` that will not open ends the run (exit 4); the one the settings remember is said in the
  page's no-model state instead.
- **Changing model** checks the name with `Agent::check` before the resident model is released, so a name that will
  not open leaves it working; one that does not fit the card is found only after the release, and the model it
  replaced is then loaded again (`Assistant.ResidentAgent.ixx`). A change of model clears the conversation; a change of
  context keeps it, refused below what the conversation already takes. The automatic context has no ceiling of the
  app's: the planner caps it at the model's trained maximum (`Archived/Agents/SessionInventory.md` decision 1).
- **The prompt and the tools:** `Apps/Assistant/Prompts/general.json`, read by `Assistant.PromptFile.ixx`, names each tool
  `Mila::Agents` provides and describes each of the app's own; `interview.json` is the setup's. Every file tool opens
  through its call's grant (`ToolCalling.md` 3.4), so a path, link or junction leading outside the folder is refused; the
  page reader and web search fetch through it, so they reach public addresses only. A page is read as text
  (`Agents.HtmlText`) in parts of 40,000 characters, over at most five redirects and 4 MiB.
- **Two threads.** The one that started the process does all session work, model loads included; a second
  reads requests. It answers `turn.stop`, `turn.tool_decision`, `model.install_stop`, `app.active` and `app.background` itself, since the session's thread is inside the
  reply or install they are about, and refuses a `turn.send` while a turn is queued or running, so the refusal does not
  wait for it. Every other request is queued and answered in order. End of input stops a reply or an install in
  flight, as `turn.stop` does, and ends the process; an install it stops keeps what arrived, unlike
  `model.install_stop`. The window waits up to 5 seconds for that before it quits.
- **A tool call is announced when the session answers it**: `turn.tool_call` arrives after the round's
  `turn.round_end`, then `turn.tool_approval` when it asks; a tool allowed for the conversation sends
  `turn.tool_call` and `turn.tool_result` together. Call ids are the process's own; the library's `ToolCall` has
  none.
- **`thought_tokens`** is the round's reasoning text encoded again (`RoundStats::reasoning_tokens`), which can
  differ from what was sampled by a token or two; Llama, whose reply Chat parses itself, reports 0.
- **An attachment the model cannot take is refused, by name.** `session.state` lists `image` where the loaded model reads
  pictures, Gemma 4 and Qwen 4 35B-A3B with their image weights on Windows with CUDA; for any other model, and for anything but a picture,
  `attachment.add` answers `attachment.refused` with the reason (`../../Agents/Messages.md` 8). Audio is v0.22.0's (`Gemma4Modality.md` 5.7).
- **The stored conversation also keeps `turns`**, the history as the model read it (6.3), so a reopened
  conversation is prefilled exactly rather than rebuilt from what the page shows.

### 6.2 The window (phase 1, against the mock session)

Starts the session process, hosts the page, and relays messages between them (section 4). Its rules
for any client that hosts the page: the page gets no file-system or process access beyond the bridge's three calls
(`send`, `onMessage`, `pathForFile`); every message from the page is checked to come from the page's
own origin; developer tools and the default context menu are off in release builds; links go to the
system browser.

**The window is Electron** (2026-10-20: one presentation layer), in `Apps/Assistant/Window/`:
one window application for Windows, macOS and Linux. Its main process spawns the session process with
Node's child-process API and relays lines; a preload script exposes the bridge as `window.mila`, with
context isolation on and Node integration off in the page. One engine (Chromium) everywhere.

**Its program is `Mila`** (`Mila.exe` on Windows), in a product named Mila Assistant, and it keeps
Electron's own data in the `Assistant/Window` area of the person's Mila folder (`window-folder.js`, beside the
workspace, AssistantInterface.md 8), set before Electron is ready so the product's name never decides the folder.

- **The page's address is `mila://app/`** (`mila://chat/` until `+105`), a standard, secure scheme the window registers and serves
  from the page's own folder, nothing outside it (`Window/src/page-protocol.js`). That address is the
  origin every message from the page is checked against, and the `'self'` of section 5's policy.
- **The icon is the Mila mark**, the website's (`Web/static/mila-mark.svg`), rendered to
  `Window/icons/icon.png` (512 px) and `icon.ico`; the brand's mark is the app's.

- **Costs, accepted:** Electron ships a new major about every eight weeks and supports the latest three,
  so keeping the window's Chromium current is ours; a Node and npm toolchain beside the C++ build, for
  the window only; about a hundred megabytes of Chromium in the package.
- **On macOS** it has the platform's window pieces: vibrancy (including a `sidebar` material),
  repositioned traffic-light buttons for a frameless window, sheets for modal dialogs, rubber-band
  scrolling (Electron's `BrowserWindow` documentation).
- **To confirm from Electron's documentation before the window is written:** how a dropped `File` becomes
  a path (`webUtils.getPathForFile`).
- **Which session it starts:** the session the package carries (`resources/Session/`), or in development the
  copy staged for packaging (`Window/session/`); `MILA_SESSION` names another program, and `--scenario <n>`
  runs the mock session (section 5) instead. It answers `folder.choose` with the system's folder picker, and the
  page's `ready` with `about`: the login name from Node's `os.userInfo()` and the app's version. The mock stays for development and is not packaged, so a packaged
  build has no `--scenario` (2026-10-26).
- **A test workspace, in development**: `--workspace <dir>` starts the session with
  `--workspace <dir>/Workspace` and `--projects-folder <dir>/Projects`, keeps Electron's data in `<dir>/Window`, and
  leaves the taskbar's list and the Dock's menu alone, so a run touches none of the person's own chats, projects or
  window and starts beside their Mila, its lock being its own (`Window/src/test-workspace.js`). A packaged build has no
  such flag. The session's `--projects-folder` stands in for the documents folder's `Mila` (AssistantProjects.md 10.1).
- **The package:** Electron and the packager pinned to exact versions in `package.json`, with the lock
  file committed; `node_modules/` and build output ignored by a `.gitignore` inside the folder. The
  product name is "Mila Assistant" (application id `me.toddt.mila`, section 9). electron-builder documents building
  Windows targets on Linux through Wine, or its `electronuserland/builder:wine` Docker image; the window
  has no native Node dependency, which is the case it names as needing a Windows machine. Signing is
  distribution's (section 9).

### 6.3 Conversation store

The session process owns it, so every window gets it equally: one JSON file per conversation (section
4.3 plus `id`, `title`, `model`, `folder`, `project`, the chat's context or null for the Workspace, `project_sessions`, the
work it did in each project, `created`, `updated`, `ended`, and `turns`, the history as the
model read it) in the workspace's `Chats` folder (6.1), never in the model store's folders. The `Conversations` folder of an
earlier build is left unread (`AssistantMasterSession.md`, decision 12). An id is used as a file name only when it is made of
the characters the store gives ids, so an id from the page cannot reach outside the folder. Until Mila or the person names
the chat (`AssistantInterface.md` 4.7, `named`), the title is *New chat*. A chat that has ended carries `ended`, the
time it ended, and is a record that takes no more turns (`AssistantMasterSession.md` 5): an earlier chat opens to be read, and
what the person writes there goes on in the current one. A chat
whose folder no longer exists, or that cannot be granted on this computer, opens without it and says so (`info`).

### 6.4 Attachments

*To change with `../../Agents/Messages.md` 5 and 8, which are not built: pasted text marked as pasted, a pasted picture, a
picture dragged from a web page, a fourth call on the bridge, and pictures kept in a folder beside the chat. What follows is
today's design.*

The page never decodes a file. It previews it with an object URL, asks the bridge for its path, and sends
`attachment.add` with the path; the session reads and decodes it as the console's `/image` does (`Gemma4Modality.md`
5.7: PNG and JPEG; from v0.22.0 a WAV too, mixed to mono and resampled to 16 kHz). Paths, not bytes,
because the window and the session are on one machine and the session decodes anyway. Where the bridge
returns no path -- a picture dragged out of a web page, which is not a file on disk -- the page refuses
it as not saved on this computer. The attach button needs no fallback: a file the window's picker
returns always has a path, so the bridge stays at its three calls. The preview's object URL stays in
the page and is never sent. In the mock, an attachment is accepted or refused by the scenario.

## 7. The session's layer

Until 2026-10-27 the window and Chat's console were two front ends over one Chat session. That session was dissolved: an
agent and its session are `Mila::Agents`' (`../../Direction/Direction.md` 4.3), and each application keeps only its own layer
over them. Mila Assistant's reads its own settings and prompts and offers its own tools; Chat's is part of `mila-chat`.
How the split was made and what it was measured against is in the journal.

## 8. Phases

1. **The page and the window over a mock session.** *Built.*
2. **The session split** (section 7). *Built, and since dissolved into `Mila::Agents`.*
3. **The session process** (6.1). *Built 2026-10-24*, gated by a script driving it over stdio on real models.
4. **The real session in the window.** *Built 2026-10-24.*
5. **Distribution** (section 9, item 4). *Under way:* the installer, the Store package and the Mac's signed build exist; what
   each still needs is `BACKLOG.md`'s.
6. **The features of section 1.1,** each by the phases of its own spec.

**The application's gate on every published model that calls tools:** read files in the chosen folder, edit one, and read a
web page, driven through Mila Assistant, the failures recorded.

## 9. Decisions

Items keep their numbers, which other documents cite.

1. **Names.** The application is *Mila Assistant*, its program `Mila`. A windowed program is not typed, so it carries no
   `mila-` command name. It is its own application, `Apps/Assistant/`, beside Chat in `Apps/Chat/`. The session process is
   `mila-session`, which implies a local session; one reached over a network would be another program.
2. **Positioning.** Mila is the brand, and Mila Assistant its top-level product, for end users; the C++ library is for
   developers, and Chat stays a first-class application for them. The app adds no capability of its own: agent logic and
   tool calling live in `Mila::Agents` (`ToolCalling.md`), and the app's tools are its own code.
3. **Which release.** v0.21.0, with the features `ROADMAP.md` names.
4. **Distribution.** An installer, code signing (an unsigned download is warned on by SmartScreen on
   Windows; macOS needs a Developer ID and notarization) and updates. An end user installs no toolkit, so
   the app carries the CUDA runtime its session needs, under NVIDIA's redistribution terms, and states the
   GPU it needs before the download. *Decided 2026-10-26:* the
   installer carries them, as Ollama's Windows package does -- no separate download and no download on first
   run. The build copies the CUDA libraries the session loads from the build machine's toolkit to beside the
   session program: at CUDA 13.4 `cublasLt64_13.dll` (about 470 MiB) and `curand64_10.dll` (about 57 MiB), the
   runtime itself linked statically (`dumpbin /dependents`, 2026-10-26). Both are in the 13.4 EULA's
   Attachment A, on its conditions: the app adds substantial function, only the app uses them, and its terms
   match NVIDIA's. *Decided 2026-10-26:* the Visual C++ runtime ships app-local, beside the session, from
   the toolset's own redistributable folder. VS 2026's Distributable Code list covers everything under
   `VC\redist` for every edition, so the terms allow either way. Microsoft's redistributable installer needs
   an administrator and a registry version check, which a per-user installer does not have; and a machine whose
   installed runtime is older than the toolset's would not start the session. The cost is that Windows Update
   does not service an app-local runtime, so a runtime fix reaches users in Mila's next release.
   *As built 2026-10-26:* the session's `mila-session` install component (`Assistant/Session/CMakeLists.txt`)
   stages the program, its prompts and the libraries it imports -- found by reading its imports
   (`install(RUNTIME_DEPENDENCY_SET)`), so a toolkit that renames them needs no edit -- and the Visual C++
   runtime (`InstallRequiredSystemLibraries`, which needs a CMake that knows the VS 2026 toolset: Visual
   Studio's 4.3 does, 4.0 does not and is warned on) into `Window/session/`, which the package carries as
   `resources/Session/`; the window's build refuses to run without the program and the runtime.
   *Built 2026-10-27, so the app builds from Visual Studio 2026, not the command line:* the `mila-app` CMake target
   (`Assistant/CMakeLists.txt`) builds the session, stages it afresh and runs the window's build, so the installer
   and `Mila.exe` come from one target in Visual Studio. It needs `npm` found at configure. *Changed 2026-12-06,
   a build defect that showed in one build directory and not another:* `mila-app` is
   part of ALL, on every platform, and repackages only when what the package carries changed -- the session, its
   prompts and licence, MXC's library, the page (less its tests and mock) and the window's source, icons, packaging
   scripts and package files -- so a build that changes none of them costs about a second, and one that does about a
   minute. Outside ALL, the person's build never made the installer, and the installers they ran were packaged from
   another build directory. `MILA_PACKAGE_ASSISTANT` (on) turns it off, as the CI build that only compiles does;
   `mila-app-store` is still built only when asked for.
   *Built 2026-10-31 (`ContainedPrograms.md` phase 3):* with `MILA_ENABLE_MXC` on and `MILA_MXC_LIBRARY` naming
   MXC v1.0.1's `mxc_ffi.dll` (about 6 MB, MIT), the component carries it beside the session with MXC's licence as
   `MXC-LICENSE.md`; the session loads it from there only when *Run commands* is on. Moved to MXC v1.1.0's
   (about 8 MB) on 2026-11-17, and to v1.2.0's (about 6 MB) on 2026-12-07; what ships is an unrouted build of Mila's
   own (`ContainedPrograms.md` 4.10).
   *Decided 2026-11-27:* v0.21.0 submits Mila Assistant to the Microsoft Store, as an
   MSIX package the Store signs and updates.
   *Built 2026-11-27, the Microsoft Store's package* (about 650 MB): electron-builder's `appx` target
   (`build:windows:store`), made by the `mila-app-store` CMake target, which stages the session afresh as `mila-app`
   does. The product is reserved in Partner Center as Store ID 9NFZ80TLMS5W, publisher "Todd J. Thomson", and its
   identity is in `package.json`. `packaging/build-store.mjs` packs with the installed Windows SDK's `makeappx`, since
   the one in electron-builder's downloaded kit does not start. Windows redirects a packaged app's new folders under
   `AppData` to a private place, and the Mila folder is shared with `mila-store` and `mila-chat`, so the package turns that
   off: `icons/AppxManifest.xml` is electron-builder's template with `desktop6:FileSystemWriteVirtualization` disabled and
   the restricted capability `unvirtualizedResources`, which the submission must justify. Installed that way the
   session starts, the onboarding begins, and the app writes the shared `%LOCALAPPDATA%\Mila`, nothing redirected.
   What is left is `BACKLOG.md`'s item.
   *Decided 2026-12-02:* Mila Assistant for the Mac is the signed, notarized
   download, and not in the Mac App Store: Mila without commands is not Mila, and commands run
   through MXC on every platform (`../../Agents/ContainedPrograms.md` decision 16). The Store requires the App Sandbox, and macOS
   refuses a second sandbox inside it: `sandbox-exec` and `sandbox_init` both fail there (macOS 27.2.1, a probe signed
   ad hoc), and MXC's Seatbelt backend starts every run with `sandbox_init`. Measured the same day: a program compiled
   inside the App Sandbox is quarantined and refused, with `files.user-selected.executable` too, and `/usr/bin/git`
   and Homebrew's tools are refused; the model store and `Documents` are the app's own container's, the person's
   folders reached only through the picker and a security-scoped bookmark, which a running child is not given. The app
   itself ran there, signed ad hoc on Electron's Mac App Store build: window, session, Metal, a model installed.
   The download's certificate is Developer ID Application, Todd Thomson (47XV88ZQ6M), made 2026-12-02, and expires
   2028-01-01: an app already signed runs on, and an update needs a new one.
   *Built 2026-11-17 (0.21.0-dev+152):* the component carries every third-party licence text in `Licences/` beside
   the session, each named in `NOTICE.md` *What Mila Assistant carries*; the install fails without one and the
   window's packaging refuses a session staged without the folder. *Changed 2026-11-17 (+153):* each text is in
   `Licences/<name>/` under its own file name, `<name>` being NOTICE.md's (`Licences/nlohmann/json/LICENSE.MIT`,
   `Licences/MXC/LICENSE.md`), so the window shows the folder's path as the name. electron-builder keeps Electron's
   and Chromium's licences at the app's root on Windows and Linux but deletes them from a Mac app; the Mac package puts
   them back in its `Resources` (`package.json` `mac.extraResources`, carried into `mac-signed.config.mjs`), and every
   platform's build fails afterwards unless the app carries both and the session's (`packaging/check-licences.mjs`).
   *Decided 2026-11-14:* the Mac's first testers get a Developer ID build, signed, notarized and handed out as
   a disk image, not TestFlight. TestFlight takes only a Mac App Store build, and the store's App Sandbox would move
   the model store into the app's container, need the inherit entitlement on `mila-session` and a security-scoped
   grant for every folder the agent works in -- work that belongs with a decision to sell through the store.
   *Decided 2026-11-14:* the app ID is `me.toddt.mila`, kept as it is; a person's own settings are tied to it.
   *Built 2026-11-14:* `npm run build:mac:signed` on the Mac (`Window/mac-signed.config.mjs`) takes the package's
   build configuration and signs with the Developer ID Application certificate in the keychain, under the hardened
   runtime, with JIT the one entitlement (`Window/entitlements/`), notarizes, staples and builds the disk image;
   it refuses to start without the session or notarization credentials (a `notarytool` keychain profile,
   `APPLE_KEYCHAIN_PROFILE`), since electron-builder 26 otherwise skips notarization with a warning, and ends by
   asking Gatekeeper to assess the app. `build:mac` stays the ad hoc folder for development.
   *Decided 2026-11-14:* nothing the session loads comes from a developer's toolchain. LLVM's C++ runtime is
   linked into the program (`cmake/CxxRuntime.cmake`, `Dnn/Compute/Devices/Metal/MetalBackend.md` Phase 8), loaded hidden so a Python
   extension exports none of it; a Mac build directory configured before then needs `CMAKE_EXE_LINKER_FLAGS` unset
   once, since the preset's old dynamic flags stay in its cache. OpenSSL goes with libcurl on a Mac, for a transport on
   Apple's URLSession: Mila's rule is TLS from the operating system, macOS has no OpenSSL an app may link, curl
   dropped Secure Transport in 2025, and Homebrew's OpenSSL trusts Homebrew's certificate file rather than the
   Keychain. *Built 2026-11-14:* Apple's URL loading for downloads and Network.framework for a grant's checked
   network (`HttpClient.md` section 9); a Mac build loads nothing from outside macOS.
5. **Math.** Shown as source; a vendored math renderer later, or never.
6. **Windows, macOS and Linux** have the same features, by design (CLAUDE.md).
7. **No activities, and no catalogue of models on the main path.** The model-catalogue layout of LM Studio and its peers
   was declined for the reason in section 1. Four activity cards replaced it on 2026-10-26, and one general-purpose
   conversation replaced them on 2026-11-16 (3.1). Nothing guesses what the person is doing from the text they type.
8. **One page, one window, one session process** (2026-10-20). The page is HTML, so one page serves every platform; the
   session is its own process, so the window's language is free; the window is Electron, so there is one presentation
   layer. Considered and declined:

- **WinUI 3** -- native controls, the Fluent look and no web view process. Windows-only, so nothing in it
  carries to macOS; its cross-platform routes (Uno, MAUI) are .NET, which would put the window on a .NET
  binding rather than on the session; and its XAML compiler is driven by MSBuild, where a CMake build has
  been reported missing the generated headers and Clang is unsupported (Windows App SDK issue 1156,
  open).
- **A native shell per platform, written here** -- Win32 over WebView2, `WKWebView` on macOS; no
  third-party dependency, and the system keeps each engine current. Declined for one presentation layer:
  it is one shell per platform and two engines to test the page in, and on Windows a dropped file's path
  depends on `postMessageWithAdditionalObjects`, whose documentation is not consistent on which objects
  it carries.
- **webview/webview** (an MIT C/C++ library over WebView2, WebKit and WebKitGTK) -- no third-party
  dependency for the window shell.
- **The session inside the window's process** -- the first draft of this document. It tied the window to
  C++ and to one native shell per platform, and let a fault in either side take down the other.
- **Electron with the session as a Node native addon** -- an addon is rebuilt against each Electron
  major's ABI, through C++23 modules and CUDA; the child process needs neither.
