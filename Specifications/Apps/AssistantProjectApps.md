# Mila Assistant's Project Apps: an App Mila Builds for Each Project, and Connectors that Bring It Data

How a project node gets an app of its own: a view Mila writes and keeps changing as the person works with it,
built from a kit of Mila's parts, shown in a frame that holds it, and fed by connectors that bring data into the
project. Running, with a watch's activity files, is the worked example; nothing here is specific to it.

**Status:** design, round 1 (2026-12-11), in v0.21.0 (12.1). Step 1 of the plan (the frame, over the mock) is built
on Windows, its checks passing, and not yet seen by Todd; macOS and Linux are not yet run (12.2). Todd set the
direction the same day, and section 2 is what he decided; everything else is *proposed* in `../Direction/MilaVision.md`'s sense unless it
quotes Todd, and is expected to move as it is built and used (MilaVision 1.2, *How we get there*). Section 12 is the
implementation plan, built on Windows first; section 13 lists the questions for Todd.

---

## 1. The idea

Todd, 2026-12-11: "a project node would have not only a dashboard but an "App for that" ( or maybe it is a "smart"
dashboard ). My thought is that Mila can build "Apps" for itself to help users reflect and work with the projects they
create. The "App" is rendered as a view component that can change over user chat sessions to reflect whatever the user
wants from a project." Then: "Mila creating an app (iPad, android like) like view. It is a general concept and can
apply to any Mila project."

MilaVision 1.2 pictures a node as "a container with general information, knowledge, connectors to datasources", and
`AssistantWorkspaceNodes.md` builds its identity, journal and tree. This adds what the person sees of a project's
knowledge and works with every day: an app that is the project's own, and that grows with it.

**The frame of it** (Todd, later the same day): "a project app is your local, private, secure app tailored to you.
Brought to you by Mila. Your workspace is your iPad. In essence this is a new operating system centered around you,
for you. All local, private secure." Read as a design, the analogy assigns each part its role (*proposed*):

| On a tablet | In Mila |
|---|---|
| The home screen | The Workspace, its projects the apps on it |
| An app, from a store, the same for everyone | A project's app, built by Mila for this person and changed by talking with Mila |
| Input by taps, forms and menus | Input by conversation, with a few fixed controls (Todd, below; section 4.7) |
| The app's sandbox and the permissions it was granted | The frame (4.5): no network, no files, nothing but the window's messages |
| The system that grants permissions and asks the person | Mila's gate (`../ToolCalling.md` 3.3) |
| A driver, and a device offered to the app that wants it | A connector, and a device plugged in offered to the project that reads it (section 6) |
| Apps sealed from each other, since their makers do not trust each other | One person's workspace, open to them and to Mila at every level (below) |

**The workspace is the person's own** (Todd, the same day, correcting Claude's first reading of the analogy, which had
sealed each app to its own project): "The workspace is the user's own. Semantic and structured search for the human
user and Mila agents are allowed at any level." A tablet seals its apps apart because they come from makers who do not
trust each other; every app here is Mila's, for one person, over that person's own things, so there is no wall between
nodes. What is still kept apart is content from outside, by its labels (`AssistantInterface.md` 5.6, MilaVision
section 8), wherever it is read from.

**Its input is conversational** (Todd, the same day): "the difference between a standard ( haha, old style ) app is that
the mila app input is conversational ( perhaps there are could be some static nav/function)". Section 4.7.

Two consequences follow. **An app runs without the model:** it is code over data tools, so opening a project's app
costs no inference, and the model is used only to change the app or to talk about what it shows: no prefill to open
a view (Todd, 2026-12-03: "We just cannot afford a prefill"). And **the promise is held by
Mila on top of the computer's own system,** not instead of it: Mila's guarantees are what its frames, gate and
containers enforce, and they cannot exceed what Windows, macOS or Linux enforce beneath them.

*Node*, *app* and *connector* are the specs' words here. What the person sees it called is question A.

## 2. Decided with Todd (2026-12-11)

1. **General, for any project.** Running is the example used to think it through ("The running example was a way to
   run through it with something concrete").
2. **Mila writes the app, and builds it from Mila's parts.** Of three choices put to Todd -- (a) Mila writes the app's
   own HTML and JavaScript, (b) Mila writes a declarative description drawn by fixed components, (c) both -- Todd:
   "a is what we are shooting for but a can use B". So the app is code Mila writes (section 4), and the kit of
   section 4.3 is what it is built from where a part fits.
3. **Connectors are general, and may be MCP servers** (Todd: "Mila data source connectors are also general. They could
   be MCP based. Maybe a Mila MCP server evolves").
4. **Project nodes first.** Todd: "Let's focus on project nodes to begin with. The Workspace dashboard could definitely
   use the feature too, but not yet." The Workspace's dashboard (`AssistantWorkspaceNodes.md` question F) stays open,
   and this design keeps nothing from it: the root node gets an app the same way once Todd turns to it.
5. **The workspace is the person's own:** search by meaning and by structure, for the person and for Mila's agents,
   at any level (section 1).
6. **An app's input is conversational,** with perhaps some fixed controls (section 4.7).

## 3. Three parts

| Part | What it is | Whose |
|---|---|---|
| **The connector** | What brings data into the project: files the person puts there, a device plugged in, a service | The app's (Mila Assistant), possibly an MCP server (section 6) |
| **The project's data** | The originals as they came, and what is derived from them for asking questions of | Originals the person's, in the project; derived Mila's, rebuilt from them (section 5) |
| **The app** | What is drawn and what the person does in it, changed in sessions | Mila's writing, in the project, recorded in its history (section 4) |

**Numbers come from code, never from the model's arithmetic.** Weekly distance, a pace trend, a sum: the app asks the
project's data and code answers it (section 5). The model decides what to show, writes the app that shows it, and talks
about it. This is MilaVision 1.2's "the knowledge underneath is a service, not a model" applied to a view.

## 4. The app

### 4.1 What it is, and where it shows

- **An HTML document Mila writes, with what it loads,** run in a frame that holds it (4.5). It talks to the window only
  by messages, in the protocol of MCP Apps (section 8), so the same app could be shown by another host and a connector's
  own view could be shown in Mila's.
- **A project's app is its own view of the project,** in the main pane, as an app on a tablet fills its screen: the
  person opens the project and works in its app, with the conversation in its dock site beside it
  (`AssistantWorkspaceNodes.md` 5.3). Whether it opens first or sits beside the summary is question B.
- **Mila's frame around it always names it** as the project's app, so nothing the app draws can pass for the window's own
  controls or a question from Mila. The app never fills the window without that edge.
- **One app per project** to begin with. A project that wants two views has one app with two pages; whether a project
  holds several apps is left until one is wanted.

### 4.2 Where it lives

*Proposed:* in a visible folder of the project, `App/`, beside `Sessions/` and under the same rule (`AssistantProjects.md`
10.1, as corrected 2026-12-09): **the model may read it, and only Mila writes it**, through the one tool of 4.6. So:

- **The person sees what Mila made** and can take it away with the project; it is in the project's history, so any
  version is restored as any file is (`AssistantProjects.md` 3).
- **The model's file tools and commands cannot change it,** so text that came in from a page or a file cannot get the
  app rewritten without the checks of 4.6, and a command cannot plant code in it.
- **It waits on the same precondition as `Sessions`:** a grant that holds a folder read-only to the file tools, and the
  commands' container doing the same (`AssistantWorkspaceNodes.md` 7). Until that is built, 4.6's tool is the only path
  Mila *offers*, and the folder is not yet closed to the others; phase 1 says so.
- **Open,** as for `Sessions`: a chosen folder that already has an `App/` of its own (question E).

What is in it: `app.html`, any files it loads, and `app.json` -- the app's name, the kit's version it was written for,
and the data tools it uses (4.4). No other structure is fixed.

### 4.3 The kit

Mila ships a small set of parts the app imports, in the window's look (the mark's blue and teal-green,
`AssistantInterface.md`), following the theme and fonts the frame is given:

- **First parts:** a figure (a number with its label and change), a table, a chart over time, a list, and a form.
  Running needs a route drawn as a line from its points, with no map tiles, since tiles come from the network (4.5).
- **The model composes from the kit and writes what it lacks.** A part used often across projects is a candidate for
  the kit; the kit grows from what apps were measured to need, not from a list written here.
- **No app templates.** There is no "running app" or "budget app" shipped: Mila builds each app from the conversation
  and the project's data (Todd, 2026-12-06, on prompts: show its work, "not be pigeon holed"). The kit is the only
  fixed structure, the part Todd's "From an engineering/implementation view we need some structure" asks for.
- **The kit is versioned,** and `app.json` names the version an app was written for, so a change to the kit does not
  silently break an app; an app on an older version is offered to Mila for an update in its next session.

### 4.4 What the app can ask for

Everything the app gets, it asks the window for, and the window answers from the project alone:

- **Data, through the project's data tools** (section 5): `tools/call` on tools visible to the app only
  (`_meta.ui.visibility: ["app"]`), so the model's tool list is not crowded by them, and `resources/read` for the
  project's own resources. Only the tools `app.json` names are answered. **Their reach is the workspace's, at any
  level** (Todd, section 1): an app asks of its own project, a node it holds, or any other node, as the person and Mila
  can (`AssistantWorkspaceNodes.md` 6), by structure (the data tools' tables) or by meaning (search). What it reads
  keeps its labels, and an app only shows; anything that acts is Mila's, through the gate (below).
- **What the person is looking at, given to Mila** through `ui/update-model-context`: the run selected, the range shown.
  It reaches the session at the next message, as MCP Apps allows, so a click costs no model work; the person sees that
  it was given.
- **A message to the session** through `ui/message`: *proposed,* it is put in the input for the person to send, never
  sent unseen, since the app is Mila's writing and a message from it would otherwise speak as the person.
- **A link** through `ui/open-link`: the window's own sheet for a link, as for any other.
- **Calls that change something** from a fixed control (4.7) -- logging a run, setting a goal -- are a later step
  (12.6); asked in the conversation, they are Mila's calls as any other. Each is a call of Mila's through the gate
  (`../ToolCalling.md` 3.3), with the person's rules and the mark of `AssistantInterface.md` 5.6: a button Mila wrote
  is Mila's call, and the person's click on it is not the person's answer to a question the gate would ask.

### 4.5 The frame that holds it

*Proposed, every claim measured before it is kept, on each platform's window:*

- **A frame with scripts and nothing else:** no same origin, no forms posting out, no pop-ups, no top navigation, no
  downloads; no permission for camera, microphone, location or clipboard.
- **No network at all:** the content security policy is MCP Apps' default (`connect-src 'none'`, images and media only
  from the app and `data:`), fixed by the window. An app declares no outside domains, and a connector's view that
  declares any is not shown until that is designed.
- **Through a proxy frame on an origin of its own,** as MCP Apps requires of a host that is a web page; Mila Assistant's
  window is a page in Electron, so it takes the stricter reading. Each project's app gets an origin of its own, so no two
  apps share storage.
- **Every message is checked and recorded:** malformed ones refused, every call the app makes in the project's journal
  with the app as its source.
- **Limits:** memory and time for a frame, so an app that loops is stopped and Mila is told (4.6).

**Measured on Windows, Electron 44, 2026-12-11** (step 1; kept as `npm run test:frame` in `Apps/Assistant/Window`, 42
checks, each made to fail once by removing what it checks):

- **Every frame has a process of its own.** The page, each project's proxy and each app ran in four different
  processes, and an app looping for four seconds left the page's timers on time (its largest gap 24 ms against a 20 ms
  beat). So the app stays a frame of the page, and the `WebContentsView` of step 1 is not needed.
- **The policy closes what it names.** Fetch, XHR, images, styles and fonts, scripts, WebSocket, EventSource, a beacon,
  prefetch, a frame of the app's own and a form all failed and reached nothing, and the app's attempt to navigate
  itself was refused by the proxy's `frame-src` before the window saw it. The parent's and the window's documents, the
  page's bridge, `window.open`, navigating the window, every storage (local, session, IndexedDB, cookies, cache), the
  camera, location and downloads were all refused; the app's origin is opaque, so two projects' apps share nothing.
- **WebRTC is the way out a policy does not close.** An app reached a listener on this computer over UDP; held to a
  proxy, it still reached one over TCP. With WebRTC held to a proxy *and* the window's proxy an address on this computer
  where nothing is offered, loopback included, nothing was reached by any of the ways above. The window now does both
  (`Window/src/app-frame.js`); nothing in the window uses the network, since the session's process makes every request
  Mila makes.
- **As MCP Apps requires,** the proxy's own frame has scripts and its origin (`allow-scripts allow-same-origin`), and
  only the app's frame inside it has scripts alone. A permission the page has (writing the clipboard) is now given to
  the page's own document only, never to a frame inside it.

Not measured: a name looked up by a WebRTC server address, which goes to the proxy unresolved if Chromium does as its
SOCKS 5 handling says; and anything on macOS or Linux.

**Whether the frame needs the person's grant is question C.** `AssistantProjects.md` 4.6 makes running a program Mila
built a grant of the harness, warned and given per build, because a program reaches what the person can. The frame is
meant to reach nothing but the window's messages: no file, no network, no screen outside its box, no keyboard unless it
has focus. If the measurements of phase 1 show that, the proposal is that an app runs without a grant, as a page the
window draws; if any vector stays open, it is a grant like *Run*.

### 4.6 How Mila builds it and changes it

- **In a session, when the person asks,** or when Mila offers and the person agrees (whether Mila may make one unasked is
  question D). The model has the project's data tools to look at what there is, and the kit's description.
- **One tool writes it:** *proposed* `change_app`, taking the files that change. The window loads the new version in a
  hidden frame first and gives back what went wrong -- a script error, a part used wrongly, a data tool not named in
  `app.json`, nothing drawn -- as the tool's result. Only a version that loads replaces the shown one.
- **Every change is an entry in the project's journal** (`AssistantWorkspaceNodes.md` 3), `kind: app.changed`, `by` the
  model, `rests_on` the session it was asked in, and is in the project's history, so *put back the app as it was* is a
  restore.
- **A broken app climbs the same ladder as any stuck work** (MilaVision 1.1): the errors back to the model, a reflection,
  then a peer. The person always has the last version that worked.
- **Asking:** writing the app is a write in the project, so it follows the project's own rule for writes
  (`AssistantInterface.md` 5.6, rule 1's exception); in an exposed chat the new version is shown before it replaces the
  old one.

### 4.7 Input is conversation

Todd: "the mila app input is conversational ( perhaps there are could be some static nav/function)". An old-style app
is driven by its controls; a project's app is driven by talking with Mila, and its controls are few. *Proposed:*

- **The conversation is the app's input.** It is the conversation beside the app (`AssistantWorkspaceNodes.md` 5.3),
  and what the person asks there reaches the app in one of three ways, which Mila chooses:
  1. **Mila answers in words,** from the same data the app reads, knowing what the person is looking at (4.4).
  2. **Mila changes what the app shows** -- "show me last March", "compare it with my long runs" -- by calling tools
     the app offers, with no change to the app's code. The call's arguments reach the app as MCP Apps delivers a
     tool's input to its view (`ui/notifications/tool-input`, then `tool-result`). **The model's tool list does not
     change with the app:** a change to the offered tools, like one to the system prompt, makes the next round read the
     whole conversation again (MilaVision 1.1, *Measured cost of changing it mid-turn*: 47,390 tokens in the retry), and
     opening a project must cost no prefill. So the session offers one fixed tool, *proposed* `show_in_app` (a command's
     name and its arguments), and the commands an app takes are listed in its `app.json` and given to the model as data,
     in `read_app`'s result. MCP Apps also lets a view declare tools of its own (`appCapabilities.tools`); Mila does not
     offer those to the model as tools, for the same reason.
  3. **Mila changes the app** (4.6), when what is asked is something the app cannot yet show or do.
  Telling 2 from 3 is the model's, and is measured in phase 2: a view changed by rewriting the app every time is slow
  and wears the app out.
- **A few fixed controls,** which the app draws where a word would be slower than a touch: moving between its pages, a
  range, a refresh, a frequent action. Every one has a conversational path as well, so nothing is reachable only by
  touch.
- **The input is the window's,** never the app's: the app draws no text box that speaks to Mila, so what is typed to
  Mila is always typed in Mila's own input, and what the app shows can never pass for it.

## 5. The project's data

- **Originals stay as they came,** where the person can see them: files the person put in the project stay where they
  put them, and a device's are copied in unchanged, since a device need not keep its own (MilaVision 6 keeps originals
  where they are; a device that may forget them is the exception), in a folder the connector and Mila choose with the
  person (no fixed `Data/`). They are the person's, and deleting one removes what was derived from it.
- **What is derived is Mila's,** in the project's `.mila`, rebuilt from the originals whenever it is lost or the parser
  changes: tables of what the originals hold (for running: activities, laps, samples).
- **The data tools are code, not a model:** list what there is, describe a table, and ask a question of it, answered
  deterministically; and search, by words and by meaning, over any node or the workspace (section 1). **Search by
  meaning is required for the whole to come together, and is not yet designed** (Todd, 2026-12-11: "semantic search is
  required for this to all come together, but we have not yet designed it. It's coming"). It needs an embedding model
  the library does not run today, which is library work (MilaVision 1.2, *Search is the way into the whole*), and its
  design is its own; this one uses it through the data tools once it exists. Phase 1 searches by words and structure.
  The same tools are offered to the model in the project's sessions, so Mila and the app read the same numbers.
  *Open:* the store and the query language, 12.1 decision 4.
- **How data is labelled:** the journal's `exposed` and `standing` carry over. A watch's samples are the person's own
  record; text in an original (an activity's name, a note) is content that may not direct Mila until question F is
  answered, as the person's own files are today (`AssistantInterface.md` 5.6).

## 6. Connectors

- **The first connector is the person's own files:** files put in the project, read by Mila's parsers. It needs no
  process and no protocol, and it is enough to try the app (phase 1).
- **Connectors are MCP servers after that** (Todd, section 2): a server's tools and resources join the session's tools
  as `../ToolCalling.md` section 6 sketches -- everything a server says untrusted, a changed tool list withdrawing its
  approvals -- and a connector may bring a view of its own, shown in the same frame.
- **The MCP client belongs in `Mila::Agents`,** since tool calling is that API's structure and a developer should be able
  to do the same (MilaVision section 2's second rule); this moves `../ToolCalling.md` 6's "later" forward. It is a
  `Lib/Src` change, Todd's to direct (question G). The window as a host of views, the kit and the stores are Mila
  Assistant's.
- **A connector Mila did not write is outside code** running with the person's rights, so it runs in the container a
  command runs in (`../ContainedPrograms.md`), with only the folders and network its grant names, and installing one is
  a grant the person gives. Linux's container is the gap `AssistantProjects.md` 4.6.1 records for *Run*, and it applies
  here the same way.
- **A device that starts its connector when plugged in** (the watch on USB): each platform tells an application a device
  arrived by its own mechanism -- a device notification on Windows, IOKit on macOS, udev on Linux -- and how the watch
  shows itself decides how it is read. *From recall, not yet checked:* newer Garmin watches appear as MTP devices, not as
  a disk, which Windows reads natively and macOS and Linux need a library for; Garmin publishes an SDK for its FIT
  format, whose licence is read before it is used. Each is measured on all three platforms before the phase is planned.
- **While the window is closed,** a connector would need Mila running in the background, which `AssistantInterface.md`
  keeps out of the design until its phase 11 (question H). Until then a device plugged in is read when Mila is open, and
  one plugged in earlier is read when Mila next opens.

## 7. A Mila MCP server, later

Todd: "Maybe a Mila MCP server evolves." A server would offer a project's data tools and its app to other hosts. That
sends the person's data out of Mila's window, so it falls under MilaVision section 3's rule for anything that leaves --
seen and approved -- and is designed once the client side is used. Nothing here depends on it.

## 8. MCP Apps, and where Mila departs from it

MCP Apps is the MCP extension for interactive views (SEP-1865, *Stable (2026-01-26)*, extension
`io.modelcontextprotocol/ui`), read in full 2026-12-11 from
`https://raw.githubusercontent.com/modelcontextprotocol/ext-apps/main/specification/2026-01-26/apps.mdx`. Mila takes its
resource type (`text/html;profile=mcp-app`), its JSON-RPC messages over `postMessage` (`ui/initialize`,
`ui/notifications/tool-input` and `tool-result`, `host-context-changed`, `size-changed`, `ui/resource-teardown`,
`tools/call`, `resources/read`, `ui/message`, `ui/update-model-context`, `ui/open-link`), its tool `visibility`, its
default content security policy and its theme variables. It departs where the spec stops or is looser than Mila's
promises:

| MCP Apps | Mila |
|---|---|
| A view starts from a tool call and lives in the conversation; state and restoring it are future work | A project's app is shown whenever the project is, with no call behind it; the window starts it as if its own call had returned (section 4.1) |
| A host may add `ui/message` to the conversation, asking consent or not | Put in the input for the person to send (4.4) |
| A view may declare outside domains, which a host should warn about | None (4.5) |
| A host may hold a view's tool calls for approval | Every call is Mila's through the gate (4.4) |
| The sandbox proxy is required of a host that is a web page | Taken, the window being a page in Electron (4.5) |

The spec's own loose ends, noted for when it is built: its default policy and its security section's example policy
differ, and the deprecated flat `ui/resourceUri` key is said to be removed "before GA" in a document marked stable.

## 9. Running, worked through

The person makes a *Running* project and copies a month of the watch's activity files into it. In its first session:
"Can you make me something to see my running?" Mila reads the files' tables through the data tools, and writes an app:
this week's distance against last week's, a chart of distance by week, a table of runs. The app opens beside the
conversation.

A week later, in another session: "I'm training for a half marathon in March -- show me whether my long runs are
building up, and pace by heart rate." Mila changes the app: a chart of the longest run each week towards a line for the
race, and pace against heart rate for runs at an easy effort. The change is in the journal, resting on that session;
the old version is a restore away. The person clicks a run in the table and asks "why was this one so slow?"; Mila
already knows which run is selected (4.4) and answers from its laps. "Show me the same week last year" changes what the
app shows through its own tools, and the app's code stays as it was (4.7). "Did my sleep the night before matter?"
reads the *Sleep* project's records beside Running's, since the workspace is open at every level.

Later, with a connector: the watch is plugged in, its new activities are copied into the project and the derived tables
rebuilt; the app shows them the next time it is opened, and nothing about the app changed to allow it.

## 10. Library and app

- **`Mila::Agents`:** the MCP client (section 6), and the gate reading an app's calls as Mila's (4.4). Both `Lib/Src`,
  Todd's to direct.
- **Mila Assistant:** the frame and its host, the kit, `change_app`, the data tools and stores, the parsers, the
  connectors and their discovery.
- **No capability enters the library for the app's sake** (`CLAUDE.md`, MilaVision section 2): what the library gains is
  usable from a developer's own program.

## 11. On every platform

The frame, its host and the kit are page code, the same on Windows, macOS and Linux; the data tools and stores are the
session's, with no platform mechanism. What differs is the connector's discovery of a device and the container a
connector runs in, each named in section 6. A phase is not done while any platform's part is missing, and the window
on Linux is unverified wherever it applies, since WSL runs no desktop.

## 12. Implementation plan

*Proposed, Claude, 2026-12-11* (Todd: "let's work out an implementation plan. This will likely take a number of
consecutive sessions"). Written from a reading of Mila Assistant's code at `0.21.0-dev+188`. Each step is about one
session's work; that is a guess from the size of earlier steps, not a timing. A step ends with its checks run and,
for anything the person sees, Todd's look in the window (UI work is built first and settled by use). Each step names
its part on every platform; a step is not done while one is missing.

**Windows first, with Gemma 4 26B-A4B** (Todd, 2026-12-11: "We will implement and test on windows first using Gemma 4
26b MoE"). Each step is built and tested on Windows, and its macOS and Linux parts follow as the nodes' did
(`AssistantWorkspaceNodes.md` 8); until they do, the step's entry says they are missing. The working model for every
model-driven check is Gemma 4 26B-A4B in its Q4_0 format, at its defaults, and **Gemma 4 12B is the test model for a
computer with less than 16 GB** (Todd, the same day: "The Gemma 4 12b can be the test model for <16gb vram"); the Mac
here, with 16 GB, runs the 12B today, and the 26B-A4B there is `BACKLOG.md` work needing more memory.

**What a smaller computer offers falls out of the measurements** (Todd: "Mila will/may need to feature limit based on
compute. This will fall out of our measurements"). Step 5 measures both models, and what the 12B does well enough --
writing apps, changing them, only driving what an app shows (4.7) -- decides what a computer that runs only the 12B
is offered, the planner choosing by the machine as it chooses a model (`../Deployment/ModelSelection.md`). No limit is
set before that measurement.

### 12.1 Decisions before building

Todd's, each with Claude's lean; steps 1 and 2 need only the first.

1. ~~**Admission to v0.21.0.**~~ *Answered* (Todd, 2026-12-11): "Everything goes into 0.21 . As we iterate through all
   this we may reign back to have a release that doesn't come out in 2028!" Phases 1 to 4 are four items of *The
   Desktop Agent* in `BACKLOG.md`, with a success criterion in `ROADMAP.md`; phase 5 is in the second item. What is
   drawn back goes to `Issues/Vnext.md`, as any item does.
2. **Question C,** a grant for the frame. *Lean:* build without one and let step 1's checks decide.
3. **Question E,** the app's folder. *Lean:* `App/` visible, with the same unbuilt precondition as `Sessions` stated
   (4.2).
4. **The derived store.** No database or XML parser is in the tree today. *Lean:* SQLite (public domain, one C file,
   built on all three platforms), whose SQL is also the data tools' query language; the alternative is tables kept as
   JSON with a query of Mila's own.
5. **The first activity format,** read by step 3's importer. *Lean:* the one Todd's own watch writes and exports, once
   the FIT SDK's licence is read; GPX needs no licence and an XML reader.

### 12.2 Phase 1: the app, shown and changed

**Step 1 -- the frame, over the mock.** Page and window code only, the same on every platform.
- The window serves a second scheme, *proposed* `mila-app://<project-id>/`, beside `mila://app/`
  (`Window/src/page-protocol.js`), giving each project's app an origin of its own; the page's content security policy
  (`Ui/index.html`, `default-src 'self'` today) gains `frame-src` for it.
- The proxy page on that origin holds the app in an inner frame, `sandbox="allow-scripts"` and nothing else, with the
  fixed policy of 4.5; the kit and the app's files are put into that frame's document, since an opaque origin loads
  nothing from `'self'`. How a document's policy reaches the inner frame is measured, not assumed.
- The handshake of section 8: `ui/initialize` and its answer (theme variables from the page's own, display mode,
  container size), `ui/notifications/initialized`, `size-changed`, `ui/resource-teardown`; messages checked and
  logged.
- A project view in the page (`Ui/views/project-app.js`) showing a hand-written example app over the mock's running
  data, the conversation beside it (`AssistantWorkspaceNodes.md` 5.3), Mila's edge naming it.
- **The checks of 4.5, as tests and in the window:** a fetch refused, the parent and the page's bridge (`window.mila`)
  unreachable, no pop-up, no navigation of the window, no storage shared between two projects' apps, and **a loop in
  the app not freezing the window**. That last one decides the shape: if Electron runs the frame in the page's own
  process, the app moves to a view of its own (`WebContentsView`) in its own process, and the plan changes here.
- *Checked:* the page's and the window's tests, and the window on Windows; *Todd looks at it in the window.* Then the
  Mac in its window, and Linux built and tested with its window unverified.

*As built, Windows, 2026-12-11:* the measurements are in 4.5 and decided the frame (no `WebContentsView`) and the
window's refusal of WebRTC. The page asks for an open project's app with `app.open` and is answered `app.loaded`
(`{project, app}`, `app` null for none; *proposed* names, the session's side being step 3), which the real session
ignores today with a line on its error stream. A project with an app opens on it (question B, built as its lean for
Todd to try), Mila's edge naming it and *Project page* beside it, the page's *Open app* back. The example app is the
mock's (scenario 23, `Ui/mock/apps/running.js`), five weeks of runs written into it, since the data tools are step 3.
The host refuses in words what is not offered yet (`tools/call`, `ui/message` and the rest) and records each refusal
in the log. *Not yet:* Todd's look; the Mac's window and Linux's tests.

**Step 2 -- the kit.** Page code, every platform alike.
- `Ui/app-kit/`: a figure, a table, a chart over time, a list, a form, a route drawn as a line; the page's theme
  through MCP Apps' variables; a version number; a short description of each part, written for the model.
- The example app of step 1 rebuilt on the kit. *Checked:* the kit's tests; seen in the window on Windows, then on
  the Mac.

**Step 3 -- the project's data, in the session.** Session code, platform-free.
- Modules of their own, one type each, with bodies in implementation units: the project's app on disk (`App/`,
  `app.json`), the derived store in `.mila` and its tables, and the importer of 12.1's format. Not grown into
  `SessionProcess.cpp`, already 6,388 lines.
- The data tools -- list, describe, query, and search by words over the workspace (`Assistant.RecordSearch` is where
  that starts) -- answered for the page's frame (`app.call`, `app.result`) and offered to the model in a project's
  sessions.
- The importer: files put in the project are read into the store when the project opens or its tree changes (the
  explorer already watches it, `AssistantProjects.md` 4.4); deleting an original removes its rows; the store is
  rebuilt when missing.
- *Checked:* `AssistantSessionTests` and the full suite in `x64-claude-verify` on Windows; then on the Mac and in
  WSL.

**Step 4 -- Mila writes the app.**
- `read_app` (the app's files, its `app.json`, the kit's description and version) and `change_app`, in a project's
  sessions only, through a prompt file entry and a handler as today's tools are offered (`SessionProcess::offerTools`).
  The kit's description is a tool result, never the system prompt, so a project opens with no prefill (4.7).
- `change_app`'s check is a round trip to the page, as a tool's question is today (`turn.tool_approval` and
  `turn.tool_decision`): *proposed* `app.check` and `app.checked`, the new version loaded in a hidden frame and its
  errors returned as the tool's result. With no window to check in, the change is refused.
- `app.changed` in the project's journal (`Assistant.Journal`), its `rests_on` the session; `App/` in the project's
  history with everything else.
- *Checked:* the session's and the page's tests; a change asked in the window by Todd.

**Step 5 -- the gate measurement.** Through the built session, driven by a script in `D:\Claude` as the workspace
tools were (`AssistantWorkspaceNodes.md` 5.2), on Windows: Gemma 4 26B-A4B and Gemma 4 12B, each at its defaults, a
first app from a month of activities, then three later sessions each asking a change. Qwen 3.8 27B is another arm
only if Todd asks for one. Read for the 12B as well: which of writing, changing and driving an app it does well enough
for a computer that runs only it (12, above). Counted: apps that load, changes that keep what
worked, errors fixed from `change_app`'s result, tokens and time per change. Its duration is estimated from one timed
run before the whole is started, and the result goes to a notebook of its own. Phase 1 is done when this is read with
Todd.

### 12.3 Phase 2: conversation as the app's input

**Step 6.** `ui/update-model-context` held by the session and given with the person's next message, as a passage of
their turn and never in the system prompt; `show_in_app` (4.7) and the commands in `app.json`, delivered to the frame
as `tool-input` and `tool-result`; `ui/message` put in the input; `ui/open-link` through the window's own link sheet;
the fixed controls in the kit. **Step 7,** measured as step 5 was: whether the model shows through the app's commands
and rewrites the app only when it must.

### 12.4 Phase 3: MCP connectors

**Step 8,** a design step first: the MCP client in `Mila::Agents` (stdio servers, their tools joining the gate, a
changed tool list withdrawing approvals), amending `../ToolCalling.md` 6. A `Lib/Src` change, Todd's to direct.
**Step 9,** built on Windows, the Mac and Linux, a connector run in the command's container where the platform has
one, and a connector's own view in the frame.

### 12.5 Phase 4: a device connector

**Step 10,** measured before designed: how the watch appears on each platform (a disk or an MTP device) and what
each platform's notice of a device arriving gives. **Step 11,** the watcher and the connector, on all three.

### 12.6 Phase 5 and later

**Step 12:** fixed controls that change something, through the gate. *Later:* the Workspace's app (question F of
`AssistantWorkspaceNodes.md`), search by meaning once it is designed (section 5), connectors while the window is
closed, and a Mila MCP server (section 7).

## 13. Questions

Open, each for Todd:

- **A. The name the person sees:** Todd's "Smart Project App" and "Smart Dashboard", or the project's *App*. In the
  window it is likely only the project's name over its app, with the word in menus and Mila's replies.
- **B. Where it shows:** the project opens on its app, with the summary a click away; or on its summary, with the app
  beside it. Todd's tablet frame (section 1) points to the first: on a tablet, opening an app opens the app.
- **C. A grant for the frame:** the app runs without one once phase 1 measures the frame holding every vector (4.5); or
  it is a harness grant, like *Run*. *Measured on Windows:* every vector tried was held, WebRTC once the window refused
  it (4.5); macOS and Linux to come.
- **D. Mila making an app unasked:** only when the person asks; or offered by Mila when a project's data would gain from
  one.
- **E. The app's folder:** `App/`, visible, read by the model and written only by Mila, like `Sessions`; or inside
  `.mila`, unseen.
- **F. A connector's data:** a device's records counted as the person's own, not exposing a chat; or everything a
  connector brings counted as content from outside until each source is decided.
- ~~**G. The MCP client in `Mila::Agents` in v0.21.0.**~~ *Answered* (Todd, 2026-12-11: "Everything goes into 0.21"):
  in v0.21.0, moving `../ToolCalling.md` 6 forward; its design is step 8, and its `Lib/Src` change is Todd's to direct
  there.
- **H. Connectors while the window is closed:** wait for `AssistantInterface.md` phase 11; or bring that forward for
  connectors alone.

## 14. Relationship to other specs

- `../Direction/MilaVision.md` 1.2 (nodes and their connectors), section 2 (the library's rules), section 3 (what
  leaves), section 6 (originals and what is derived) -- the picture this designs a part of.
- `AssistantWorkspaceNodes.md` -- the node, its journal's envelope, the conversation beside the place, and question F,
  the Workspace's dashboard.
- `AssistantProjects.md` -- the project's folder, history, 10.1's `Sessions` rule taken for `App/`, and 4.6's grant
  for a program Mila built.
- `AssistantInterface.md` 5.6 -- what content may cause, which the app's calls and a connector's data follow.
- `../ToolCalling.md` 3.3 and section 6 -- the gate every call passes, and MCP, client and server.
- `../ContainedPrograms.md` -- the container a connector runs in.
