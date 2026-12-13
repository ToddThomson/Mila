# Mila Assistant's Project Apps: an App Mila Builds for Each Project, and Connectors that Bring It Data

How a project node gets an app of its own: a view Mila writes and keeps changing as the person works with it,
built from a kit of Mila's parts, shown in a frame that holds it, and fed by connectors that bring data into the
project. Running, with a watch's activity files, is the worked example; nothing here is specific to it.

**Status:** design, round 1 (2026-12-11), in v0.21.0 (12.1). Step 1 of the plan (the frame, over the mock) is built
on Windows and the Mac, its checks passing on both, and seen by Todd on Windows; on Linux the page's and the window's
tests pass and the frame's checks are not yet run. Step 2 (the kit, 4.3) is built on Windows with its checks passing,
and seen by Todd there, and pages with Mila in the loop (4.7) are built on it; step 3a (records from the project's
files, read in frames, section 5), 3b (the data tools, for the app and the model) and step 4 (`read_app` and
`write_app`, each version checked in a hidden frame) are built on Windows; a first run is next (12.2). Todd set the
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
costs no inference, and the model is used only to change the app or to talk about what it shows. And **the promise is held by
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
| **The project's data** | The originals as they came, and what is derived from them for asking questions of | Originals the person's, where they came; what Mila makes of them in the project's `Data/`, made again from them (section 5) |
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
  person opens the project and works in its app, with the conversation below it in the main area, never in a side
  panel (`AssistantWorkspaceNodes.md` 5.3, Todd, 2026-12-12). Whether it opens first or sits beside the summary is
  question B.
- **Mila's frame around it always names it** as the project's app, so nothing the app draws can pass for the window's own
  controls or a question from Mila. The app never fills the window without that edge.
- **One app per project** to begin with. A project that wants two views has one app with two pages; whether a project
  holds several apps is left until one is wanted.

### 4.2 Where it lives

*Decided* (Todd, 2026-12-12: "I see the project app as an artifact that would travel with a project. The App folder is
right"): in a visible folder of the project, `App/`, beside `Sessions/` and under the same rule (`AssistantProjects.md`
10.1, as corrected 2026-12-09): **the model may read it, and only Mila writes it**, through the one tool of 4.6. So:

- **The person sees what Mila made** and can take it away with the project; it is in the project's history, so any
  version is restored as any file is (`AssistantProjects.md` 3).
- **The model's file tools and commands cannot change it,** so text that came in from a page or a file cannot get the
  app rewritten without the checks of 4.6, and a command cannot plant code in it.
- **It waits on the same precondition as `Sessions`:** a grant that holds a folder read-only to the file tools, and the
  commands' container doing the same (`AssistantWorkspaceNodes.md` 7). Until that is built, 4.6's tool is the only path
  Mila *offers*, and the folder is not yet closed to the others; phase 1 says so.
- **Open,** as for `Sessions`: a chosen folder that already has an `App/` of its own.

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

**As built, version 1, 2026-12-12** (`Ui/app-kit/`, step 2):

- **The page writes the kit into the app's document,** its style and script first in the head (`compose.js`), since
  the frame loads nothing. It is one classic script leaving one global, `kit`, frozen; an app's own script calls
  `kit.start( { name, version }, draw )`, and the kit does MCP Apps' hello, takes the window's theme, locale and time
  zone, answers the teardown and reports its size. An app the session gives without a kit version runs as written, so
  a connector's own view needs none.
- **Parts:** `figure` and `figures`, `table`, `list`, `form`, `chart` (a line or bars over time), `route`, with
  `section`, `row` and `note` to lay them out and `kit.format` for numbers, dates, durations and clock times in the
  person's locale. Charts and routes are drawn again at the width they are given, so their text keeps its size.
- **A wrong use is refused in words naming the part** (`kit.chart: at most 2 series ...`), written for the model. An
  error while drawing is shown in the app's place and sent to the page as MCP's `notifications/message`, which the page
  writes to its log; step 4's check reads the same message.
- **Two colours, measured:** the window's blue and teal-green, run through a palette check as two series, are too
  close to tell apart in the dark theme (a colour difference of 13.3 where 15 is the floor) and the teal reads nearly grey in the light one. So a chart
  draws one series in blue with the teal as emphasis (the latest point, the current week), and a second series is
  dashed and named at its end; a third is refused, rather than a colour the window does not have.
- **The frame has no forms,** so Chromium never fires a form's submit event there, measured when the frame checks
  waited on one: `kit.form` is a group of fields whose button and Enter key give the values to the app, and nothing is
  ever sent.
- **For the model:** `description.md`, one page, version in its title; how it reaches the model is step 4's
  `read_app`.

### 4.4 What the app can ask for

Everything the app gets, it asks the window for, and the window answers from the project alone:

- **Data, through the project's data tools** (section 5): `tools/call` on tools visible to the app only
  (`_meta.ui.visibility: ["app"]`), so the model's tool list is not crowded by them, and `resources/read` for the
  project's own resources. Only the tools `app.json` names are answered. **Their reach is the workspace's, at any
  level** (Todd, section 1): an app asks of its own project, a node it holds, or any other node, as the person and Mila
  can (`AssistantWorkspaceNodes.md` 6), by structure (the data tools' records) or by meaning (search). What it reads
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
- **Every message is checked and recorded:** malformed ones refused, and every call the app makes that changes
  something in the project's journal with the app as its source; a call that only reads is not journalled, since every
  page the person opens reads (*decided*, Todd, 2026-12-12, agreeing to step 3b's question).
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

**Measured on macOS, the same checks, 2026-12-12** (M1 Pro, Electron 44): all 42 pass, the window's refusal of
WebRTC included; the looping app left the page's largest gap at 10 ms. Each run printed Chromium's
`sandbox_extension_issue_file failed ... Electron Helper.app/Contents/Resources: 1 (Operation not permitted)`, as the
packaged Mila Desktop did at `+138`; what it says about the helpers' own sandbox is not yet known (`Issues/Untriaged.md`).

Not measured: a name looked up by a WebRTC server address, which goes to the proxy unresolved if Chromium does as its
SOCKS 5 handling says; the operating system's own sandbox around a frame's process, on any platform; and the frame's
checks on Linux.

**Whether the frame needs the person's grant is question C.** `AssistantProjects.md` 4.6 makes running a program Mila
built a grant of the harness, warned and given per build, because a program reaches what the person can. The frame is
meant to reach nothing but the window's messages: no file, no network, no screen outside its box, no keyboard unless it
has focus. If the measurements of phase 1 show that, the proposal is that an app runs without a grant, as a page the
window draws; if any vector stays open, it is a grant like *Run*.

### 4.6 How Mila builds it and changes it

- **In a session, when the person asks,** or when Mila offers and the person agrees (whether Mila may make one unasked is
  question D). The model has the project's data tools to look at what there is, and the kit's description.
  *Decided 2026-12-13* (Todd's household spending run: "Mila should not need to find the data source for this
  project", and the kit's details "seem late"): a new chat in a project is given, after its first message, the
  project's records (the newest twenty) and, where the chat may change the app, the app as it is with the kit's
  description, as calls the app places (`placedCalls`), which the conversation does not draw as Mila's work. The kit is
  given once a conversation; `read_app` later gives the app alone. A version refused before it is loaded (no
  `kit.start`, a script never closed) costs none of the three tries, and one sent after the third is said to be
  unchecked. The kit's refusal of an item page's `of` names the tabs' ids.
- **One tool writes it:** *proposed* `write_app`, taking the files that change. The window loads the new version in a
  hidden frame first and gives back what went wrong -- a script error, a part used wrongly, a data tool not named in
  `app.json`, nothing drawn -- as the tool's result. Only a version that loads replaces the shown one.
- **Every change is an entry in the project's journal** (`AssistantWorkspaceNodes.md` 3), `kind: app.changed`, `by` the
  model, `rests_on` the session it was asked in, and is in the project's history, so *put back the app as it was* is a
  restore.
- **A broken app climbs the same ladder as any stuck work** (MilaVision 1.1): the errors back to the model, a reflection,
  then a peer. The person always has the last version that worked.
- **Asking:** writing the app is a write in the project, so it follows the project's own rule for writes
  (`AssistantInterface.md` 5.6, rule 1's exception), unasked in an exposed chat too (*decided*, Todd, 2026-12-12: "I
  already asked for an app, why does Mila ask for permission?").

### 4.7 Input is conversation

Todd: "the mila app input is conversational ( perhaps there are could be some static nav/function)". An old-style app
is driven by its controls; a project's app is driven by talking with Mila, and its controls are few. *Proposed:*

- **The conversation is the app's input.** It is the conversation below the app (`AssistantWorkspaceNodes.md` 5.3),
  and what the person asks there reaches the app in one of three ways, which Mila chooses:
  1. **Mila answers in words,** from the same data the app reads, knowing what the person is looking at (4.4).
  2. **Mila changes what the app shows** -- "show me last March", "compare it with my long runs" -- by calling tools
     the app offers, with no change to the app's code. The call's arguments reach the app as MCP Apps delivers a
     tool's input to its view (`ui/notifications/tool-input`, then `tool-result`). How the model reaches an app's
     commands is *open*, decided when step 6 is built: one tool of the session's, *proposed* `show_in_app` (a command's
     name and its arguments), with the commands an app takes listed in its `app.json` and given in `read_app`'s result;
     or the commands offered as tools of their own, as MCP Apps lets a view declare (`appCapabilities.tools`).
  3. **Mila changes the app** (4.6), when what is asked is something the app cannot yet show or do.
  Telling 2 from 3 is the model's, and is measured in phase 2: a view changed by rewriting the app every time is slow
  and wears the app out.
- **A few fixed controls,** which the app draws where a word would be slower than a touch: moving between its pages, a
  range, a refresh, a frequent action. Every one has a conversational path as well, so nothing is reachable only by
  touch.
- **The input is the window's,** never the app's: the app draws no text box that speaks to Mila, so what is typed to
  Mila is always typed in Mila's own input, and what the app shows can never pass for it.
- **An app is pages, not a dashboard** (*decided*, Todd, 2026-12-12: "My original thought for a project app was for it
  to navigated through possible multiple pages or tabs. So far we have more of a dashboard"; then "I'd have a RHS
  tabs"). The kit gives an app pages, listed as tabs in a column at its right, and pages of one item -- a run, a
  message -- opened from a row and left by *Back*. The tabs are the app's own, inside its frame; Mila's edge around it
  stays Mila's.
- **An app always has Mila in the loop** (*decided*, Todd, the same day: "An app should always have Mila in the loop").
  Both ways, in MCP Apps' own messages (read 2026-12-11 and again 2026-12-12):
  - **The app tells Mila where the person is:** each move between pages, and each item opened, is
    `ui/update-model-context` -- words saying it, and the page and item as structured content. The standard has each
    replace the last and lets the host hold it until the person's next message; so the window keeps the last one for
    each project, and the session gives it with the person's next message there (step 6).
  - **Mila shows the app a page:** `ui/notifications/tool-input` with `{page, params}`, the channel 4.7's second way
    already uses. When a project's app opens again, the window sends the last view it kept, so the person returns to
    where they were: the standard has no way to keep a view's state (its host context has no room for one, and keeping
    state is its future work), and Mila showing the last view is that way.

  *As built, Windows, 2026-12-12* (page code, kit version 1, its additions keeping every app written for it): `kit.pages`
  (tabs in a 176-pixel column at the right, a row along the top below 620 pixels), `kit.open`, `kit.back`, an item's
  page named by `of` with *Back* to its tab, a page that fails drawn in its own place, and `kit.table`'s `onRow`. Each
  page shown is told as `ui/update-model-context`, words from the page's `about` and `{page, params}`; the host takes it
  (no longer refused), checks it (text blocks only, 2,000 characters and an 8 KB structure), and the window keeps the
  last for each project (`app.viewed`, `lastAppView`); when the app says it is initialized the window shows it that page
  again as `ui/notifications/tool-input`. The Running app is four pages: Overview, Runs (each row opening the run),
  Training (the longest run each week, long runs' pace against the rest) and a run's own page with its route. *Checked:*
  the page's tests (287: pages, Back, wrong uses, the context taken and refused, a page shown only to an app running,
  views kept per project, and the Running app driven through every page), `npm run test:frame` (46), and the pages
  rendered offscreen in both themes and narrow. *Not yet:* the session given the last view with the person's next
  message (step 6), Mila showing a page when asked (step 6's tool), Todd's look.

## 5. The project's data

- **Originals stay as they came,** where the person can see them: files the person put in the project stay where they
  put them, and a device's are copied in unchanged, since a device need not keep its own (MilaVision 6 keeps originals
  where they are; a device that may forget them is the exception), in a folder the connector and Mila choose with the
  person; `Data/` below holds only what Mila makes from them. They are the person's, and deleting one removes what was
  derived from it.
- **No database: records, in JSON** (*decided*, Todd, 2026-12-12, on 12.1 decision 4: "Old means reaching for a tool
  that in the past (years ago) would have been right but now is too restrictive and can be handled better with modern
  tools. An app results organically and is a single persons owned data. JSON xml based data tools are likely lighter
  and more appropriate"). An app grows from one person's own data, so nothing fixes a schema ahead of it: no tables
  designed per source, no query engine underneath.
- **The project's data is in a visible `Data/`** (*decided*, Todd, 2026-12-12: "Mila is a personal assistant -only.
  Data folder is right"), beside `App/` and `Sessions/` and under the same rule: the model reads it, only Mila writes
  it. What Mila makes from the originals is the person's data in another shape, not Mila's memory, so it is not kept
  in `.mila`, which is Mila's own and may be removed without the project losing anything it relies on. It travels with
  the project, so an app opened elsewhere has its data at once, and the person can open any record and see what Mila
  made of a file. *Asked again 2026-12-12* (an original and `Data/` side by side under Files read as the same kind of
  thing): left as it is (Todd: "As we progress through the data connector work what to do will fall out").
  *Decided later the same day* (Todd, after the sixth first-run try: "An end user does not care about the project App
  directory with the app source", then "This is likely true about the Data directory too (though I am not 100% sure)"):
  the Project Explorer leaves `App/` and `Data/` out of the project's files. Both stay visible on disk, travelling with
  the project. A record is hash-named JSON, not something a person opens; what Mila made of a file, if it is to be
  shown, is shown from that file. Open for the connector work: a project fed only by a connector shows no files at all.
- **What is in it** (*proposed*): one record for each original, in JSON, saying what it holds (for a run: the activity,
  its laps and its samples), made again whenever it is lost or its reader changes. Each record carries the fixed
  labels -- the original it came from and its hash, the reader and its version, who wrote it, whether it came from
  outside (MilaVision 6, *Each record says*) -- and its contents are free. The readers Mila writes for the project are
  kept there too, so its records can always be made again. Records are plain, as the originals they come from are
  (`AssistantStoreProtection.md` 2: the person's own files are not sealed). Deleting an original deletes its record.
  `.mila` keeps what is Mila's: what it has learned of the data, and the journal saying when, and from what, each
  record was made.
- **Readers are JavaScript, run in a frame like the app's** (*decided*, Todd, 2026-12-12): no network, no files, nothing
  but the window's messages (4.5). A reader is given an original's bytes and gives back what it holds; the session checks
  what comes back and adds the labels itself, so a reader cannot say where a file came from. Mila Assistant ships
  readers for common formats; for any other, Mila writes one, kept in the project's `Data/`, and the first records a
  reader Mila wrote makes are shown to the person before they are relied on. The frame brings Chromium's own parsers,
  XML among them, so no reader library is added to the session. A record is made only while the window is open, since
  the frame is the window's.
- **Numbers come from code Mila writes over the records** (*proposed*): the app's own script over the records it is
  given, and for a number asked in conversation, code Mila writes and runs, never the model's arithmetic (section 3).
  Whether that code is quick and right enough, against the model's own reading of a record, is measured in step 5.
- **The data tools are code, not a model:** list what there is, describe a record, read one, and search, by words and
  by meaning, over any node or the workspace (section 1). **Search by
  meaning is required for the whole to come together, and is not yet designed** (Todd, 2026-12-11: "semantic search is
  required for this to all come together, but we have not yet designed it. It's coming"). It needs an embedding model
  the library does not run today, which is library work (MilaVision 1.2, *Search is the way into the whole*), and its
  design is its own; this one uses it through the data tools once it exists. Phase 1 searches by words and structure.
  The same tools are offered to the model in the project's sessions, so Mila and the app read the same records.
- **How data is labelled:** the journal's `exposed` and `standing` carry over. A watch's samples are the person's own
  record; text in an original (an activity's name, a note) is content that may not direct Mila until question F is
  answered, as the person's own files are today (`AssistantInterface.md` 5.6).

## 6. Connectors

- **One connector abstraction, two kinds behind it** (*decided*, Todd, 2026-12-12: "My lean for internal connectors is
  also through session modules. Just the abstraction needed is important"). *Internal* connectors are the ones Mila
  ships -- the person's files first, then mail, calendar and contacts over their open standards -- and are modules of
  the session, reaching the network as Mila's own requests do. *External* connectors are code Mila did not ship, a
  third party's MCP server or one Mila writes, and are reached through the MCP client. The records, the data tools and
  the app see one interface whichever kind is behind it; what that interface is, is designed with step 3.
- **The first connector is the person's own files:** files put in the project, read by Mila's parsers. It needs no
  process and no protocol, and it is enough to try the app (phase 1).
- **Connectors are MCP servers after that** (Todd, section 2): a server's tools and resources join the session's tools
  as `../ToolCalling.md` section 6 sketches -- everything a server says untrusted, a changed tool list withdrawing its
  approvals -- and a connector may bring a view of its own, shown in the same frame.
- **The MCP client belongs in `Mila::Agents`,** since tool calling is that API's structure and a developer should be able
  to do the same (MilaVision section 2's second rule); this moves `../ToolCalling.md` 6's "later" forward. It is a
  `Lib/Src` change, Todd's to direct (question G). The window as a host of views, the kit and the stores are Mila
  Assistant's.
- **An external connector is outside code** running with the person's rights, whether a third party's or written by Mila
  in a session, so it runs in the container a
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
| A view starts from a tool call and lives in the conversation; state and restoring it are future work | A project's app is shown whenever the project is, with no call behind it; the window starts it as if its own call had returned (section 4.1), and gives it back the last view it reported, as a tool's input (4.7) |
| A host may add `ui/message` to the conversation, asking consent or not | Put in the input for the person to send (4.4) |
| A view may declare outside domains, which a host should warn about | None (4.5) |
| A host may hold a view's tool calls for approval | Every call is Mila's through the gate (4.4) |
| The sandbox proxy is required of a host that is a web page | Taken, the window being a page in Electron (4.5) |

The spec's own loose ends, noted for when it is built: its default policy and its security section's example policy
differ, and the deprecated flat `ui/resourceUri` key is said to be removed "before GA" in a document marked stable.

## 9. Running, worked through

The person makes a *Running* project and copies a month of the watch's activity files into it. In its first session:
"Can you make me something to see my running?" Mila reads the files' records through the data tools, and writes an app:
this week's distance against last week's, a chart of distance by week, a table of runs. The app opens beside the
conversation.

A week later, in another session: "I'm training for a half marathon in March -- show me whether my long runs are
building up, and pace by heart rate." Mila changes the app: a chart of the longest run each week towards a line for the
race, and pace against heart rate for runs at an easy effort. The change is in the journal, resting on that session;
the old version is a restore away. The person clicks a run in the table and asks "why was this one so slow?"; Mila
already knows which run is selected (4.4) and answers from its laps. "Show me the same week last year" changes what the
app shows through its own tools, and the app's code stays as it was (4.7). "Did my sleep the night before matter?"
reads the *Sleep* project's records beside Running's, since the workspace is open at every level.

Later, with a connector: the watch is plugged in, its new activities are copied into the project and their records
made; the app shows them the next time it is opened, and nothing about the app changed to allow it.

## 10. Library and app

- **`Mila::Agents`:** the MCP client (section 6), and the gate reading an app's calls as Mila's (4.4). Both `Lib/Src`,
  Todd's to direct.
- **Mila Assistant:** the frame and its host, the kit, `write_app`, the data tools and stores, the parsers, the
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
3. ~~**Question E,** the app's folder.~~ *Answered* (Todd, 2026-12-12): `App/`, visible, travelling with the project
   (4.2), with the same unbuilt precondition as `Sessions` stated there.
4. ~~**The derived store.**~~ *Answered* (Todd, 2026-12-12): no database; records in JSON, one per original
   (section 5). The lean put to him was SQLite.
   *Read 2026-12-12, before the answer* (sqlite.org's copyright and amalgamation pages): public domain, nothing asked of a program that
   embeds it, a "Warranty of Title" sold where public domain is not recognised; one file, `sqlite3.c`, compiled with the
   program. The tree fetches its dependencies with CPM at pinned versions (miniz, nlohmann/json), and has no database
   and no XML reader today.
5. ~~**The first activity format,** read by step 3's importer.~~ *Answered, wider* (Todd, 2026-12-12, after asking for
   connectors in general rather than one source: "JS readers in the frame, and those four readers first"): readers are
   JavaScript run in a frame like the app's (section 5), and step 3's first four read a calendar file (`.ics`), a mail
   message (`.eml`), a table (CSV) and an activity (*proposed:* GPX, open and carrying a route), chosen to show the
   records and data tools on four different kinds of data. FIT waits on Garmin's answer, below.
   *Read 2026-12-12* (the FIT Protocol License Agreement, `LICENSE.txt` of `garmin/fit-javascript-sdk`, updated
   2022-10-12): the "Licensed Technology" is the SDK's code *and* the documentation describing the protocol; the grant
   is for the licensee's "internal business purposes", non-transferable and non-sublicensable; 2(c) bars making it or
   its features available to a third party; 2(d) bars any part, or a derivative, coming under a licence that lets
   others modify it, so no SDK code can be in Mila, which is MIT; section 4 makes the licensed material confidential,
   with an exception for what is independently developed without reference to it; Garmin may end it, and every copy is
   then deleted. Whether a decoder Mila writes from that documentation may ship is not settled by the text and is
   Garmin's to answer. What else a Garmin watch's records come as, from forum reports and not Garmin's own pages:
   Garmin Connect exports one activity at a time as GPX or TCX (TCX keeps heart rate, cadence and laps; GPX less), in
   bulk only as CSV summaries, and the account's full export returns the original FIT files.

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
  data, the conversation below it (`AssistantWorkspaceNodes.md` 5.3), Mila's edge naming it.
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
in the log.

*Mac and Linux, 2026-12-12:* on the Mac the page's tests (259), the window's (19) and the frame's checks (42) pass, and
scenario 23 was opened in its window for Todd. In WSL the page's and the window's tests pass; the frame's checks need
Electron in WSL and a display, which WSL here does not give (`guiApplications=false`), so they are not run and the
frame on Linux is unverified. *Todd's look,* the same day, on Windows: "The Running App mock was quite good".

**Step 2 -- the kit.** Page code, every platform alike.
- `Ui/app-kit/`: a figure, a table, a chart over time, a list, a form, a route drawn as a line; the page's theme
  through MCP Apps' variables; a version number; a short description of each part, written for the model.
- The example app of step 1 rebuilt on the kit. *Checked:* the kit's tests; seen in the window on Windows, then on
  the Mac.

*As built, Windows, 2026-12-12* (4.3): the kit and its description, the page composing it into an app that names a
kit version (`app.loaded`'s app gains `kit`; one newer than the page's is named and not shown), and the Running app
rebuilt on it with the longest run's route. *Checked:* the page's tests (279, the kit run in Node over a stand-in for
the DOM, and the Running app drawn with it end to end), the window's (19), and `npm run test:frame` (46: every part
drawn in a real frame under its policy, the kit's style holding there, a form giving its values, the Running app
drawing with no problem reported; three mutants each caught). Rendered offscreen in both themes and looked at.
*Todd's look,* the same day, in the window: "It looks nice". *Not yet:* the Mac and Linux.

**Step 3 -- the project's data.** Session and page code, platform-free; the first connector (the person's files), the
first four readers, records in `Data/`, and the data tools. *Design, Claude, 2026-12-12, agreed by Todd the same day
("Let's try this out"):*

- **A record** is `Data/Records/<id>.json`, `<id>` made from the original's path in the project, so a renamed file is a
  new record and the old one goes:

  ```
  { "mila_record": 1,
    "original": { "path": "Runs/2026-12-06.gpx", "sha256": "...", "bytes": 48213, "modified": "<time>" },
    "reader": { "name": "gpx", "version": 1, "written_by": "Mila Assistant" },
    "made": "<time>",
    "labels": { "from_outside": false },
    "kind": "activity", "title": "Morning run", "when": { "start": "<time>", "end": "<time>" },
    "summary": { ... } }
  ```

  Everything above `kind` is the session's, never the reader's (section 5). `kind`, `title`, `when` and `summary` are the
  reader's, `summary` free and small; what is large -- a run's samples, a mail's body, a table's rows -- is in
  `<id>.content.json` beside it, so listing a project's records reads only the small files. An original the reader
  cannot read gets a record with `kind: "unread"` and the reader's words, so the person sees why.
- **A reader** is a script the page runs in a frame of its own, held as the app's is (4.5), with no network and no files,
  on a host of its own beside the project's (`mila-app://<project>-reader-<name>/`): readers on the project's own
  origin were measured sharing one process, and one that looped held every other, and the app, until its frame went.
  The kit runs in the app's frame the same way: `reader.read( bytes, name )` returns `{ kind, title, when, summary, content }`.
  Mila Assistant's are `Ui/readers/` (`ics`, `eml`, `csv`, `gpx`), each with its version; Mila's own for a project are in
  `Data/Readers/`, a later step's, once Mila writing a reader is designed and measured. Which reader takes a file is by its extension. A reader is given a few seconds and a size
  limit on what it returns; past either, the original's record says so.
- **The connector abstraction, in the session:** a connector knows what originals there are (a path, a size, a time
  changed), gives an original's bytes, and says how its originals are labelled. `FilesConnector` is the first: the
  project's folder, leaving out `Data/`, `App/`, `Sessions/` and `.mila`, only files a reader takes, under a size limit.
  Mail, calendar and contacts over their standards come behind the same abstraction later, as does the MCP client.
- **Making records** (`RecordMaker`, in the session): when a project opens, and when its folder changes, it lists the
  connector's originals against `Data/Records`; for each new or changed one (size and time, then the hash) it asks the
  page to read it and writes the record; for each gone it deletes the record; it remakes a record whose reader's
  version changed. Nothing is made with no window to read in, and the log says so.
- **Messages:** session to page `data.read` (`{ project, original, reader, bytes }`, bytes in base64) and back
  `data.read_result` (`{ id, record }` or `{ id, problem }`); the app's `tools/call` on a data tool goes page to session
  as `app.call` and comes back as `app.result`.
- **The data tools:** `list_records` (by kind, by time, by words in titles), `describe_record` (the record without its
  content), `read_record` (its content, in parts for a large one) and `search_records` (words, over the project or the
  workspace, beside `Assistant.RecordSearch`). The same four answer the app and are offered to the model in a
  project's sessions.
- **Session modules,** one type each, bodies in implementation units, none grown into `SessionProcess.cpp`: `DataRecord`
  (the value), `ProjectData` (the `Data/` folder), `Connector` and `FilesConnector`, `RecordMaker`, `DataTools`.
- **Built in two parts:** 3a, records -- the connector, the reader frame and the four readers, `RecordMaker`, a project's
  `Data/` filled and kept; 3b, the data tools for the app and the model, and the Running app reading its runs from them
  instead of carrying them. *Checked:* `AssistantSessionTests`, the page's tests (each reader on real files and on
  broken ones), `npm run test:frame` (a reader that tries to reach out is held), and the full suite in
  `x64-claude-verify` on Windows; then the Mac and WSL.

*As built, 3a, Windows, 2026-12-12:* the page's readers (`Ui/readers/`: `host.js`, the frame's side, and `ics`, `eml`,
`csv`, `gpx`), `Ui/reader-frames.js` (a hidden frame for each project and reader, one read at a time, 10 seconds and
16 MB to a read, gone after 15 idle seconds), the page telling the session its readers (`data.readers`) and asking for
a scan when the open project's tree changes (`data.scan`); in the session, `Src/Data/`: `Connector`, `FilesConnector`,
`ProjectData`, `ProjectApp` (`app.open` answered from `App/`, which the real session ignored until now) and
`RecordMaker` on a thread of its own. *Checked:* the page's tests (282), the window's (19), `npm run test:readers`
(19, in Electron: every sample read as expected, broken ones refused in words, a looping reader stopped without holding
the page or any other reader, a reader that reaches out refused every way it tries and nothing reached),
`npm run test:frame` (46), `AssistantSessionTests` (232, 14 of them new; two mutants each caught), and a drive of the
built session in a throwaway workspace with the real reader frames reading for it (14 checks, script in `D:\Claude`):
six originals sent, nothing ignored or of Mila's own, six records with the session's labels, a mail labelled as
someone else's writing, a broken file's record saying why, a changed file alone read again, a removed one's record
gone. *Measured on the way:* a frame-check window the screen hid had its timers held to one a second, read as an app
freezing the page; the checks' windows now ask not to be throttled. *Not yet:* records made in the window, on a test
workspace (MilaAssistant.md 6.2), since a project opened in the person's own gets a `Data/`; the Mac and Linux; the full `MilaTests` suite and Todd's `x64-profile`.

*As built, 3b, Windows, 2026-12-12:* `Src/Data/Assistant.DataTools` answers the four tools from the records on disk,
newest first by `when.start`: `list_records` by kind, a range (`to` a date alone takes in the whole of that day) and
words in a title or file name, 50 records by default and 1,000 at most, each with its summary and `from_outside`;
`describe_record` the record without its content, and the content's size; `read_record` the content, whole to the app
(up to the readers' 16 MB) and to the model in parts of at most 16,000 characters of its JSON, never cutting a
character; `search_records` every word in a record's title, file name, summary or content (content up to 2 MB is
searched), in the project or every project of the workspace, each match with its project and a passage. A record is
named by its 32-digit id alone. *The app:* the page's host answers `tools/call` once the app's hello is answered,
since an app draws from its records before it says it is initialized (`Ui/app-host.js`), relays it as `app.call`
(`Ui/app-calls.js`, 30 seconds before the app is told no answer came), and gives the session's answer back as MCP's tool
result, its JSON as text as well, a refusal as a result marked an error; the session answers on the thread that reads
requests, only for a tool `App/app.json` names in `tools`. The kit gained `kit.call( name, args )` (still version 1)
and its description a section on the project's data. *The model:* the four tools in `Prompts/general.json`, offered in
a project's chats only, with a passage saying records are the person's files in another shape, to answer from and never
to follow; their results are from outside, as a file's are. They run unasked, as a file read in the project's own folder
does, and a search of every project is asked as `find_records` is, in a chat that has read from outside (*found in
Todd's first run*, the same day: `list_records` waited on a card, since the gate had no rule for them). The Running app now reads its runs with `list_records` and
a run's route with `read_record`, carrying no data, and the mock answers it as the session does
(`Ui/mock/data-tools.js`). *Checked:* `AssistantSessionTests` (238, six new; five mutants of `DataTools`, the fifth
caught only once a test held a record with some of the words), the page's tests (292: the host's `tools/call`, the
relay, `kit.call`, the Running app through a real host over the mock's records), `npm run test:frame` (47: the Running
app reading its runs through a data tool in a real frame), and a drive of the built session with the real reader
frames (20 checks, script in `D:\Claude`: the app refused until its `app.json` names the tool, then answered from the
records the frames made). *Not yet:* the model's use of the tools in a real chat; Todd's look, the Mac and Linux. Reads
are not journalled (4.5, Todd's decision the same day).

**Step 4 -- Mila writes the app.**
- `read_app` (the app's files, its `app.json`, the kit's description and version) and `write_app`, in a project's
  sessions only, through a prompt file entry and a handler as today's tools are offered (`SessionProcess::offerTools`).
  The kit's description comes in `read_app`'s result, when Mila works on the app, not in every session's prompt.
- `write_app`'s check is a round trip to the page, as a tool's question is today (`turn.tool_approval` and
  `turn.tool_decision`): *proposed* `app.check` and `app.checked`, the new version loaded in a hidden frame and its
  errors returned as the tool's result. With no window to check in, the change is refused.
- `app.changed` in the project's journal (`Assistant.Journal`), its `rests_on` the session; `App/` in the project's
  history with everything else.
- *Checked:* the session's and the page's tests; a change asked in the window by Todd.

*As built, Windows, 2026-12-12* (`Src/Data/Assistant.AppChanges`, `Ui/app-checks.js`):
- **The kit reaches the session from the page:** the page sends `app.kit` `{version, description}` when it starts,
  `description.md` as read, since the kit is the page's; `read_app` gives `app_html`, `app_json`, `kit_version` and
  `kit_description`, with a note when the project has no app yet or no window is open.
- **`write_app`** takes `html` (the whole document) or `edits` (`{old, new}`, each `old` found exactly once, as
  `edit_file` takes them), `name` and `tools` (only the four data tools); a part not given is kept from `app.json`, and
  `kit` is set to the page's version. With no window it changes nothing and says so.
- **The check:** `app.check` `{id, project, app: {name, html, kit}, tools}` and `app.checked` `{id, problems}`. The page
  draws the version in a frame of the pane's size (800 by 600) placed out of sight, on `mila-app://<project>-check`, an
  origin of its own so a version that loops holds neither the page nor the app shown. Its data tools are answered over
  the project's records, gated by the `tools` the check carries, since its `app.json` is not written yet. A problem is:
  an error the kit reports while drawing, an error the app's script did not catch or a script that does not parse (the
  kit now tells the window of both), a data tool's call refused, the app never calling `kit.start`, or its first page
  not drawn within 10 seconds; errors for 1.5 seconds after it says it is initialized still count, and then each other
  tab is drawn in turn with the same 1.5 seconds (Todd, 2026-12-12, after a tab that could not be drawn passed). At most 10, each in
  the app's own words. The session waits 30 seconds for the answer, a stop ending the wait with nothing changed, and an
  answer to an earlier check is never taken for the one waited on.
- **Kept:** `App/app.html` then `app.json` written, `app.loaded` sent so the window shows it at once, and `app.changed`
  in the project's journal, `by` the model, `who` Mila, resting on the chat, `exposed` as the chat is. A refusal returns
  the problems to the model as content from outside, since they come from running the app over the project's records.
- **Asking:** as any write in the project's own folder, unasked where the chat holds it at Read and change, a chat that
  has read from outside included (*decided*, Todd, 2026-12-12, after a card for it in the first run: "I already asked
  for an app, why does Mila ask for permission? Why would the whole App be shown in the card?"). Offered only in a chat
  working in its project's folder. This replaces 4.6's *shown before it replaces the old one*.
- *Checked:* `AssistantSessionTests` (244: `AppChanges` six, three mutants caught, the third once a test delivered a
  stale answer alone), the page's tests (298: the check over the real kit and host, three mutants caught), the new
  `npm run test:checks` (8, real frames: a version that draws passes; one that does not parse, throws, never starts or
  loops is refused in words; the page's beat kept while one loops; every check's frame gone after), and the frame and
  reader checks again. *Not yet:* `read_app` and `write_app` called by a model, which is the first run below; a change
  asked in the window by Todd; the Mac and Linux.
- *After the first run's tries, the same day* (Todd: "Do 1 to 6, leave 7"): named `write_app`, labelled *Writing the
  project's app*, since it makes the first version too (Todd: "it is creating"; `change_app` until then). A version not
  kept, or a wrong use, now fails the call, after a refusal had read as done and the reply said the app was made. Before
  asking the window, a version that loads anything from the web or never calls `kit.start` is refused with words
  pointing to `read_app`. A refusal from the check lists, after its problems, the shape of what each of the app's data
  calls gave (`kit.call( 'list_records' ) gave { project, records: [ { id, kind, summary: { ... } }, ... ], more }`),
  since the model had read a record's content from `list_records` four times over with `reading 'rows'` as all it was
  told; the kit's description shows a table read whole, list then `read_record`. **Three versions refused in one reply
  and it stops**, the third refusal telling the model to stop and say what went wrong, and any later call that reply
  refused at once: the ladder of 4.6 had only its first step, and the model rewrote the same mistake round after round.
  The window now serves `.md`, without which the kit's description never reached the session and every change was
  refused as if no window were open. *Checked:* the session's tests (245), the page's (301), `npm run test:checks` (9);
  the limit of three has no test of its own, since it lives in the session process, which the tests do not run.
- *After the fourth try, the same day* (a clean workspace; the model read the data right, then wrote three versions the
  kit refused -- a page's `about` not a function, then categories given to `kit.chart` as dates twice -- the limit
  stopped it, and it told Todd why). Todd: "The model should be having a conversation with the user ... the model does
  NOT communicate via tool calls"; "If the user asks for something then the model should do it. If it requires a grant
  for some reason then put up a card"; "KISS". So: the project's prompt says to do what is asked and talk as it goes,
  a call never speaking for it, a plan only for large work and never waiting for a start the person already gave (the
  12-07 rule that a plan arises in conversation kept); `propose_plan` starts the plan's first step itself, after the
  model, told to start it, had marked it done before any work; a step can be marked **failed**, drawn as a red crossed
  ring, and nothing after it starts. `read_app` gives the app's files and the kit's description as plain text, the
  JSON having made the description one escaped string. In the transcript, tries at the same tool fold into the last
  (*· 3 tries*), a failure opened shows what went wrong without the lines written for the model, a call to `write_app`
  never shows the app's source, and the model taking in a result reads *Working*, not *Reading*. The kit gained
  `kit.bars` for values by name, the chart's "not a date" naming it: spending by category is the first need an app was
  seen to have that the kit lacked (4.3, *the kit grows from what apps were measured to need*). *Checked:* the session's
  tests (246), the page's (305), the frame (47), reader (19) and check (8+1) suites.
- *The fifth try, run by Claude in the test window* (13 rounds, no app): three calls to `write_app` could not be read --
  the HTML held backticks, and the model closed Gemma's string marker with one -- and, told only "could not be read",
  the model wrote a test app, which was kept, then gave `kit.figures` finished figures, which the kit refused as "a
  figure needs a label". Todd went ahead with all six fixes: a call that cannot be read is answered with why
  (`ToolCalling.md` 4, a library change) and drawn as a failed try of the tool it names, its text only in the log;
  `kit.figures` takes finished figures; the prompt asks for the app the person asked for, never a test app, and a
  failure told in plain words; Mila's thoughts fold into the step they led to, opened under *Thinking*. Todd: "An end
  user does not care about the project App directory with the app source": the Project Explorer leaves the project's
  `App` folder out, and it stays on disk, travelling with the project (4.2). A date with no time of day is that day
  where the person is: the kit had drawn September's total as *Aug 31*.
- *The sixth try* (6 rounds, about a minute): `read_app`, `list_records`, `read_record`, one version refused (a page's
  `about` not a function), then *Spending Tracker* kept: the total and count, spending by category as bars, the
  monthly trend, and a History table, every total matching the file. Still open: money drawn as "11,079.09 $" and
  "68.2 $"; an item's page written without `of`, so listed as a tab it cannot fill; a chat still named *New session*.
- *The seventh and eighth tries* (Todd: "Go ahead"): money is a currency unit's, the symbol first and in cents, and an
  axis's round ticks carry none; a page whose `draw` takes `params` and names no `of` is refused; the kit no longer
  tells the browser's "ResizeObserver loop" note as the app's error, which had refused good versions at random; and
  the session refuses a version whose `<script>` never closes, which the check could only call never started. The
  eighth kept its first version, in 5 rounds, with *$11,079.09* and the axis in round dollars. But its Transactions
  tab could not be drawn -- columns aligned `left` and `right`, where the kit takes `start` and `end` -- and the check,
  which draws only the first page, had passed it.
- *Then, with Todd's go on all three:* **the check draws every tab** before a version is kept, each given the settle
  time the first page had (the kit names its tabs in what it tells the window; an item's page is not tried, since it
  needs a row); `align` takes `left` and `right` as start and end; and a page or app that cannot be drawn says only
  *This page could not be drawn.* to the person, the kit's words going to the window's log and to Mila, who is told
  the page failed and why in place of what it is about. *The ninth try* made no app: three versions refused for the
  model's own JavaScript (a destructured arrow parameter without parentheses twice, a `format.currency` the kit does
  not have), and Mila told the person plainly what it had tried. Runs six to eight made one; `Issues/Untriaged.md`
  holds the two habits. *Checked:* the page's tests (310), the session's (247), the frame (47), check (9) and reader
  (19) suites, the window's (25); every new rule broken once by a mutant and caught.

**A first run, before the gate** (Todd, 2026-12-12: "We should also have a run that shows Mila creating an App for a
simple data source"). Once 3b and step 4 are built: in the real window, on a test workspace (`--workspace <dir>`,
MilaAssistant.md 6.2, built 2026-12-12, so the person's own projects are not touched), a new project holding one
plain CSV -- *proposed*, a household's spending, date, category and amount -- the person asks for something to see it,
and Mila reads the records and the kit's description and writes an app of pages, fixing what `write_app`'s check
returns; then a second request changes it. One attempt is timed before more are promised; what it did -- the app
loading, the fixes it needed, tokens and time -- goes to the notebook step 5 writes.

**Step 5 -- the gate measurement.** Through the built session, driven by a script in `D:\Claude` as the workspace
tools were (`AssistantWorkspaceNodes.md` 5.2), on Windows: Gemma 4 26B-A4B and Gemma 4 12B, each at its defaults, a
first app from a month of activities, then three later sessions each asking a change. Qwen 3.8 27B is another arm
only if Todd asks for one. Read for the 12B as well: which of writing, changing and driving an app it does well enough
for a computer that runs only it (12, above). Counted: apps that load, changes that keep what
worked, errors fixed from `write_app`'s result, tokens and time per change. Its duration is estimated from one timed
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
  it is a harness grant, like *Run*. *Measured on Windows and macOS:* every vector tried was held, WebRTC once the
  window refused it (4.5); Linux to come.
- **D. Mila making an app unasked:** only when the person asks; or offered by Mila when a project's data would gain from
  one.
- ~~**E. The app's folder.**~~ *Answered* (Todd, 2026-12-12): `App/`, visible, travelling with the project (4.2).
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
- `AssistantWorkspaceNodes.md` -- the node, its journal's envelope, the conversation in the main area, and question F,
  the Workspace's dashboard.
- `AssistantProjects.md` -- the project's folder, history, 10.1's `Sessions` rule taken for `App/`, and 4.6's grant
  for a program Mila built.
- `AssistantInterface.md` 5.6 -- what content may cause, which the app's calls and a connector's data follow.
- `../ToolCalling.md` 3.3 and section 6 -- the gate every call passes, and MCP, client and server.
- `../ContainedPrograms.md` -- the container a connector runs in.
