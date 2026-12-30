# Mila Assistant: One Master Chat, Project Sessions, and a Saved State for Each

**Status:** design, round 2 (2026-12-14), read against the code and the Assistant's specs the same day, when the
direction was decided and the first round's questions answered (section 2). In v0.21.0, whose main point the new Mila
Assistant is, with a finished interface. Phases 1 and 2 are built (section 10), phase 3, the workers, is not. It supersedes
`AssistantWorkspaceNodes.md` 5.3's chats, and `AssistantProjects.md` 7's chat lifetime, where they disagree
(section 12).

---

## 1. Why

Mila Assistant today has many chats -- in the Workspace and in each project -- and one model session. Moving between
chats puts the other chat's turns into the session (`SessionProcess::openConversation`), and the model reads that
conversation again from its start: prefix reuse keeps only what the two have in common, the system prompt
(`../../Dnn/Core/Generation/PromptCaching.md`). On the Mac that is the experience's worst moment: 60 s before the first token after a long
reply in a 6,300-token chat (measured 2026-12-02, section 8.2). On CUDA it is shorter and still grows
with the chat.

Many chats over one model has also kept adding mechanism, each a fix for the last: a request that leaves no chat, one
held chat, the line naming it with *Working*, *Needs you* or *Replied*, `chat_on_hold` telling the model of a switch,
and the active chat marked (`AssistantWorkspaceNodes.md` 5.3). Each exists because the person had several
conversations open over one model. This design removes the cause instead of adding the next fix.

## 2. Decided

1. **One master chat.** The person has a single point of communication: the master. Its sessions are the person's
   chats (decision 8); there is no other conversation.
2. **The person talks only to the master, never to a worker:** one point of communication, or the design is back to
   many conversations over one model.
3. **The master is Mila Assistant, with full autonomy:** to the person, the master session is Mila Assistant, an agent
   that does a task itself. It reads, answers and acts itself, a project app's tools included, and **decides whether
   to use a worker**. *Replaces* the first answer of the same day, that the master only reads and every change goes
   through an agent.
4. **Each project keeps a time series of its sessions**, each with a start and an end. A project has no context that
   lives and grows across them.
5. **A master session ends** when the person ends it, when the app ends, after a quiet gap, or when its context is
   full (section 5). Its record closes once every worker it used has finished.
6. **The safer, iterative path for the device:** one cache that the sessions take turns on, saving and restoring
   their state, before any paging, measuring along the way where needed (section 8).
7. **The project's list is *Chats*** (2026-12-15): the person converses with one Mila Assistant, which routes the
   chat to the project in focus when there is one. It replaces 2026-12-14's *Sessions*: what a project receives is
   the person's conversation, routed to it. Later that day: a chat has one context, and is that project's or the
   Workspace's alone (4.2).
8. **Master sessions are chats**, listed under *Chats* in the Navigator.
9. **Quitting with a worker running warns the person** and offers *Quit anyway*.
10. **The supervisor comes later**, since none of this needs it, designed on its own: a meta master, with a
   purpose and goals of its own when it runs (section 6).
11. **A project's session is updated whoever does the work:** the master's own work in a project and a worker's land in the same project session (4.3).
12. **Today's chats are not kept,** all of them test conversations:
   nothing is moved over, and the new store does not read the old conversations.

## 3. Terms

| Term | Meaning |
|---|---|
| Workspace | The person's whole domain of work: a graph of projects with shared search (`AssistantWorkspaceNodes.md`). |
| Project | A node of the workspace, one root folder with its history (`AssistantProjects.md`). |
| Master chat | The one conversation the person has with Mila. |
| Master session | One stretch of the master chat, from its start to its end (section 5); a *chat* on screen. |
| Focus | What the master is looking at: the Workspace or exactly one project. |
| Project session | One chat's part in one project: what was said and done there, by the master itself or by its workers, listed in the project's *Chats*. |
| Worker | An agent the master uses for a piece of project work, with a brief and a task of its own; it never talks to the person. |
| Saved state | A model's state for one session, copied out of the device's cache so another session can use it. |
| Digest | What finished that the master has not yet told the person: workers that finished after their chat ended. |

On screen the person reads *Mila*, *Chats* and the project's name. *Master*, *saved state* and *focus* are
this document's words, not the window's (CLAUDE.md, *Mila Assistant's UI and UX*).

## 4. The shape

```text
Person <-> master chat (one model session, first on the device; each master session is a chat)
             |  focus = Workspace | project X   -- a fact told to the master, never a switch
             |  full autonomy: reads, answers and acts itself, a project app's tools included
             |
             +-- works in project X --------------------+--> X's project session for this chat
             |                                          |      (the master's work and its workers',
             +-- uses, when it decides --> worker ------+       changes in X's history, one summary)
             |     a task (../../Agents/AgentTasks.md): brief + X's notes and summaries;
             |     calls needing the person ask through the master
             |     <-- finished: an event to the chat that used it, or the digest

Device: one model, one cache. The master preempts; a parked session's state is saved and restored.
```

### 4.1 The master

- The master is the only conversation in the window, always in the main area (`AssistantWorkspaceNodes.md` 5.3's
  rule, which stands).
- **It is Mila to the person, with full autonomy** (decision 3): it searches, reads, answers and works, in any
  project, a project app's tools included, and decides for itself when a worker should take a piece of work (4.3).
  Autonomy is over what Mila decides to do; the person's rules and grants still decide what reaches outside the workspace (`ToolGate`,
  `AssistantProjects.md` 4.6), and every change it makes in a project's root is in that project's history
  (`AssistantProjects.md` 3: every change is recorded, whoever made it), with the chat as its source.
- Moving between projects never changes the model's conversation, so it never reads anything again. The model's
  context holds the master session, and a new focus is told at its end, so the prompt before it never changes. The chat, the
  record the person sees, is another matter (4.2). **The app tells it in its own name, before the person's message** (*decided*
  2026-12-30, not built, `AssistantWhatTheModelIsTold.md` 3 and 4); as built it is `where_and_when`, placed after the message.
- **The master knows the concept of its world and searches for the rest** (*decided* 2026-12-30, `AssistantWhatTheModelIsTold.md` 4 and 5).
- The master has heard about every project the person talked about in the chat, which is right: it is the person's
  conversation. A worker knows what the master gives it (4.3), and the records are kept apart, each project session holding
  only its own project's work.

### 4.2 Focus

- The Workspace or exactly one project, never a mix; set by where the person is (a project's page or its explorer) or
  by naming a project in the input.
- **A project named in the input is recognised by the input, not by the model:** it becomes a chip the person sees,
  and the message carries it. "The master never guesses the project" is then true by construction.
- **A chat has one context, a project or the Workspace** (2026-12-15), and is listed and opened only there. A message written in another context ends the chat and
  begins a new one there, the model's conversation going on so nothing is read again, the new chat named by the
  question after its reply so the tools offered never change. A project Mila makes from a Workspace chat takes that
  chat with it, whole. This replaces 2026-12-13's "a focus change is never a conversation switch" for the record; for
  the model it still holds.
- In the Workspace the input names no focus: it is open to anything.

### 4.3 Project sessions and workers

**A project session** is the work done in one project for one chat (decision 11):

- **It begins** with the chat's first message with the project in focus, or the first call that runs there, reading
  included (decision 7, 2026-12-15, replacing "reading alone begins none").
- **It holds** everything done there for the chat: the master's own changes and each worker's, with the worker's
  brief, each version in history saying who made it -- the master or which worker (`AssistantProjects.md` 3).
- **It ends** when its chat has ended and every worker in it has finished (section 5).
- **Its end updates the project** as `AssistantProjects.md` 7.2 designs for a chat's: the app writes what its records
  prove, Mila writes the summary, and the project's summary is rewritten from the session summaries.
- **The project's *Chats*** list them, the current chat marked: the chat each came from, who worked in it, its summary and its versions, so
  everything one session did can be restored in one step.

**A worker** is an agent the master uses for a piece of project work, when it decides to (decision 3):

- **The master decides** whether to do the work itself or use a worker -- typically for work that is long, best done
  apart from the conversation, or to run while the person goes on talking. That judgement is the master's, tuned in
  test runs, never a rule of the app.
- **It may split work between several at once** when it judges that best (*current thinking*, 2026-12-25). The master names
  the pieces; how many run together, on which device and on which model is deployment's (*proposed*,
  `../../Direction/DynamicDeployment.md` 14.3).
- **Started by the master** through its tool (`start_worker`, a name to be settled as built), in one project, with a
  brief the master writes.
- **An agent with a task** (`../../Agents/AgentTasks.md`): its budget, its autonomy policy and its trace, decided
  2026-11-03, rather than a new concept. Its context starts from the shared prompt start (8.3) and the brief.
- **The master decides what it knows, and code what it may reach** (*decided* 2026-12-30, `AssistantWhatTheModelIsTold.md` 8): the brief is in the
  master's name and carries the outside-content mark, and no brief widens a folder, the network or a permission.
- **Larger work is kept apart** until the master or the person accepts it -- a branch in history's git underneath; on
  screen, history's words (*History*, *Version*, *Restore*), never *commit* or *branch* (`AssistantProjects.md` 3,
  decision 2).
- **A call that needs the person asks through the master:** the question card appears in the master chat, the one
  place a card appears for a grant (`ToolGate`, and `../../Agents/AgentTasks.md` 5's policy).
- **Waited on or in the background.** The master may wait on a worker within its turn, its own state parked while the
  worker runs, and resume with the result; or leave it running and say so, and tell the person when it finishes.
- **Kept, parked, while its chat is open**, so the master's next piece of work for it resumes rather than starting
  cold. It finishes when its task ends.

### 4.4 A long session

**Decided 2026-12-26:** for a difficult job the master plans a long session, and it runs once the person decides to start it. It
can be interrupted, it works in small steps, and its plan is saved in the project. The rest of this section is *current
thinking*, to be corrected by running real jobs; only the saved plan is built.

**The saved plan, as built** at `0.21.0-dev+225` (`Assistant.ProjectPlan`, `Assistant.TaskPlan`), *decided* 2026-12-26: a project
has one plan, in its `.mila/Plan.json`, and a chat keeps none.

- **Any chat in the project works on it.** It is written after every change, so it outlives the chat, a crash and the deletion of
  the chat that made it. A chat with a plan left unfinished in its project is given it at its first message (`read_plan`, placed;
  the model is to read it itself, `AssistantWhatTheModelIsTold.md` 4),
  and goes on with it only when the person wants that.
- **The person changes it by telling Mila** (`change_plan`): finished steps stay as they are, and everything else may be reworded,
  added, removed or put in another order. A plan with steps left is not replaced by `make_plan`; it is ended by `change_plan`
  first, once the person has agreed. An argument of `make_plan` that said so was tried, and the model set it on a project's first
  plan, with nothing to replace.
- **At most 20 steps are still to do.** Finished ones are not counted, so a plan can grow a pass at a time.
- **It says where its words come from.** A plan written by a chat that had read from outside, or one Mila's own record of the
  project does not name, as when a folder comes from elsewhere with a `.mila` in it, is read as outside words
  (`AssistantInterface.md` 5.6).
- **A project Mila may only read has no plan,** since nothing is written there; Mila says so and works without one.
- **It is shown** on the project's page and once in the Project Explorer, and in the conversation where it was made.

The files, on Windows, macOS and Linux alike, are written whole or not at all, and never through a link.

**Work towards a goal goes round more than once** (*current thinking*): the steps are done, the result is checked against the goal,
and the next pass is planned from what was learned, until the goal is met or the person stops it. So a plan needs its goal and the
goal's check beside its steps, and a limit on its passes that is said when it is reached. These come with the run that works
through the plan by itself, as does whether each step begins with a clean context, which is *open*.

- **It is one agent working through a plan,** a step at a time, each step a task (`../../Agents/AgentTasks.md` 8.1) begun in a
  clean context. On one device that agent is the master's own model. Several at once is for steps that are independent
  (`../../Direction/DynamicDeployment.md` 14.2).
- **A step is the smallest piece whose result can be checked.** It is not done until its check passes, so a run stops near a
  mistake rather than ten steps past it.
- **The plan is the session's memory, and its contexts are temporary.** Each finished step leaves what it did, what it found
  out and what later steps must know. The next begins from its own part of the plan and those notes, never from the whole
  history. Between steps the master checks the result, keeps the notes short and decides whether the plan still holds.
- **The person can read and correct the plan and its notes** in the window or in words. They are kept in the project's `.mila`,
  which no file tool and no command reaches (`AssistantProjects.md` 10.1), so a step gives its notes through a tool.
- **What interrupts it:**

  | Interruption | What happens |
  |---|---|
  | The person speaks to Mila | The run gives up the device, Mila answers, and the run goes on by itself |
  | The person pauses or stops it, by a control in the window or in words | It stays stopped until they say otherwise |
  | The person changes the plan | What is finished stands; the rest changes |
  | The app closes, the machine sleeps or restarts | The plan is still in the project, showing how far it got, and is offered again. Quitting still warns first (decision 9) |

- **A step cut off is done again from its start,** the project's files put back to the version it began from
  (`AssistantProjects.md` 3.3). A change the person made since is theirs, so it is never put back without asking.
- **What left the project cannot be undone or safely repeated,** a message sent or a command that reached the network. It is
  recorded as it happens, before the step goes on, and a step done again is told of it.

**What starting one allows** (*decided* 2026-12-26). The person's yes to a long session covers changes to the project's own files,
and commands held to its folder with no network. Anything beyond that waits for the person. This is what a project's chat has by
`AssistantInterface.md` 5.6, rule 1's exception, so a long session needs no grant of its own:

- **Files:** a write in the project's own folder at *Read and change* already runs without asking.
- **Commands:** one with no network runs without asking once history records what it changes. Until then the person is asked, or
  allows them for the chat. So **history comes first** (`AssistantProjects.md` 12, phase 2: changes are recorded, and nothing restores them yet), as does a container on
  each platform; Linux has none yet (`../../Agents/ContainedPrograms.md` 8, phase 4).
- **What history does not put back:** `.git`, ignored files such as a `.env` or a build folder, empty folders, and files over its size limit
  (`AssistantProjects.md` 3.1). A command may change those too. Whether it may write them while the person is away is *open*.
- **The notes carry the mark.** They are written after reading, so a step that is given them starts exposed (5.6, *What reaches a
  new chat*), however clean its context.

**The runs are made in Mila Assistant** (*decided* 2026-12-26). One job is done twice by Qwen 4 through Mila Assistant's own
session: once in one conversation, and once a step at a time, each step a fresh conversation given the plan and the notes. It shows
whether the steps hold to a plan, whether the notes carry enough, how long real tools take, and what Mila's own agent, prompts,
tools and history need for it. A run through the inference server and another agent program
(`Lib/Tools/Evaluation/run_long_job.py`) shows the model alone; one was stopped in step 3 of its 15, the first two having passed their checks.

- **The first job:** a command-line zip program written from nothing in C++, with its tests: reading, inflating, compressing,
  writing, archives of many files. Each part can be checked, Python's `zipfile` says whether an archive is right, and the
  checks the run is judged by are kept from the model. Its builds are short.
- **The second:** a real defect fixed in a throwaway copy of a large program such as Mila, whose builds take minutes. It is the
  one that shows what waiting on tools costs.

## 5. A master session's end

Decided 2026-12-14:

- **The person ends it** -- *New chat*, or in words.
- **The app ends.** The next launch begins a new master session. With a worker running, quitting warns the
  person and offers *Quit anyway* (decision 9): the window's close and the app's quit on Windows and Linux, the
  application menu's *Quit* and Cmd+Q on macOS, all through Electron's quit and close events. A system shutdown or a
  crash cannot be asked; a worker stopped that way is recorded as stopped, and the next chat's digest says so.
- **A quiet gap**, judged when the next message arrives, never by a timer, so nothing is cut off while the person is
  thinking or away: a long gap with nothing running begins a new master session. Its length is set in test runs, not
  here.
- **A full context**: at the configuration's reliable depth (`../../Tools/ContextProfile.md`) a new master session begins
  carrying the old one's summary (`../../Agents/Compaction.md`). The person sees the chat go on.
- **A message written in another context** (4.2): the chat ends and a new one begins there, the model's conversation
  going on.

**A master session's record closes** once every worker it used has finished, which also ends its project sessions. A
worker that finishes after its chat ended reports into the digest, which the current chat reads; one that finishes
while its chat is open reports to it between turns.

**A new master session starts from** the shared prompt start, what Mila knows of the person
(`AssistantPersonRecord.md`), the day and the focus (`AssistantWhatTheModelIsTold.md` 4), and the digest. The digest is the bridge between
chats; nothing else is carried.

**A chat is named by Mila as its first reply ends** (revised 2026-12-22 from the person's first message, which would have
held their first reply for the name), in a prompt of its own (`../../Agents/QuestionAside.md`), so naming never joins the
conversation.

## 6. The supervisor: later

Designed on its own, after this (decision 10). Nothing here needs it. The supervisor is a meta master, with a purpose
and goals of its own when it runs -- a master of its own over the
workspace, not a worker. What this design leaves ready for it: workers may be started by something other than the
person's chat, their work still landing in a project session, and the digest is where work the person did not watch is
told to the next chat.

## 7. The window

This is the starting point, as built. The window's look and layout are changed in sessions of their own, in the window itself
(`Apps/Assistant/CLAUDE.md`), and this section follows their result.

- **The resting state** is the place the person is looking at and the input beneath it. The left side holds the
  explorers and *Chats*; the right holds properties, folded unless the place has some.
- **A project's page** opens on its summary, with its *Chats*, its App (when it has a data connection), Files and
  History beside it. The Workspace shows its overview.
- **Explorers are never the main area.** In the Workspace Explorer a click shows a project's summary and a double
  click its explorer as well (`AssistantWorkspaceNodes.md` 5.1, unchanged).
- **The conversation rises over the place** in the main area when the person sends or Mila replies, and folds back when
  the person clicks into the place or presses Escape. The input never moves.
- **The focus is named in the input**, quietly: the one sign always shown of where Mila is looking.
- **Work going on** shows in the input as a word in the person's terms, and a click opens the conversation at it. A
  worker's finished work is told by Mila in the conversation; with the window not in front, the system's
  notification as 5.3 built it.
- ***Chats*** lists the chats, the current one first and marked; an earlier one opens read-only, and *New chat* ends the
  current one (section 5).

## 8. The device: one cache, taken in turns

### 8.1 What exists (read 2026-12-14)

- **A model holds one cache**, owned layer by layer by its attention operations. `IKvCacheLifecycle`
  (`Lib/Src/Dnn/Compute/Operations/IKvCacheLifecycle.ixx`) allocates, resets and rewinds it; it has no save or load.
- **Appending only the new tokens is already done:** each family skips the prefix its cache holds
  (`reuse_kv_prefix`, on by default, `../../Dnn/Core/Generation/PromptCaching.md`). Nothing to build there.
- **State beyond K and V:** Gemma's sliding layers keep a ring (`../../Dnn/Quantization/KvCache/SlidingWindowKvCache.md`), Qwen 3.8's DeltaNet
  layers a recurrent state, which `savePosition` already copies so a later prompt can resume from it. A drafter, where
  one runs, has its own (to confirm per family).
- **An agent is one model and one session** (`Lib/Src/Agents/Agent.ixx`): it ends with its model; its session does
  not (`release`).

### 8.2 Saved state

- **What is saved:** everything a model needs to continue a session as if it had never stopped -- each layer's cache
  rows up to the cached length, the sliding ring whole, the recurrent state, a drafter's, the cached length, and the
  tokens the model keeps for prefix reuse.
- **Restored by copy into the same allocations**, so decode replay stays valid (`../../Dnn/Compute/DecodeGraph.md`: a decode step is a
  pure function of device memory, and the position is read from the execution context).
- **Where it goes:** pinned host memory on CUDA (Windows and Linux); on the Mac's unified memory, a copy out of the
  wired cache into pageable memory, which macOS may compress or page out -- a parked state that stayed wired would take
  memory from the model on a 16 GB Mac. **Spilling to disk waits for 8.4's measurements**: the
  planner's budget for it needs numbers that do not exist yet.
- **Only for the life of the process.** The app's end ends the master session (section 5), so nothing needs to be
  matched to the weights, template and prompt across launches; a state is valid for the model that saved it.
- **The Gemma ring item does not need a whole state**: Gemma's `savePosition` copies the sliding
  layers' rings, as Qwen's copies its recurrent state, and the model saves its position at the end of each prompt, as
  Qwen's does. A rewind to that position, or as far before it as a ring rewinds, puts the rings back; the global layers are
  positional and need nothing. The copy is each ring whole once it has wrapped, `window + prefill chunk - 1` rows: by
  arithmetic about 670 MB on the 12B at a chunk of 1,024 (320 KB a position, 2,047 rows), roughly 30 ms into pinned
  memory over PCIe 4, where a whole state at 128K is gigabytes every turn. Taken only where the caller asks for prefix
  reuse. It is the first thing built, on the ops' copies below. By the same arithmetic the 26B-A4B's ring is 200 KB a
  position. *What it is for, measured on the Mac before it* (2026-12-02, 12B Q4_0, chunk 1,024): the first message after a
  turn that wrote about 1,300 tokens in 21 rounds waited 60 s for its first token, its whole prompt of about 6,300 read
  again; the two after it, following short replies, waited 3.0 s and 2.5 s. *Left:* a turn of several rounds saves at its
  last round's prompt, so a next prompt that parts from the history earlier in the turn still reads again
  (`../../Dnn/Core/Generation/PromptCaching.md` section 6; BACKLOG, "A Gemma reply longer than about 1,024 tokens").

**The interface** (agreed 2026-12-14), from the bottom:

1. **The attention ops** (`IKvCacheLifecycle`): the bytes a state of n positions needs, a copy out to host memory and a
   copy back in, ordered on the network's stream, into the same allocations. A positional cache copies rows
   `[0, n)` of each head; a ring copies whole. A cache's scales go with it.
2. **The network** (`LanguageModelNetwork::saveState`, `restoreState`), each family's layers: the caches, Gemma's rings,
   Qwen's recurrent state and convolution windows (its existing `snapshotState`), and the cached length.
3. **The model** (`ILanguageModel::saveState( ModelState& )`, `restoreState( ModelState& )`): the network's state with
   what the model keeps itself -- the tokens its cache holds for prefix reuse and the sampler's random stream. A
   `ModelState` moves, never copies, and is valid only for the model that made it. The save fills a state the caller holds, so a
   conversation saved again reuses its pinned memory; a restore leaves the state spent, keeping that memory. What
   `savePosition` kept for a rewind moves into the state and back, so a restored conversation can still return to its
   last prompt's end.

### 8.3 Taking turns

- **The master is first.** When the person sends while a worker runs, the worker's state is saved at the next decode
  step or prefill chunk, the master's restored, and the master's turn runs; then the worker goes on. A save happens
  when the person sends, not every token.
- **Workers run when the master is idle**, which is most of the time: while the person reads and types.
- **One prompt start for every role**, so a worker that starts cold reuses the leading positions the cache already
  holds: the system prompt and every tool definition, with what differs by role after them. With the master at full
  autonomy the two roles' tools are nearly the same, which makes this the natural shape (to measure: that it costs
  neither role its quality).
- **Several sessions over one model** is the library change: today an agent holds one session. It is general -- any
  program may run several conversations over one model -- so it goes in `Mila::Agents`, and an app adds no capability.
  A **`SharedModel`** holds the model and whose turn the device is; an `Agent` made over one keeps its own `Session` and
  `ModelState`, with a priority, **`First`** (the master) or **`WhenIdle`** (a worker). An agent whose state is the one
  on the device copies nothing. An `Agent` that owns its model, as today, is unchanged.
- **A worker gives way at a pause point inside generation**, between decode steps and between prefill chunks, with
  nothing running on the device; the shared model saves its state and hands the device over. Parking only between
  rounds would leave the master waiting out a whole worker reply, tens of seconds when the model thinks.

  **As built** (step d): a `GenerationPause` given in `GenerateParams` is read once at the top of every decode step,
  every draft round and between prefill chunks; when it asks, the model drains the stream and calls its `pause()`,
  which saves the state, lets another conversation run and restores the state before it returns. What the reply holds
  outside the conversation's state stays with the paused generation, the only thing that can resume it, and is put
  back after `pause()` returns: the token sampled and not yet decoded, the drafter's hidden row (kept on the device,
  where no pass writes it), and the sampler's reply -- its held token, its draws and the presence penalty's flags. With
  a pause given, the prompt is prefilled one chunk at a time at the chunks the network takes itself, so a reply is the
  same with or without one. A pause in the middle of a prompt leaves the prefix-reuse records empty until the prompt is
  done. GPT, which no chat runs, has no pause points. Checked by five mutants, each caught: the pending token, the
  sampler's reply, the drafter's row and its pending token left out, and `SharedModel` not saving the state it takes
  the device from. The drafter's row is caught only on a prompt in prose, through the sampling stream as well as the
  reply: on a synthetic prompt the drafts do not depend on it.

  **As built** (step e): `Mila::Agents::SharedModel` holds the opened model; `Agent( std::shared_ptr<SharedModel>,
  Session, TurnPriority )` takes a seat at it, with its own saved state. A seat holds the device for one generation, not
  a whole response, so others generate while its calls run. Taking the device saves the state of the conversation on it
  and restores the seat's own, if it has one; a seat with none yet goes on from what the caches hold, so it reuses the
  prompt start it shares. A `WhenIdle` seat is its own `GenerationPause`: asked while a `First` seat waits, it gives the
  device up at the pause point and takes it back once none waits. Every `Agent` now sits at a `SharedModel`; one that
  owns its model sits alone, `First`, and copies nothing.

  *Draft, not built:* `../../Agents/Scheduler.md` turns the two priorities into a number for each agent, and the turns into
  steps that several agents share.

### 8.4 Measured as built, on each platform

- The time to save and to restore a state, against the prefill it replaces, at 8K, 32K and the model's planned context,
  on Gemma 4 12B and 26B-A4B, Llama and Qwen 3.8. Arithmetic only, until measured: a 1 GB copy over PCIe 4 is about
  50 ms.
- The master's wait when it preempts a running worker.
- A cold worker's start on the Mac.
- After every restore, tokens identical to the same run never parked, decoded greedily. Not to a fresh prefill's: a
  reused prefix already rounds differently from a whole prefill (`../../Dnn/Core/Generation/PromptCaching.md`), and a restore copies bytes
  back, so the run that never stopped is the one it must match bit for bit.

**Measured on Windows, 2026-12-14** (`Lib/Tools/SavedStateTiming`, `mila-saved-state-timing`; RTX 5060 Ti 16 GB,
PCIe; each model at its planned context; save and restore the median of three after the first save, which allocates the
pinned memory):

| Model | Depth | Prefill from empty | First save | Save | Restore | State | Restore / prefill |
|---|---|---|---|---|---|---|---|
| Gemma 4 12B FP4 | 8,192 | 2,302 ms | 83 ms | 28 ms | 34 ms | 768 MB | 1.5% |
| | 32,768 | 12,117 ms | 127 ms | 42 ms | 50 ms | 1,152 MB | 0.4% |
| | 262,128 | 310,916 ms | 708 ms | 174 ms | 206 ms | 4,735 MB | 0.07% |
| Gemma 4 26B-A4B Q4_0 | 8,192 | 1,471 ms | 67 ms | 21 ms | 25 ms | 560 MB | 1.7% |
| | 37,872 | 9,355 ms | 178 ms | 42 ms | 50 ms | 1,140 MB | 0.5% |
| Llama 3.2 3B BF16 | 8,192 | 1,339 ms | 114 ms | 33 ms | 39 ms | 896 MB | 2.9% |
| | 32,768 | 9,310 ms | 574 ms | 131 ms | 156 ms | 3,584 MB | 1.7% |
| | 73,712 | 35,707 ms | 1,194 ms | 295 ms | 351 ms | 8,062 MB | 1.0% |
| Qwen 3.8 27B FP4 | 8,192 | 6,492 ms | 258 ms | 123 ms | 124 ms | 662 MB | 1.9% |
| | 18,416 | 15,800 ms | 376 ms | 146 ms | 151 ms | 1,301 MB | 1.0% |

The master's first token, its conversation of a few turns and a worker's of about 8,192 tokens:

| Model | Master's state on the device | The worker parked | Sent while the worker generates | A cold worker after the master |
|---|---|---|---|---|
| Gemma 4 12B FP4 | 77 ms | 124 ms | 200 ms | 106 ms |
| Gemma 4 26B-A4B Q4_0 | 34 ms | 82 ms | 143 ms | 85 ms |
| Qwen 3.8 27B FP4 | 285 ms | 654 ms | 740 ms | 420 ms |

Read from these: a restore costs 0.07% to 3% of the prefill it replaces, and the master sending while a worker
generates waits one decode step more than a switch to a parked worker. Gemma, Llama and the 26B copy at about 27 GB/s,
the link's rate; Qwen at about 5 GB/s, well below it (its recurrent layers' copy, not yet looked at). The host memory a
parked state takes is the open cost: Llama 3.2 3B's BF16 cache is 8 GB at 73K, and the 12B's 4.7 GB at 262K, in pinned
memory, which the planner does not yet count.

**Measured on Linux, 2026-12-14** (WSL Ubuntu, Clang 22 and CUDA 13.3, the same RTX 5060 Ti; the models the local hub
holds, Gemma 12B at Q4_0 and Qwen as its 3-bit codebook build; the hub has no Llama, so Llama is not measured here):

| Model | Depth | Prefill from empty | First save | Save | Restore | State | Restore / prefill |
|---|---|---|---|---|---|---|---|
| Gemma 4 12B Q4_0 | 8,192 | 2,770 ms | 287 ms | 28 ms | 34 ms | 768 MB | 1.2% |
| | 32,768 | 14,039 ms | 404 ms | 42 ms | 50 ms | 1,152 MB | 0.4% |
| | 262,128 | 324,665 ms | 1,846 ms | 174 ms | 206 ms | 4,735 MB | 0.06% |
| Gemma 4 26B-A4B Q4_0 | 8,192 | 1,462 ms | 144 ms | 21 ms | 25 ms | 560 MB | 1.7% |
| | 37,872 | 9,324 ms | 497 ms | 42 ms | 50 ms | 1,140 MB | 0.5% |
| Qwen 3.8 27B FP4, 3-bit codebook | 8,192 | 8,118 ms | 548 ms | 141 ms | 143 ms | 662 MB | 1.8% |
| | 31,728 | 36,299 ms | 1,095 ms | 195 ms | 207 ms | 2,133 MB | 0.6% |

| Model | Master's state on the device | The worker parked | Sent while the worker generates | A cold worker after the master |
|---|---|---|---|---|
| Gemma 4 12B Q4_0 | 41 ms | 97 ms | 246 ms | 222 ms |
| Gemma 4 26B-A4B Q4_0 | 34 ms | 114 ms | 320 ms | 154 ms |
| Qwen 3.8 27B, 3-bit codebook | 314 ms | 792 ms | 1,254 ms | 474 ms |

A save and a restore take the same time as on Windows, at the link's rate; the first save, which allocates the pinned
memory, takes two to three times as long.

**Measured on the Mac, 2026-12-14** (M1 Pro 16 GB, Gemma 4 12B Q4_0 in FP16, the only model its store holds; kept binary
`~/mila-work/f-timing-194`; the planned context, 262,144, not measured: its prefill alone is the better part of an
hour):

| Depth | Prefill from empty | First save | Save | Restore | State | Restore / prefill |
|---|---|---|---|---|---|---|
| 8,192 | 77,374 ms | 171 ms | 58 ms | 21 ms | 768 MB | 0.03% |
| 32,768 | 383,673 ms | 315 ms | 369 ms | 252 ms | 1,152 MB | 0.07% |

The master's first token: 560 ms with its state on the device, 1,384 ms with the worker parked, 1,414 ms sent while the
worker generates; a cold worker after the master, 533 ms. The state goes to pageable memory; why a later save at 32K cost
more than the first is not looked at. Decode is not replayed on
Metal (`BACKLOG.md`), so the tool logs that replay is off. From here this phase runs on Windows only.

**Paging** -- fixed blocks, a block table per sequence read by the GQA operation on CUDA and Metal, batched decode --
comes only if these measurements show one cache taken in turns is not enough (decided 2026-12-14). The session API
does not change when it does. It would also have to answer what the ring and the recurrent state, which do not page,
become. The measurements above say what a turn costs, not what a batch would gain. That is proposed as the next one: two
to eight workers decoded together against the same workers in turns (`../../Direction/DynamicDeployment.md` 14.5).

## 9. Where each part lives

| Part | Where |
|---|---|
| Saved state: copy a cache out and in | `Mila::Dnn`, the attention ops (`IKvCacheLifecycle`), CUDA and Metal |
| Saved state: save and restore | `Mila::Dnn`, each family's network and model, beside `savePosition` and `rewindKvCache` |
| Several sessions over one model, the master first | `Mila::Agents` |
| A task's budget, policy and trace | `Mila::Agents` (`../../Agents/AgentTasks.md`) |
| A chat's name as its first reply ends | `Mila::Agents` (`../../Agents/QuestionAside.md`) |
| The master, focus, chats and their end | Mila Assistant (`Apps/Assistant/Session`) |
| Workers started by the master's tool | Mila Assistant, on the tasks and several sessions of `Mila::Agents` |
| Project sessions, a project's *Chats* and their end's update | Mila Assistant, on `AssistantProjects.md` 3 and 7.2 |
| The digest | Mila Assistant |
| The window, the warning on quit | Mila Assistant (`Apps/Assistant/Ui`, `Window`) |

Library changes need agreement (CLAUDE.md, *API Boundary*); this section and 8.2's interface were agreed on
2026-12-14.

## 10. Phases

Each phase leaves a working Mila Assistant on Windows, macOS and Linux (Linux's window unverified, as everywhere).

1. **Saved state in the library**, every family and both backends, with 8.4's measurements, and several sessions over
   one model in `Mila::Agents`. It closes the Gemma ring item and, with today's window, the Mac's wait on a chat
   switch. Built in this order: (a) the ops' copies on CUDA and Metal; (b) Gemma's rings through `savePosition`, its gate
   measured on the 12B at 128K; (c) `saveState` for Llama, Gemma and Qwen, tested against the run never parked; (d) the
   pause point inside generation; (e) `SharedModel`; (f) 8.4 on Windows, Linux and the Mac.
   **Status (2026-12-14):** built. (a)-(e) tested on CUDA (Windows and WSL) and Metal (the Mac); (f) measured on
   Windows and Linux, and on the Mac at 8K and 32K (8.4). From here the phase is worked on Windows only; Llama is not tested at the agents' level, the store having no Llama an agent opens.
2. **The master chat and project sessions:** chats and their end, named on the first message, focus and the input's
   chip, the master working with full autonomy, its work in a project kept as that project's session and ending with
   its update, a project's *Chats*, the window of section 7, and *Chats*; today's chats are not kept (decision 12).
   **Status (2026-12-14):** step 1's session side built, on Windows: chats in a new `Chats` folder, in no project,
   `Conversations` left unread; an earlier chat opens to be read; *New chat* and a quiet gap of four hours (a starting
   value) end the chat; `turn.send` carries `focus`, which gives the master the project's folder and tools, the
   project's own words placed with `where_and_when` after the message; `move_chat`, `move_to_project`, `chat_on_hold`,
   the held chat and requests retired. **Page (2026-12-15):** the bar goes on with the one conversation wherever the
   person writes, the message staying on the page it was written on, its focus; an earlier chat opens to be read, and
   what is written there goes on in the current chat; *New chat* begins one in no project; *Chats* lists the current
   chat first; the Navigator's Chat is the current chat; the held chat's line and *Move to* are gone. Open: how an
   unfinished setup interview goes on, an earlier chat being read only (`Issues/Vnext.md`).
   **Steps 2 to 5 (2026-12-15), on Windows:** the tools and the system prompt are the same in the Workspace and in
   every project, so a move reads nothing again (4.1): a project's tools are offered everywhere, and a call that needs
   what the focus lacks says so in its result, the person never asked about it; the prompt's project passages are
   worded for wherever the person is. Measured on Gemma 4 12B FP4 at 16K: a move into a project read before, or back
   to the Workspace, has its first token after 113 to 115 ms; the first move into a project in a chat, which is given
   its notes, records and app, 1.9 s. The cost is the prompt: 6,269 tokens before any message, where the Workspace's
   was 2,539, measured by a scripted drive of the page's state against the session. *The focus:* the input names it
   quietly, the project's or *Workspace*, and a project's name typed in the message, any case and as words of its own, is a chip that the message carries, set
   aside with its close (4.2). *Project sessions:* every call is stored with the project it ran in, and a chat's
   project sessions are read from its calls -- a file written or edited, a command run, the app written, a plan made
   or moved on; reading alone is none -- each with its own times, files and commands (`Assistant.ConversationSummary`
   `sessions`); at the chat's end Mila writes each one's summary in a question aside while the chat is in the cache,
   stored with the chat (`project_sessions`); a project's *Sessions*, on its page and in its explorer, list them, a row
   opening the chat it came from. *The window (7):* the conversation rises over the place when the person sends, or
   when Mila takes them somewhere, and folds back on Escape, its head's fold, the Navigator's Chat, or a place the
   person goes to; folded, work going on is a word over the input -- *Working*, *Needs you*, *Replied* -- that raises
   it, and at rest nothing is said there. *A full context (5):* a reply that compacted the conversation rolls the chat
   over once it ends: the chat ends as at *New chat*, its sessions summarized, and a new one under the same name goes
   on from the compacted conversation, the window showing it go on. Not built: the project's own summary rewritten
   from its sessions' (`AssistantProjects.md` 7.2's step 3), so `note_understanding` stays; a session summary from a
   chat that read from outside applies at once, marked, rather than waiting for the person; the trigger is still the
   context's limit, the configuration's reliable depth waiting on profiles (`../../Agents/Compaction.md` decision 3); and
   who worked in a session is Mila alone until workers (phase 3).
   **A look in the window (2026-12-15), on Windows:** a project Mila makes on the person's yes comes into focus in the window
   too, as one the person makes does; no project "opens", on screen or in Mila's words, it comes into focus; a
   project's list is *Chats* (decision 7), a chat joining from its first message there or its first call that runs
   there, reading included; the Navigator has no Chat, the conversation rising over the place in focus, and a click
   into the input raises it. Later the same day, a chat has one context (4.2): listed and opened only there, a past
   project chat read over its project, a message in another context beginning a new chat, a project made from a
   Workspace chat taking it whole, and the input naming no focus in the Workspace. Not covered by a session test: the
   new chat on a move (`SessionProcess::beginChatIn`), checked in the window.
3. **Workers, and the long session (4.4):** started when the master decides, waited on or in the background, kept and parked while their chat is
   open, their work in the project session, calls needing the person asked through the master, the digest, and the
   warning on quit.
4. **Workers decoded together, then paging,** only if measurements call for it: phase 1's and 3's, and batched decode
   against turns. The steps and their order are `../../Direction/DynamicDeployment.md` 8's (*proposed*, 2026-12-25).

The supervisor follows, designed on its own (section 6).

## 11. Open

Answered 2026-12-14:

- Append-only generation: exists (8.1).
- A click on a project in the Workspace Explorer: changes the focus, never the conversation (4.2).
- Where a finished agent's event goes, and when a project session's record closes: 4.3 and section 5.
- Tying a saved state to the weights and prompt: not needed; states live for the process (8.2).
- Slots or paging first: neither; one cache taken in turns (section 8).
- A: *Sessions*, then *Chats* (decision 7, 2026-12-15). B: warned, *Quit anyway*. C and D: master sessions are chats, under *Chats*. E: the supervisor comes
  later, a meta master. F: the master is Mila Assistant, with full autonomy, a project app's tools included; it decides
  whether to use a worker, and the project session is updated either way. G: today's chats are not kept.

Nothing is open in this round. What is left to settle is settled in test runs: where the master's judgement falls
between working itself and using a worker, the quiet gap's length, and the window's details.

## 12. Relationship to other specs

- `../../Direction/MilaVision.md` -- what this builds towards: one assistant for a person's digital life.
- `AssistantWorkspaceNodes.md` 5.3 -- its chats (request and chat, the held chat and its line, `chat_on_hold`, a
  conversation's home) are superseded by sections 4 and 5. What stands: the conversation always in the main area, a
  click and a double click in the Workspace Explorer, Mila naming a chat on its first message, the system notification when work
  finishes away. The date, time and place are `AssistantWhatTheModelIsTold.md` 4's.
- `AssistantProjects.md` 7 and 8 -- what a chat leaves in a project, and what its end updates.
- `AssistantInterface.md` -- going somewhere by asking, what content may cause, and what leaves the computer.
- `../../Agents/AgentTasks.md` -- a worker is a task.
- `../../Agents/Compaction.md` -- a full master session rolls over with its summary.
- `../../Agents/QuestionAside.md` -- names a chat as its first reply ends.
- `../../Dnn/Core/Generation/PromptCaching.md`, `../../Dnn/Quantization/KvCache/SlidingWindowKvCache.md`, `../../Dnn/Compute/DecodeGraph.md` -- the cache's reuse, ring and replay that
  saved state builds on.
