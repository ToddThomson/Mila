# The Mila Vision

**Role:** Direction. **Written:** 2026-11-18, against `0.21.0-dev+153`. The evidence read for it is in
[`../Notebooks/MilaVisionEvidence.md`](../Notebooks/MilaVisionEvidence.md).

**This is where Mila is going. Everything we do from now on builds towards it**. We get there by
small engineering steps, each discussed and specified (section 11).

Every statement here carries one of four standings, because a vision that blurs them turns a suggestion into a
commitment:

| Standing | Meaning |
|---|---|
| **Decided** | Settled. Changing it is a decision of its own. |
| **Current thinking** | Where things stand today. Design on it, and expect it may move. |
| **Proposed** | A recommendation. Nothing rests on it until it is taken up. |
| **Open** | A question that needs discussion. |

Text from ChatGPT is input under advisement. It appears here only where it was taken up, or as a proposal or question
marked as such.

---

## 1. The vision

**Decided.**

**Mila Assistant is the top-level product:** a safe, secure, private and, above all, local personal assistant that
helps a person navigate their digital life.

**The Mila library is equally important:** the LLM stack underneath it underpins everything.

**The two are one project built in one direction:** the technology is built and understood from bottom to top, then
put to use through a general purpose meta app.

Workspace projects are a good component, and not the whole scope. Someone may ask Mila to find an invoice from six
months ago, plan a holiday, explain a document, research a subject, organize photographs, remember a commitment,
develop software or sort out an administrative problem. These are all natural requests to the same intelligence, and
most of them should never have to become a project.

**The person has one conversation, with Mila** (*decided* 2026-12-14), wherever they are in the workspace. It is kept
as chats, each a stretch of that conversation about the Workspace or about one project, and an earlier one is there to
be read. Mila does the work itself or hands a piece of it to a worker, which never talks to the person. The design is
`../Apps/Assistant/AssistantMasterSession.md`, and it decides where older text here speaks of many chats.

### 1.1 The goal as it looks today (2026-12-01)

**Current thinking:** a simple, universal process that solves problems over time, and that Mila itself can improve.
The goal will move for a while, so this section is rewritten as it moves, each version dated, and the earlier ones are
in the history. It came from reading a stopped run (9.3), and from the question beside it: whether every problem
intelligence, human or AI, can solve fits one generic project container.

**The picture, as it stands** (*current thinking* where marked, *proposed* elsewhere):

- **A person brings Mila anything,** and most of it ends in a reply (section 1). What outlives one reply is **lasting
  work**, and lasting work is held in one shape, whatever it is about: a goal; a check that says when it is done; a
  place to work in, a folder or none; and its journal (*proposed*). Whether every problem fits that shape is open
  (section 14, question 10).
- **The project's record is its Journal, writeable by all intelligences** (*decided* 2026-12-01). The app, the model doing the work, a peer, the
  person, an expert and the supervisor all write to it, and every entry says who wrote it and what it rests on
  (*proposed*). Entries the app writes from what it saw are facts: the commands and how each ended, the files written,
  the plan's progress. Entries a model writes are beliefs, each with its evidence, until something checks them (9.3 has
  the run that showed why). The person's entries carry the person's authority, and an expert's are content from outside
  (9.1, section 8): they inform the work and do not direct it. `../Apps/Assistant/AssistantProjects.md` 7.3's classes are the
  journal's kinds of entry, and its timeline (section 8) is a view of the journal.
- **The journal is kept whole; what a reader is given is a view of it** (*current thinking*, 2026-12-01): kept in
  history, nothing is ever lost, but a reader has a size limit, as a context window does. The journal is append-only, kept in the project's history and never trimmed; a long output is
  stored beside it and referred to. The limit is on the view, built for its reader's context and job, as the planner
  prices a context for a device. By arithmetic, run 4's record alone was about 9,000 tokens under one fixed rule, so ten
  such attempts would outgrow a 64K window; a view is layered (*proposed*):
  1. **Where it stands,** always given and kept small: the goal and its check, status, open questions, accepted
     findings, and the last attempt's summary and review. Each line points at the entries it came from; this layer is
     rewritten, the entries never are, and a model's change to it from an exposed chat waits for the person
     (`../Apps/Assistant/AssistantProjects.md` 7.2).
  2. **The latest attempt or two in detail,** since detail is where a cause hides: run 4's was the first line of its
     configure output.
  3. **Everything older on request,** through a tool that reads the journal by time, author or search. That is what
     makes keeping everything useful.

  The app condenses facts without a model (a command, its exit code, its first error lines). A belief shown wrong is
  marked refuted and kept, so no attempt repeats it. Condensing across attempts is compaction across chats
  (`../Apps/Assistant/AssistantProjects.md` 7.1), and the labels of who wrote an entry and whether it is fact or belief survive
  it (section 9, *Labels that survive compaction*). Readers differ: a reviewer is given layers 1 and 2, the supervisor
  a line or two per journal. How small layer 2 can be before a review stops finding the cause is measured before any
  budget is set.
- **Work is done in attempts, and every attempt writes to the journal** (*current thinking*): the project's state is
  updated for the next try, whether the person starts it or Mila does. A **project session** is one chat's part in a
  project, Mila's own work and its workers' together (*decided* 2026-12-14, replacing 2026-12-01's words): it writes to
  the project's journal, and a chat about the Workspace does not. A session working towards the
  goal is one attempt (9.2); the supervisor's work with nobody there is a session too.
- **An attempt that stops short climbs a ladder of help,** each rung reading the journal, not the transcript, and
  writing what it found back to it (*current thinking*):
  1. **Reflection:** the model that tried reads the journal afresh and writes what to try next.
  2. **Peer review:** another local model reads the journal.
  3. **The person:** one precise question, built from the evidence. It saves time and tokens: a quick answer puts the
     model back on track at once.
  4. **Expert review:** a frontier model through its API, the send seen and approved (section 3, 9.1).
- **Effort is chosen per role, and Mila may change it as the work goes** (*current thinking*, 2026-12-01): the harness
  works with intelligences, the reasoning level is a lever, and owning the model stack allows adjusting it on the fly.
  It came from watching Qwen 3.8 at its default, xhigh,
  think 33,000 tokens before its first call in the retry, and spend 83% of run 4's output thinking. *Proposed:* doing
  the work (writing a file, running a build, marking a step) at a low level; reflecting and reviewing, one round each
  over a short journal view, at the highest; and a stuck attempt raising the level before the ladder calls a peer.
  The levels are the model's own, as its template lists them (no layer invents one, `../Deployment/ModelHandle.md`); a budget the sampler holds a round's thinking to, which owning the stack allows, is a new
  lever beside them and is *open*, since it ends a thought where the model did not. *Measured cost of changing it
  mid-turn* (2026-12-01): Qwen's template writes the level into the system prompt, so a change there makes the next
  round read the whole prompt again, as a change to the offered tools did in the retry (47,390 tokens); a level changes
  where the context is built anew (a new session, a review) until the template allows better. Every choice here is
  measured against the defaults, which stay the rule for evaluating a model.
- **The next attempt starts from the journal,** whether the person starts it or Mila does: one way in, the same
  journal either way.
- **A supervisor keeps lasting work moving** (*current thinking*, 9.3): on a schedule, over every project and every
  other kind of lasting work, it reads the journals, finds what has stopped, and climbs the ladder for it. With nobody
  there it goes as far as the rungs that need no one (1 and 2) and leaves the rest waiting for the person.
- **The process improves itself from its own journals** (*current thinking* as the aim; the means *proposed*): which
  rung got which kind of failure moving, at what cost, so the order and the prompts can be changed by measurement; and
  lessons that outlive their project, such as how this computer builds a C++ module, kept as findings with their
  evidence and accepted before they are trusted.

**What does not move with it:** the promises (section 3), the person in control (section 7), content that may not
direct Mila (section 8), and suitability decided by measurement, never by a model's name (9.1).

**First evidence** (2026-12-01, on the development machine): run 4's record, built by a fixed rule, and a
prompt that names no cause, given to two models at their defaults. Gemma 4 26B-A4B, reviewing as a peer, named a real
cause in 5 of 5 runs at about 50 seconds each; Qwen 3.8 27B fp4-cb3, reflecting on its own attempt, listed one but
ranked it after more of what had already failed, in 465 seconds (one run). Small samples; whether an attempt started
from a review then finishes is the next measurement.

### 1.2 The Workspace: intelligent nodes, fixed rules, free structure (2026-12-09)

**Current thinking:** the Workspace is the root node, and a project is an intelligent node: a container with general
information, knowledge, connectors to data sources and the like. No structure constrains it: the engineering needs
some, but the structure is free to change itself. It is large in scope, so it is designed and built iteratively, with
course adjusted as it goes, as the Mila system itself is meant to work.

It came from thinking of the workspace as a tree of projects, each with intelligence of its own, the Workspace being
the collective; a ChatGPT session was read as input under advisement, and what is taken from
it below is marked *proposed*. Its example: a Health node holding Running, Sleep and Nutrition, each with its own
knowledge, conversations and sources, and Health understanding what none of them sees alone.

**The picture, as it stands** (*current thinking* where marked, *proposed* elsewhere):

- **The Workspace is the root node, and every project is a node beneath it.** A node is a container with what it knows,
  its conversations, its sources and the connectors that reach them, and the intelligence that works on them. Nodes
  hold nodes. **The chats are nodes too** (*decided*, the same day): the workspace is a graph of projects and of chats,
  each chat the Workspace's or one project's. Everything in the workspace is available to a chat,
  knowledge and applied intelligence are stored in every node, and each node can search every other.
- **The rules are fixed; the structure is free** (*current thinking*; the line between the two *proposed*). The
  engineering fixes only what any structure needs:
  1. a node's identity and its container, its `.mila`, which outlive a move or a new name;
  2. its record, the journal (1.1), append-only, so every change to the structure is seen and can be undone;
  3. that nodes hold nodes, with the Workspace at the root;
  4. the labels on every entry: who wrote it, said or inferred, fact or belief, and whether it came from outside
     (sections 6 and 8);
  5. the rules themselves: the gate, the local promise (section 3), and what may direct Mila (section 8).

  Everything else is what the structure holds about itself, and changes: whether a node ends or goes on (a check that
  says it is done is something a node may hold, not a kind of node), which nodes it holds, its links to others, its
  sources, and how its knowledge is arranged.
- **Changing the structure is work like any other** (*proposed*): splitting a node, joining two, moving one under
  another, or carrying a lesson up to where more nodes can use it. Mila proposes it in words, the person agrees, the
  journal records it, and it can be undone. This is `../Apps/Assistant/AssistantProjects.md` 6, the structure worked on together,
  taken from one folder to the whole workspace. A structure that changes itself can drift until the person no longer
  recognises it, so nothing about the structure changes unseen.
- **The tree is a record, not the folders** (*proposed*): each node's record names the node that holds it, and its
  folder stays where it is. A tree read from nested folders would move the person's files at every reorganisation, and
  could not hold a project on a folder the person chose elsewhere (`../Apps/Assistant/AssistantProjects.md` 2.1, 10.1). Section
  6's "originals stay where they are" holds for the structure too.
- **The nodes form a tree; what they know relates as a graph, by evidence only** (*proposed*, from the ChatGPT
  session). Running's data bears on Sleep, and Nutrition on both, without making one the parent of another. Every link
  points at what showed it and can be deleted, so section 6's caution about a graph of a local model's extractions, and
  `../Apps/Assistant/AssistantInterface.md` 9's held-back links, still hold.
- **What passes between nodes** (*proposed*): **up**, a node's *where it stands* (1.1, layer 1) is what the node above
  reads; **down**, accepted lessons and what Mila knows of the person; **across**, what a node retrieves when it asks,
  by search, never pushed into its context. A node that has read from outside carries that label into whatever it
  passes on: one that read a web page cannot steer its neighbours through a summary (section 8).
- **Mila knows what kind of world it works in, and finds the rest** (*decided* 2026-12-30): the master starts with the concept of the
  workspace, the day and the project in focus, and never a list of what the workspace holds. What it needs beyond that it finds by its own calls,
  above all by search. A worker starts with what the master gives it. The design is `../Apps/Assistant/AssistantWhatTheModelIsTold.md`.
- **The person is one of the intelligences at work here** (*decided* 2026-12-30): what they do in the window tells Mila something, as their words
  do. The app passes it on in its own name, and never writes as the person or as the model.
- **Search is the way into the whole** (*decided* 2026-12-30 as how the master sees its world; its reach here *proposed*): over one node, a node and everything it holds, or the workspace,
  available in every session wherever the person is, and answering from cited records (section 6), with what was
  measured kept apart from what is supposed. Searching by words needs nothing new; searching by meaning needs an
  embedding model the library does not run today, which is library work (section 2, rule 1).
- **The knowledge underneath is a service, not a model** (*proposed*): indexing, scopes, links, provenance and labels
  are deterministic, and the models interpret, reason and write. It sits on section 14 question 4's line: labels and
  their enforcement in `Mila::Agents`, the store and connectors in the app.
- **The root's intelligence is the supervisor** (*proposed*): 9.3's supervisor is the Workspace node's own agent, and
  a node above others reads its nodes as the supervisor reads journals. On the 16 GB reference card one model takes each
  node's part in turn (9.1), so the collective is shared time, not agents running side by side; a machine with room may
  do more. Decoding several agents together would change that on one card too (`DynamicDeployment.md` 14.2, not built).
- **A project has an app of its own, and the Workspace is where they live** (*current thinking*): a
  project app is the person's own local, private, secure app, made for them by Mila, and the workspace is where those
  apps live, as on a tablet: an operating system centred on the person, all local. The workspace is the person's own,
  and semantic and structured search, by the person and by Mila's agents, is allowed at any level. What sets such an
  app apart from an old-style one is that its input is conversational, perhaps beside some fixed navigation. Mila writes each app for the person and changes it as they talk;
  connectors bring the project its data. The design is
  `../Apps/Assistant/AssistantProjectApps.md`, project nodes first, the Workspace's own later.
- **How we get there** (above): iteratively, learning along the way and changing course, as Mila itself is meant
  to work. Nothing here is fixed ahead of being built and used. Each step is a small design, built, used and measured
  (section 11), and this section is rewritten as the picture moves, as 1.1 is.

## 2. One stack, two equal halves

```
             the person: what they want to understand, find, organize, make or get done
                                           |
Mila Assistant        the general purpose meta app: one conversation, every ability, the person in control
                                           |
Mila::Agents          the agent, its session, tools, the gate, the grant, tasks
                                           |
Mila library          model handle, deployment planning, models, components, operations, tensors
                                           |
Backends              CUDA, Metal, CPU host
```

**The technology is built upward, and the Assistant's needs come back down as requirements.** That is how the two
halves stay equal: the library is not a finished foundation under an app, and the app is not a demonstration on top
of a library.

**A general purpose meta app gains abilities as sources and tools under one set of rules, not as features with
screens of their own** (*proposed*, as what "meta app" asks of the design). Mail would not be a mail feature. It would
be one more source with its labels and permissions, and tools that act on it through the same gate. This continues
the decision that there are no activity cards (`../Apps/Assistant/AssistantInterface.md` section 1).

Three rules hold the halves together:

1. **An app adds no capability to the library; it exposes what the library has** (`CLAUDE.md`; `Direction/Direction.md` 3.3).
   This stays in force and matters more now. An app's own tools and connectors remain its concern
   (`../Agents/ToolCalling.md` section 5).
2. **What the Assistant gains in the library is usable from a developer's own program,** and a test or sample shows
   it (*proposed*).
3. **The library keeps its own test.** `Direction/Direction.md` section 1's question, whether a release lets a developer
   harness intelligence more directly, stays the library's. The Assistant adds a second test, it does not replace that
   one.

## 3. The promises

Each word in the vision has to mean something that can be checked. A promise nobody can test is marketing.

| Word | What it promises | Standing |
|---|---|---|
| **Local** | **Your data is read, indexed and reasoned over only on your machine, and nothing leaves it unless you approve that specific thing.** | Current thinking |
| **Private** | What Mila holds about you is yours: you can see it, trace it and delete it. Whether it is also encrypted at rest is open (section 6). | Proposed |
| **Secure** | Content Mila reads cannot make it act against you, and each action runs under what you allowed. | Proposed |
| **Safe** | Mila does not quietly take over. It understands, proposes and acts at levels you control, and what it did can be seen and, where possible, undone. | Proposed |
| **Personal** | Mila knows your context, so you do not have to explain your life again each time, and it can show where what it knows came from (3.3). | Proposed |
| **Honest** | Mila says what happened, and what it does not know, did not check or got wrong. It never speaks as you or as the model, and it shows where what it says came from (3.2). | Decided 2026-12-30 |

**What the local promise means.** Mail still arrives from your mail provider and a calendar from its server. What Mila
learns from them stays with you. The model, the index and the reasoning are on your machine. A frontier model could
only ever be an explicit opt-in for a specific request, since it would send data out.

**What "that specific thing" requires** (*proposed*, each a consequence of the promise):

- **Reading a web page counts as data leaving.** Its address goes out, and an address can carry private text.
- **An approval "for this conversation" cannot cover an outward action,** because it approves sends nobody has seen.
- **An approval shows what is leaving and where it is going:** the exact address, search words or message, never only
  "Mila wants to use the web".
- **Approval is not sufficient by itself.** A long message or address can hide something a person will not notice, so
  section 8's rules must also stop untrusted content from steering what is sent.

**The promise is tested.** The conformance check is: with no approval, no connection carrying anything from the
person's data is accepted. Tool connections already pass through the grant's own transport (`../Agents/ToolCalling.md` decision
3), so that is where it can be held. Connections the app makes outside the tools need the same check.

### 3.1 The person brings the work, Mila does the setup

**Mila is not about hardware, specific models or configuration** (*decided* 2026-12-28). The rest of this section is
*proposed*.

A person or a program says what it wants done. Mila finds what the machine has, and decides how to run well on it.

- **Mila decides what it can work out.** Which device, how much context, which cache, whether a draft model runs, and
  which experts sit on the card all follow from the machine and the work. None is a question for the person.
- **There are no configurations per card.** A 12 GB card, a 16 GB card and a Mac are inputs to one planner. A model has no
  rule of its own about where it must fit.
- **What one model gains, others can use.** A way of running well, such as expert caching, belongs where every model that
  needs it can reach it.
- **Every decision can be seen and changed.** The plan says what was chosen and why, and a developer can fix any part of
  it. Hide complexity, never capability.
- **Mila says so when it can't run well,** in plain words, with what would help. It never leaves the person to find a
  setting.

**The test for every feature:** does this ask the person for something Mila could work out? If so, it is not finished.

**The check:** on each machine we test, a fresh install reaches a first useful reply with no hardware, format or memory
question asked, and no setting changed.

### 3.2 Honesty to earn your trust

**Decided 2026-12-30:** Mila is honest, to earn the person's trust. Many people do not trust AI, and Mila is to give them a reason to. **Honesty is
the promise. Trust is what a person gives** when Mila is honest and keeps the other promises, so Mila never claims it. How Mila works
for and with a person should always build it.

**Honest has four parts:**

1. **Mila says only what happened.**
2. **It admits what it does not know, did not check or got wrong.**
3. **It never speaks for the person or for the model.** The voices are `../Apps/Assistant/AssistantWhatTheModelIsTold.md` 3's. What Mila drafts for a
   person to send is theirs only once they have seen it and approved it (*proposed*).
4. **It shows where what it says came from.**

The rest of this section is *proposed*.

**The aim is trust that is deserved.** Someone who trusts Mila more than it has earned is worse off, so Mila also shows when to check.

**Code holds what it can, and the rest is measured.** Code can keep the record true, the voices apart and the sources real. Whether a
model's own words are true cannot be held by code. It is measured on each model Mila Assistant offers, and the figures are published.

| Part | What shows it |
|---|---|
| What happened | No step of a plan shows as done unless it was itself marked done. Claims of work the record does not hold are counted, on real tasks |
| What it admits | Asked what it cannot know, how often a model says so. An action that failed, or waits for the person, is never reported as done |
| The voices | A scripted run finds no turn under another's name, and no pasted text given as the person's |
| The sources | Every page and chat a reply names is one it read. An answer from the model's memory can be told from one that has a source |

**Where it is not true today** (read in the code and in earlier runs at `0.21.0-dev+244`, nothing run for this):

- **What happened:** models have claimed files, notes and changes that the record shows they never made (9.3), and nothing compares a reply with
  the record. The app marks steps of a plan done that nobody marked.
- **What it admits:** a failed step and a reply cut short are shown. A model's wrong answer is often a confident one
  (`../Tools/ContextProfile.md`), and Mila has no way to say that something it said earlier was wrong.
- **The voices:** since `0.21.0-dev+246` the app speaks in its own name, and the summary of a long conversation stands in the model's. Left: a project's
  instructions are given to the model as the person's, also where Mila wrote them, and the setup's greeting is stored as Mila's words.
- **The sources:** kept for the files Mila makes and for what it remembers of a person. A reply's own are only asked for in the prompt, and nothing
  checks them.

Those not filed before are in `../../Issues/Untriaged.md`, each with the word *honest*. *Honest* is one of the words v0.21.0 is held to (12.1).

### 3.3 The longer you work together, the better Mila gets

**Mila remembers, so the person does not have to** (*current thinking* 2026-12-31). An assistant does not put the burden of memory on the person it works for.

**Memory is there to build what Mila and the person know in common, not to store what was said.** The conversation does that. What two intelligences already
share need not be said again. The more they share, the fewer words they need, and the less the model's context has to hold. So Mila gets better the longer the two
work together, on the same model and the same machine.

**The conversation is never changed, and Mila's memories are revised** (*decided* 2026-12-31). A conversation belongs to everyone in it, is kept whole, and can be read by
all of them. Mila makes its memories from it. When one is revised, the words it came from carry a mark that says so.

This is what makes *Personal* true. The rest of this section is *proposed*.

- **The context window is the model's main limit, and working within it is Mila's engineering problem,** never the person's. Nobody is asked to start again because it
  is full, to shorten what they say, or to look for something they said before.
- **What they share is not free for the model.** The person carries it in their head. A model knows only what is in its context, so Mila has to bring in the right small
  part each time.
- **Mila brings things up.** Having to ask means having to remember that there is something to ask about.
- **They share a language.** A few words mean the same to both, on the screen, in what the person says and in what the model is told.
- **When Mila acts on something from memory that the person did not spell out, it says what it took them to mean.** A misunderstanding is put right once, and then it is
  shared too. This does not wait for the model to feel unsure, since a wrong answer is often a confident one (`../Tools/ContextProfile.md`).
- **What is shared belongs to the person.** It is kept in files on their machine. They can see it, correct it and delete it, and it outlasts any one model.

**The test for every feature:** does this ask the person to remember something Mila could? If so, it is not finished.

**The check:** the same tasks, with no memory and after weeks of work together. The person needs fewer words, the answers are as good or better, and how often something has
to be told to Mila twice is counted and falls towards none. Whether the context also holds fewer tokens is measured, not assumed.

**Where it is not true today** (read in the specs at `0.21.0-dev+249`, nothing run): Mila keeps notes on a project and what it remembers of a person, and finds past
conversations by their words when it searches. But a long conversation becomes one summary with all its topics together, nothing says that something said earlier no longer
holds, Mila does not bring up older work by itself, and nothing measures whether it gets better with use. The design is `../Apps/Assistant/AssistantConversationMemory.md`.

## 4. Two perspectives, one Mila

**Current thinking:** the activity view pairs human and digital intelligence, and the digital-world view gives the
engineering on the LLM stack its structure.

- **The person works through intent and activities.** They say what they want. They do not first decide whether it is
  a chat, a project, research or a document.
- **The engineering works over a structured representation of the person's digital world:** sources, records, people,
  events, what was made, where each came from, and what each may be used for.

**The two are kept separate** (*proposed*). The human model can stay natural and open-ended because the engineering
model below it carries the structure. A project may hold several activities, and one activity may touch several
projects, sources and agents.

| What the person experiences | What the stack works with | Where Mila stands |
|---|---|---|
| Something I want to get done | Intent, then a plan and its steps | `make_plan` today; the library's task later (`../Agents/AgentTasks.md`) |
| Research | Retrieval, evidence and its sources | Web tools today; retrieval not designed |
| Project | Lasting context and what was made in it | `../Apps/Assistant/AssistantInterface.md` phase 4 onward |
| Remember | Personal Context and session memory | Section 6; `Direction/Direction.md` 6.4 |
| Make something | A file or reply, and where it came from | *Made*, `../Apps/Assistant/AssistantInterface.md` rule 4 |
| Get it done | The agent, its tools, the gate and the grant | `Mila::Agents` |

**Words.** *Activity* here means what a person is trying to do. It is not the activity cards removed on 2026-11-16 and
not the *Activity* view of what happened. `Mila::AI` in the source chat is `Mila::Agents`; there is no separate layer
between them (`Direction/Direction.md` decision 2). What ChatGPT calls artifacts are *what Mila made*. Mila remains a library,
never a runtime or engine.

## 5. The scope: a person's digital life

Carried from the discussion as the map of the territory, *proposed* as scope and not a list of commitments:

| Area | Examples |
|---|---|
| **Work and projects** | Ongoing work, research, plans, goals, things being created |
| **Personal information and knowledge** | Documents, photographs, notes, files, records across devices |
| **Personal organization** | Calendar, commitments, reminders, tasks, what must not be forgotten |
| **Discovery and research** | Finding, investigating, understanding, comparing, deciding |
| **Communication** | Mail, conversations, drafting replies, keeping track of who said what |
| **Activities and actions** | Coordinating and completing things, moving from intention to outcome |

**The person should not have to organize their digital life before Mila can help them navigate it** (*proposed*, from
the discussion). That has a cost: discovering a person's world takes read access beyond today's rule that a chat starts
with no folder and asks when it needs one. How far standing access goes is section 14, question 3.

## 6. Personal Context

The evolving representation of the person's world that lets Mila be personal without being told everything again.
Carried from the discussion. The shape below is *proposed*.

**Mila learns about the person as another person would** (*current thinking*, 2026-12-06): through
exchanges in sessions, at their end or during them, and through scheduled supervisor runs or other processes that read
the workspace's projects; *said* and *inferred* are important markers. Nothing about the person is a fixed form filled in once: the greeting asks what is needed before
anything else, and the rest is learned from chats and project sessions, and by processes that read across the
workspace. Every entry says whether the person **said** it or Mila **inferred** it, and from where. It came from the
greeting's two fixed fields, said to every chat word for word, which steered chats that had nothing to do with them
into a fixed recipe. The context Mila builds is per project (its journal, 1.1) and overall (this
section). The design is `../Apps/Assistant/AssistantPersonRecord.md` (*proposed*).

**Notes, journals and learned context are one thing: Mila's persistent memory** (*current thinking*, 2026-12-06).
A harness starts each session from nothing and redoes what an earlier one found -- reading the
same files, rediscovering the same build, asking the same questions. Mila keeps what was learned -- a project's note
and journal, what it knows of the person, what a run found -- and starts the next session from it, so work done once is
not done again. Whether a session did repeat earlier work is a measure of this, to be taken on the replays. How memories are made from a conversation, revised and brought
back is `../Apps/Assistant/AssistantConversationMemory.md`, for discussion since 2026-12-31.

**Where it lives: the Workspace and each project, each with its `.mila`** (*decided* 2026-12-06): the Workspace and
each project, a container, have a `.mila` folder whose first use is persistent context and memory. The Workspace is
`Documents/Mila`; its `.mila` holds what Mila knows of the person, and each project's folder holds its own `.mila` with
its note, its plan and its journal: `.mila` is the harness's and Mila's own, and the conversations are never in it.
The layout is `../Apps/Assistant/AssistantProjects.md` 10.1; what is a chat and what a project's session is
`../Apps/Assistant/AssistantMasterSession.md` 3.

**An index, not a second copy of someone's life.** Originals stay where they are. Everything Mila derives points back
to its source and can be deleted and rebuilt. This is how Mila never quietly taking ownership of a person's digital
life becomes a property of the design.

**Each record says:**

- what it is, and a pointer to the original;
- which source it came from and when;
- who wrote it, as far as that can be known;
- whether it may direct an action, and whether it may leave the machine (section 8);
- what it was derived from, if it was derived.

**Answers come from sources.** Mila answers from a cited record, not from what a model recalls. ContextProfile measured
why: on the Gemma 4 26B-A4B at 128K, 30 of 35 recall misses were confident wrong values, and thinking did not recover
Gemma 4 12B's misses at that depth (`../Tools/ContextProfile.md`). A misremembered commitment costs more than a poor chat
answer.

**It starts with records that already exist.** Files, past chats, messages and calendar entries come first. A grand
graph of people and relationships does not, because a local model's extraction errors would become stored "facts".
Relationships may later be derived, always pointing at their evidence, and always disposable.

**It is protected.** An index of a person's life is the most sensitive file on their machine. Deleting a source removes
what was derived from it. **Whether it is encrypted at rest is *open*** (2026-12-27; it was a promise of this section
until then): `../Apps/Assistant/AssistantStoreProtection.md` proposes a design, and its release is not set.

**Where it lives is open** (section 14, question 4). `Direction/Direction.md` 6.4 says retrieval stores are an application's
concern. The proposal is that the **labels and their enforcement belong in `Mila::Agents`**, because the gate has to
read them and a developer should be able to build the same thing, while **connectors and the store belong to the app**.

## 7. Understand, Propose, Act

Carried from the discussion, with one change: the levels are set **per source and per kind of action**, not once for
all of Mila (*proposed*).

1. **Understand.** Mila may inspect and reason about what the person has authorized.
2. **Propose.** Mila may suggest changes, plans and actions.
3. **Act.** Mila may carry out what is authorized, with explicit approval where appropriate.

The levels are also the order of the work. A source starts read-only. Acting on it comes last, and only once reading
it has been shown to be safe and useful.

**Mila can discover and suggest. The person remains in control** (*proposed*, consistent with
`../Apps/Assistant/AssistantInterface.md` rule 3, whose question A is still open).

## 8. The central problem: what content may cause

**Running locally does not stop prompt injection.** Once Mila reads mail, anyone in the world can put text in front of
it, beside private data and tools that can act. Local inference removes a cloud provider from the picture. It does not
remove the stranger who wrote the message. This is the hardest problem in the vision, and `../Agents/ToolCalling.md` open
decision 2, *Rules after untrusted content*, becomes its centre.

**Asking about every action does not scale.** It is what protects most calls today, but an assistant that handles mail
cannot ask about everything, and people stop reading prompts they see all day.

**Two separate questions about every piece of content** (*proposed*):

- **May it direct an action?** This is about who wrote it.
- **May it leave the machine?** This is about how private it is.

They differ: a public web page may leave freely and must not direct anything; a stranger's email is both untrusted and
private; the person's typed words direct Mila and may still be private.

| Source | May it direct an action? | May it leave? | Standing |
|---|---|---|---|
| The person's own words, in the conversation | Yes | Only with approval | Proposed |
| The person's actions in the window | Choosing a project decides where Mila works; any other informs, and none is permission | Not applicable | Decided 2026-12-30 (`../Apps/Assistant/AssistantWhatTheModelIsTold.md` 7) |
| The app's own prompts | Yes | Not applicable | Proposed |
| A public web page | No | Its address, only with approval | Proposed |
| A stranger's message | No | Only with approval | Proposed |
| The person's own files | No, to begin with, and the cost is counted before this is final | Only with approval | Decided to start (`../Apps/Assistant/AssistantInterface.md` question E): a file in their folder may have come from anywhere |
| A downloaded document | **Open**, starting from no | Only with approval | Needs discussion |
| Mail from people they know | **Open** | Only with approval | Needs discussion: an account can be compromised |
| What the model wrote after reading any of these | Only if everything it read may | Takes the most privacy of what it read | Proposed |

The last row is the difficult one. Labelling the input is not enough, because a model that has read a hostile message
may carry its influence into everything it writes next. The same applies to a compaction summary, which merges sources
(`../Agents/Compaction.md`).

**Proposed invariants,** each to be made testable:

1. Only the person's words and the app's prompts choose what Mila sets out to do. Other content can inform the work and
   cannot change its course.
2. Nothing from the person's data leaves without approval of that content going to that destination.
3. A label is never lost: not through a tool result, a summary, a derived record or a change of model.
4. Enforcement is in the gate and the grant, in ordinary code. It never depends on the model behaving.
5. Every action can be traced to the request that authorized it and the content that informed it.

**The published idea closest to this** is CaMeL, "Defeating Prompt Injections by Design" (arXiv 2503.18813), which
derives control and data flow from the trusted request so retrieved data cannot change the program's flow, and uses
capabilities to stop private data moving along unauthorized paths. Its abstract reports 77% of AgentDojo tasks solved
with provable security against 84% undefended. Only the abstract has been read, and nothing here has been measured on
Mila. Restrictions of this kind cost usefulness, and how much on local models is unknown. "Design Patterns for Securing
LLM Agents against Prompt Injections" (arXiv 2506.08837) surveys such patterns and their trade-offs (abstract only).

**Where Mila has an advantage** (*proposed*, untested):

- **One path.** `ToolGate` is already the one path a model's call takes to a tool.
- **A reader with no tools.** A second agent could read untrusted content and return constrained results to the agent
  that acts (`Direction/Direction.md` 6.5).
- **Token-level provenance.** A tool result is spliced into the live KV cache, so the agent knows exactly which token
  positions came from which source. A program talking to a remote server does not have that view. With Observability we
  could study how much a stranger's text influenced a tool call. This could only ever be a warning signal. The guarantee
  stays with invariant 4.

## 9. What the Assistant asks of the stack

*Proposed.* Each is a requirement coming down the stack (section 2), and each needs its own design.

| Need | Why | Level | Today |
|---|---|---|---|
| Source labels through the agent loop | Section 8 | `Mila::Agents` | None |
| Rules after untrusted content | Section 8 | `Mila::Agents` | `../Agents/ToolCalling.md` open decision 2 |
| Labels that survive compaction | A summary merges sources | `Mila::Agents` | `../Agents/Compaction.md` has no such concept |
| Saved sessions | Resume with no prefill | `Mila::Agents`, models | Built within one run of the program (`../Apps/Assistant/AssistantMasterSession.md` 8). Across launches is `Direction/Direction.md` 6.4, after v0.21.0 |
| Several streams over one model | Background work yields the moment the person types | Models, `Mila::Agents` | Conversations take turns, the person's first (`../Apps/Assistant/AssistantMasterSession.md` 8.3). Decoding them together is `DynamicDeployment.md` 8, not built |
| Two agents on one machine | A tool-less reader beside the agent that acts | Deployment, `Mila::Agents` | `DynamicDeployment.md` 14, a direction; Qwen 4's batch is measured, nothing else built |
| Tasks that outlive one response | Multi-step work with a trace | `Mila::Agents` | `../Agents/AgentTasks.md`, agreed, no code |
| Work while the window is closed | Keeping up with a person's world | App, library | Undecided, and in no release (`../Apps/Assistant/AssistantInterface.md` 12) |
| Retrieval, and an embedding model if measurement calls for one | Finding things in Personal Context | Library, built and understood like everything else | No design |
| Connectors | Mail, calendars and other sources, equal on all three platforms | App, and `Mila::Agents`' MCP client | A project's own files, built on Windows; a device plugged in and MCP servers are v0.21.0's; mail and calendars later (`../Apps/Assistant/AssistantProjectApps.md` 6) |
| Sign-in tokens the model cannot reach | Connectors hold a person's most valuable secrets | App, operating system | Later (`../Agents/ToolCalling.md` section 6) |
| Encryption at rest | Section 6, where whether it is wanted is open | App, operating system | A design proposed, nothing built (`../Apps/Assistant/AssistantStoreProtection.md`) |
| Confinement of the session itself | A defect in the grant should not reach everything the person can | App, operating system | Filed in `../../Issues/Future.md` |

### 9.1 The intelligence Mila can use (2026-11-26)

**Current thinking:** Mila understands that more than one intelligence may be available to it: a frontier model
through an API could be, and a machine with several devices could run several models. The steps below are
tentatively in v0.21.0, the first work to drain.

**Proposed (2026-11-26):**

- **The harness keeps a list of what it can use.** Each entry says where it runs (a device here, or a service over the
  network), what it was measured to do (the `agentic` mark, the context the planner gives it here), what it costs
  (memory, time, money) and whether using it sends anything off the computer. Today the session knows one model; the
  planner already prices what fits on each device, so most of the list is measured already.
- **Which intelligence does which job is decided by measurement, never by a model's name** (as suitability is).
- **A frontier model is a tool the harness offers, never a model swap.** The local model stays in charge, writes the
  question and hands it out through the gate as any outward action: the person sees exactly what would be sent and
  approves each send (section 3, *that specific thing*), it is off by default, its key is in the credential store as
  the search key is, its spend is shown, and its reply is content from outside (section 8). It is proposed by the
  person ("ask a frontier model"), or by the app when the local model is stuck -- a failed check, a spent budget --
  never on the model's own judgement that it is out of its depth. The cost to watch is the product: the local promise
  is what Mila is, and a path that leaks by design has to stay visibly exceptional.
- **Several models at once** where the machine has room: one larger model split across cards
  (`../Deployment/LayerSplit.md`), or a second model resident beside the agent for background work -- titles, summaries,
  compaction, project notes -- and later a worker or a specialist (section 9's *Two agents on one machine*). It is an
  extra for larger machines, never something Mila depends on: the 16 GB reference card spends its memory on the
  agent's context. On a Mac the memory is one pool, not separate devices, so the design is in memory budgets, not
  device counts, and the three platforms have the same feature.

**The small first steps** (tentatively v0.21.0, each in `../../BACKLOG.md` under *The Desktop Agent*):

1. **This section.** *Done 2026-11-26.*
2. **The list, shown:** Settings says what Mila has to work with on this computer -- each device, each model that
   runs here and what it is measured to do, and what the network offers -- read from the planner and the model
   metadata.
3. **A second model for background work** on a second device or within a larger memory budget, the first piece that
   can be measured: what it does, and what it costs the agent beside it.
4. **A frontier model as an explicit, off-by-default request,** under the rules above.

### 9.2 A work loop, with chats as experiments (2026-11-28)

**Current thinking:** a work loop of the person (optional) and agents that use Mila, where chats are more like
experiments. It came with a project's chats becoming
a time series, each chat a session that ends and leaves what it found (`../Apps/Assistant/AssistantProjects.md` sections 7 and
8).

**Proposed (2026-11-28):**

- **A chat is one experiment:** a question or a goal at its start, what was tried, and what came of it at its end,
  in the summary the end of every chat already writes. The next chat starts from the last one's result, by the person
  or by an agent.
- **The person is optional in the loop, never in the rules.** With nobody there, nothing that would be asked is
  done: it is held for the person, as `AssistantInterface.md` 5.6 and section 3 here hold an outward action until
  someone approves that specific thing, and the loop goes on with what it may do. So a loop left running is bounded by
  the same code as a chat.
- **Agents use Mila** as a program does: through `Mila::Agents`, one agent per experiment, several only where the
  machine has room (section 9.1).
- **The record comes first.** The timeline, the history and the end-of-chat summaries are the parts in v0.21.0
  (`AssistantProjects.md`); a long session the person starts and can leave is
  `AssistantMasterSession.md` 4.4's; work with the window closed is undecided.

**Open:** how an experiment's result is judged -- by the person, by a check the experiment names at its start (a test
passing, a build), or by the model -- and how far the loop may run before the person sees it.

### 9.3 A supervisor over the workspace (2026-11-30)

**Current thinking:** a supervisor model over the workspace routinely looks at every task, project and piece of
long-lived work, on periodic scheduled runs; when a model gets stuck or fails, it turns to the person or to a frontier
model to get it unstuck. It came from a run that showed the need: Qwen 3.8 27B building a Hello World project with C++ 23 modules
ran out of context mid-recovery at 18,432 tokens, and, run again with another build, said it had written files that
the record shows it never wrote. The aim behind it is iterative project learning: even in failure, Mila assesses and
tries again. Since then its role is set beside the master's in `DynamicDeployment.md` 13, with which model fills it open,
and it is designed after the master and its workers (`../Apps/Assistant/AssistantMasterSession.md` 6).

This is who notices. Section 9.1 has a frontier model used "by the app when the local model is stuck", and 9.2 has work
running as experiments, but neither says what finds work that has stopped. *Since 2026-12-09* (1.2, *proposed*): the
supervisor is the Workspace node's own agent, the root of the workspace's nodes.

**Proposed (2026-11-30):**

- **Stuck is a signal the app sees, never a model's opinion of itself** (9.1's rule). The first signals need no model:
  a reply that ended at the end of its context or at its round limit; the same command failing twice with the same
  error; a plan step with no progress across chats; and a reply that contradicts the record, such as files said to be
  written with no write in the chat's calls.
- **The supervisor reads journals, not transcripts** (1.1): the plan and how far each run came, each command and how
  it ended, findings and open questions (`../Apps/Assistant/AssistantProjects.md` 7.3). That is a short context a local model reads well,
  so the record comes first, as 9.2 says.
- **On the 16 GB reference card it is the agent's model in another role, at another time:** between turns, or while
  the person is away, never resident beside the agent there (9.1, *Several models at once*). A machine with room may
  give it a model of its own.
- **Periodic runs on a schedule** go over the whole workspace: every project, task and piece of long-lived work, each
  read from its record, and each finding a line the person sees in the Workspace's *Waiting on you*. Each platform's
  mechanism is named here before the design is: while Mila Assistant runs, its own timer; with it closed, the
  operating system's scheduler (Task Scheduler on Windows, a launchd agent on macOS, a systemd user timer on Linux),
  from recall and not yet read.
- **Getting work unstuck climbs the ladder in 1.1** (*current thinking*): reflection, peer review by
  another local model, a question to the person, expert review by a frontier model under section 3's rules. The
  supervisor drafts the question either way, from the evidence and not from the attempt's conclusion: run 4 asked the
  person to choose between three ways on, all resting on a wrong diagnosis, where "CMake chose NMake Makefiles and `cl`
  rejects `export module` with C3378: how does this computer build C++ modules?" takes one line to answer.
- **A wrong conclusion must not become the project's state.** Run 4 left the note "no compiler here can compile C++
  modules", false on a computer that builds Mila's modules daily; it waited for the person only because the chat had
  read command output. The journal keeps the app's facts apart from the model's conclusions (1.1), and a review reads
  both.
- **With nobody there, nothing that would be asked is done** (9.2): a scheduled run is held by the same gate as a chat,
  and leaves what it would ask waiting for the person.
- **What it costs:** GPU time beside the person's own chats, which a schedule must yield to; a wrong diagnosis is noise
  in the person's list; and the frontier path stays visibly exceptional.

**The small first steps** (none yet placed in a release):

1. The mechanical stuck checks, feeding *Waiting on you*. No model.
2. The records they and the supervisor read: commands and their endings, a run's stopping point, findings
   (`AssistantProjects.md` 7.3).
3. A reflection or a peer review written when a run stops short, and a next attempt that starts from the record.
   *Measured first, 2026-12-01 (1.1, First evidence).*
4. The supervisor's review in the person's session, then scheduled runs, then the frontier path (9.1, step 4).

**Open:** which of these enter v0.21.0; how often a scheduled run goes and what it may do unattended; and whether a
supervisor's question and a frontier send share one approval.

## 10. Where Mila stands today

Read in the tree at `0.21.0-dev+153`. What can leave the machine was inventoried on 2026-11-18
(`../Notebooks/MilaVisionEvidence.md` section 4); the session was read and not run, and the window was measured on
Windows only.

| Fact | Against the vision |
|---|---|
| Models run locally, and a chat needs no project | In place |
| The gate is the one path to a tool, and each question shows every argument (`../Agents/ToolCalling.md` 3.3) | In place, and the base for section 8 |
| Tool network connections go through the grant's checked transport, to public addresses only | A place to hold the promise; it checks the address, not what is being sent |
| Only `update_step` runs by rule, and other calls that can run are asked about | Protects today, does not scale |
| The person can answer *allow for this conversation* for every tool except `run_command` and `request_folder` (`Assistant.SessionProcess.ixx`, `askAboutCall`) | Conflicted with "that specific thing" for `read_web_page` and `web_search`, which are asked every time now |
| `web_search` can be allowed for a conversation, though `../Apps/Assistant/MilaAssistant.md` 3.7 and `../Apps/Assistant/AssistantInterface.md` 5.5 say every search is asked | **Fixed since:** a call that reaches the network is asked every time |
| A link the model wrote opens on one click, with its address visible only on hover | **The most serious gap found:** private text could leave in the address |
| A folder given to a chat can be read and changed at once (`Assistant.SessionProcess.ixx`, `grantChat`) | Short of a source starting read-only (section 7) |
| An approved page read may follow redirects to hosts not shown, and may use `http` | Short of "that specific thing" |
| Listing published models contacts HuggingFace unasked, with any HuggingFace token found on the computer | No conversation data, but unapproved and tied to the person's account |
| The window performs proxy discovery, though its page uses no network | Measured on Windows; no URL request was made |
| A command with the network can send anything to any public address | Its approval cannot show what will be sent. How it is closed is designed, and not built: `../Apps/Assistant/AssistantWhatTheModelIsTold.md` 9 |
| The web search key is plain text in `search.json` until the credential store holds it (`../Apps/Assistant/MilaAssistant.md` 3.7) | Must move |
| Conversations are one JSON file each, and `Apps/Assistant` has no encryption code | Whether this changes is open (section 6) |
| `mila-session` is confined by nothing at the operating system's level | Filed; matters more as Mila holds more |
| Nothing outlives a conversation but the conversation | Personal Context does not exist yet |
| One conversation runs at a time, and no work runs with the window closed | Foundations are missing |

**Changed since, by `../Apps/Assistant/AssistantInterface.md` phase T1 (2026-11-18, `0.21.0-dev+155`):** tools that use the
network are asked every time; a link shows its whole address before it opens; a page read does not follow a redirect to
another site or from `https` to `http`; the publisher is contacted only on the person's press and with no token; the
window does no proxy discovery (measured on Windows); a chat's folder starts read-only. What was sent is listed in
Activity. Commands with the network and encryption at rest stand as the table says.

**Changed since, by phase T2 (2026-11-19, `0.21.0-dev+156`):** a chat that has read a page, search results, a file or
a command's output is marked, in `Mila::Agents`, and from then on every call that writes, sends or runs is asked, with
what the chat read shown in the question; the mark is stored with the chat. The search key is in the operating system's
credential store on Windows, macOS and Linux. Encryption at rest is undecided (section 6).

**Changed since, by 2026-12-27:** the person has one conversation with Mila in place of many chats, and models take turns
on a device by a saved state (`../Apps/Assistant/AssistantMasterSession.md`, phases 1 and 2); Mila keeps what it learns
of the person (`../Apps/Assistant/AssistantPersonRecord.md`, phase 1) and a project's notes and plan, so more outlives a
conversation than the conversation. Each spec says on which platforms its part is built.

## 11. Small engineering steps

**Decided:** small engineering steps get there, each discussed and specified as we go.

The order below is *proposed*. Each step is small enough to finish, useful alone, and leaves something measured or
tested. Any change to `Lib/Src` or `Apps/` needs agreement first (`CLAUDE.md`), and every feature step lands on Windows, macOS
and Linux, with Linux's window stated as unverified because WSL cannot run it (`CLAUDE.md`).

| # | Step | Level | Done when |
|---|---|---|---|
| 1 | **Inventory of everything that can leave the machine.** *Done 2026-11-18:* `../Notebooks/MilaVisionEvidence.md` section 4; its gaps are filed | Read-only | A table in the notebook gives, for each path, what goes out, where, and who approves it; each gap is filed |
| 2 | **Close what needs no new design:** every search asked, as the specs already say; the publisher contacted only when the person asks, with no token unless a gated model needs one; no proxy discovery in a window that uses no network | App, library | Each has a test or a network log that fails before and passes after |
| 3 | **Approve each outward action specifically:** no *for this conversation* on one, the question shows what leaves and where, a link shows its address before it opens, and redirects and `http` are decided | `Mila::Agents`, app | Tests on the gate and the page; checked in the window |
| 4 | **Test the local promise:** no approval, no accepted connection, through a scripted transport | `Mila::Agents`, tests | A conformance test that fails with the check removed |
| 5 | **Protect what is at rest:** the search key in the credential store (*done*). Encrypting conversations is open (section 6) | App, spec | Key moved on all three platforms |
| 6 | **Discuss and specify what content may direct:** section 8's table, invariants and `../Agents/ToolCalling.md` open decision 2 | Spec | Decisions recorded |
| 7 | **Labels on what enters a conversation,** starting with tool results, kept through storage and compaction | `Mila::Agents` | A label survives each path, by test |
| 8 | **Carry source records in the project store** when `../Apps/Assistant/AssistantInterface.md` phase 4 builds it | App | The phase 4 schema holds them |
| 9 | **Read-only "find it" over past chats and a chosen folder:** "find the invoice from six months ago" | Spec, library, app | Measured: found, cited correctly, and honest when not found |
| 10 | **Saved sessions and several streams,** so work can continue beside the person | Library | Their own specs' gates |
| 11 | **Calendar read-only, then mail read-only** | App | Section 8's rules hold, by test, against hostile content |
| 12 | **Propose, and last Act,** per source | App | Each source's own approval and undo |

**How the Assistant's phases follow this order** (*proposed*, 2026-11-18). `../Apps/Assistant/AssistantInterface.md` section 12
places its phases against these steps: its T1 is steps 2 to 4, T2 is steps 5 and 7, phase 4 is step 8, phase 5 is step 9
and phase 11 is step 10. Its sections 5.6 and 5.7 and `../Apps/Assistant/AssistantOnboarding.md` 4.2 detail steps 2, 3, 6 and 7, and
their recommendations were taken on 2026-11-18.

## 12. How this governs the work

**Decided: everything we do from now on builds towards this.**

**Decided 2026-12-30: honesty is how we build Mila too** (3.2). What we say of Mila, in a spec, a test's report, a model card or a release, is held
to the same four parts: only what happened, what is not known or not checked said as plainly, and where each figure came from.

*Proposed as what that means in practice:*

- **A piece of work names what it advances:** a part of this vision, or the foundation it depends on. Library work
  counts fully. Family parity, deployment, quantization, backends and kernels are what make a capable local model
  possible on a person's own machine.
- **A change must not move away from the vision silently.** One that conflicts with it stops and is raised, under
  `CLAUDE.md` *Stop and fix before working around*.
- **New designs say how they serve it,** and a spec that disagrees with this one is corrected or this one is.
- **Vocabulary follows it:** Mila Assistant is the product, not "the showcase".
- **Decisions move here.** When an open or proposed item is settled, its standing changes here in the same change, and
  the design that owns the area carries it (`../README.md` rule 1).

### 12.1 The five words are true, or we say where they are not

**Decided 2026-12-28, and *honest* added 2026-12-30.** Mila is *local*, *private*, *safe*, *secure* and *honest*, and saying so is not enough. **v0.21.0 ships only when each
of the five is true of what it ships, or our public words say plainly where it is not.** Section 3 says what each word promises.

**Honest is earned.** It is shown by what Mila does and by what we publish of it, never claimed ahead of that. What code can hold has to pass a test; what a
model's own words get wrong is measured, and published with its figures (3.2).

- **Every session takes the component it is working on** and asks what could make each of the five words false there.
- **What it finds goes in that component's spec,** with the test that shows each word holds. A word with no test is reported as
  *not shown*, however sure the design looks.
- **A gap is fixed in that session, or filed in `Issues/Untriaged.md` with the word it breaks,** and triage decides from there. It is
  never left only in a conversation. **No untriaged gap against the five words may be left when v0.21.0 ships.**
- **Each session's final report says where the five words stand** for that component.

*Shown* means a test ran and passed. The first component held to this is what a message carries: `../Agents/Messages.md` 9.

**Known at the start, each filed:** the inference server accepts connections from the whole network by default and checks no key;
no test drives a whole turn to show that nothing leaves without approval; what Mila's Windows build of MXC sends has not been
traced; nothing confines `mila-session`; what Mila remembers about a person can be planted by what it reads, and outlives the
chat it came from. **Nothing Mila keeps is encrypted.** Whether it will be is open (section 6), and until then *private* is said
with that beside it.

**Where the public words must say what is not there:** Mila opens a picture only inside a container (`../Agents/Messages.md` 4.4). **On Windows
older than its container supports there are no pictures,** and no commands: Windows 10, Windows 11 before 24H2, and a later one without its
updates (`../Agents/ContainedPrograms.md` 4.10). On Linux both need bubblewrap installed.

**Releases.** What v0.21.0 takes of this vision is `ROADMAP.md`'s, under *The Desktop Agent*: one conversation with
Mila, projects with their history, and project apps with their connectors. The steps of section 11 not named there are
unplaced.

## 13. Risks

- **One developer, two equally important halves.** `Direction/Direction.md` section 7 already warns that the top of the stack
  draws the attention. Section 2's rule 2 is the guard.
- **The scope is vast.** Six areas of a person's life could absorb any amount of work. The per-source ladder and small
  steps are the bound.
- **The audience widens.** Ordinary people are not people who fight a toolchain or own a 16 GB card by choice. Hardware
  requirements, installation and the end-user prose rules matter more.
- **Safety may cost usefulness,** by an amount not yet known on local models.
- **A wrong claim is worse here.** A product whose identity is trust is damaged most by a promise it does not keep, so
  public language stays behind what tests show (`Direction/Direction.md` section 2's truthful-today rule).
- **Model reliability.** A local model's errors at depth are measured facts (`../Tools/ContextProfile.md`), and they constrain
  what can be left unsupervised.

## 14. Open decisions

1. **The final form of the local promise.** Section 3 is current thinking.
2. **What content may direct:** how Mila treats downloaded documents and mail from known people (section 8). The person's own files start
   as content that may not direct Mila (`../Apps/Assistant/AssistantInterface.md` 5.6, question E, decided 2026-11-18).
3. **Standing access:** how much may Mila read without being asked each time, beyond a folder the person named? A named
   folder starts read-only and is listed where it can be removed (`../Apps/Assistant/AssistantInterface.md` 4.12, question G,
   decided 2026-11-18).
4. **The boundary.** *Decided:* labels and enforcement go in `Mila::Agents`, the store and connectors
   in the app (`../Apps/Assistant/AssistantInterface.md` question F). `Direction/Direction.md` 6.4's line on retrieval stores stands, and
   this is added beside it.
5. **How Mila files and organizes on its own.** *Decided for projects:*
   `../Apps/Assistant/AssistantInterface.md` questions A and H.
6. **The words:** is *Your Workspace* too small a name for a person's digital world, and how is the product described
   publicly? ChatGPT's "personal intelligence environment" and "an intelligence layer between a person and their digital
   life" are candidates only.
7. **The audience statement** in the public message, once something ships that makes it true.
8. **A frontier model** as an opt-in resource: whether, when, and how it is presented under the local promise.
   *Current thinking and a proposal since 2026-11-26: section 9.1.*
9. **What enters v0.21.0.** *Settled by `ROADMAP.md`* (section 12, *Releases*). The rest of section 11 is still to be
   placed.
10. **One shape for all lasting work** (2026-12-01): whether every problem intelligence, human or AI, can solve fits
    one generic project container. Recommended: yes for work that outlives a reply, with the kind of
    check as what differs. A check a machine can run (a build passes) lets the ladder go on with nobody there; a check
    that is the person's judgement (a letter, a plan) goes only as far as a draft; a standing goal (keeping up with mail)
    has no done, only a recurring check; and acting in the world is held at the approval whatever the project. A
    question answered in a reply needs no container (section 1). *Since 2026-12-09* (1.2): a node that goes on, such
    as Health, is the same node as one that ends, holding no check that says it is done.
11. **The workspace's nodes** (1.2, 2026-12-09): exactly what is fixed in a node and what it holds as content; how a
    node above reads the nodes it holds; whether search over the workspace, the knowledge service or a node's own
    structure comes first; and how the projects built today, a folder with its `.mila` in `Documents/Mila`, become the
    first nodes. *Taken up 2026-12-09:* `../Apps/Assistant/AssistantWorkspaceNodes.md`
    designs it, its journal and tree built first.
12. **Whether *honest* joins the words v0.21.0 is held to.** *Decided 2026-12-30:* it does (12.1).

## 15. Relationship to other specs

- `Direction/Direction.md` -- the library's trait, layering and release arc. Its 1.3 now points here for the product.
- `../Apps/Assistant/AssistantMasterSession.md` -- the one conversation, project sessions and workers. The newest of the
  Assistant's designs that is decided, it decides where an older one disagrees.
- `../Apps/Assistant/AssistantConversationMemory.md` -- how Mila's memory is made from the conversation (3.3), for discussion.
- `DynamicDeployment.md` -- many agents on the devices a machine has, and the supervisor's place among them.
- `../Apps/Assistant/AssistantProjects.md`, `../Apps/Assistant/AssistantProjectApps.md` -- the project, its history and its app.
- `../Apps/Assistant/AssistantInterface.md`, `../Apps/Assistant/AssistantOnboarding.md`, `../Apps/Assistant/MilaAssistant.md` -- how today's Assistant works.
  Their designs are the first stage of this vision. The first two hold their unbuilt work to it (round 3 and round 4).
- `../Agents/ToolCalling.md` -- the gate and grant that section 8 builds on.
- `../Agents/AgentTasks.md`, `../Agents/Compaction.md` -- long work and the labels it must keep.
- `../Agents/ContainedPrograms.md` -- programs held to their grant.
- `../Tools/ContextProfile.md`, `../Deployment/ModelSelection.md` -- what a model can be relied on for.
- `../Notebooks/MilaVisionEvidence.md` -- the evidence read for it. It is cited for evidence and never as the
  authority.
