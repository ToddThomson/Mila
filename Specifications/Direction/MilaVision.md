# The Mila Vision

**Role:** Direction. **Written:** 2026-11-18, against `0.21.0-dev+153`, from a discussion between Todd and Claude that
began with a design chat Todd had with ChatGPT. The whole discussion, word for word, and the evidence read for it are
in [`../Notebooks/MilaVisionDiscussion.md`](../Notebooks/MilaVisionDiscussion.md).

**This is where Mila is going. Everything we do from now on builds towards it** (Todd, 2026-11-18). We get there by
small engineering steps, each discussed and specified (section 11).

Every statement here carries one of four standings, because a vision that blurs them turns a suggestion into a
commitment:

| Standing | Meaning |
|---|---|
| **Decided** | Todd said so. Changing it is Todd's. |
| **Current thinking** | Todd agreed with it as where things stand today. Design on it, and expect it may move. |
| **Proposed** | Claude's recommendation. Nothing rests on it until Todd takes it up. |
| **Open** | A question that needs discussion. |

Text from ChatGPT is input under advisement. It appears here only where Todd took it up, or as a proposal or question
marked as such.

---

## 1. The vision

**Decided (Todd, 2026-11-18).**

**Mila Assistant is the top-level product:** "a safe, secure, private and most importantly a local personal assistant.
It helps you navigate your digital life."

**The Mila library is equally important:** "the underlying Mila Library, the LLM tech stack/platform underpins it all
and is equally important."

**The two are one project built in one direction:** "The idea has always been to build and understand the tech from
bottom to top and then use it with a general purpose meta app."

Workspace projects are "a good component", and not the whole scope. Someone may ask Mila to find an invoice from six
months ago, plan a holiday, explain a document, research a subject, organize photographs, remember a commitment,
develop software or sort out an administrative problem. These are all natural requests to the same intelligence, and
most of them should never have to become a project.

### 1.1 The goal as it looks today (2026-12-01)

**Current thinking (Todd, 2026-12-01):** "We want to find a simple, universal process (which can be improved upon over
time by Mila itself) that can solve problems over time. Then the over time part can be improved upon." The goal "will
be an evolving / moving target for a while", so this section is rewritten as it moves, each version dated, and the
earlier ones are in the history. It came from reading a stopped run (9.3), and from Todd's question beside it: "Can all
problems solvable by intelligence [human or AI] be contained in a generic project container?"

**The picture, as it stands** (*current thinking* where Todd's words are quoted, *proposed* elsewhere):

- **A person brings Mila anything,** and most of it ends in a reply (section 1). What outlives one reply is **lasting
  work**, and lasting work is held in one shape, whatever it is about: a goal; a check that says when it is done; a
  place to work in, a folder or none; and its journal (*proposed*). Whether every problem fits that shape is open
  (section 14, question 10).
- **The project's record is its Journal, writeable by all intelligences** (*decided*, Todd, 2026-12-01: "The
  project's record will be a 'Journal'. Writeable by all intelligences"). The app, the model doing the work, a peer, the
  person, an expert and the supervisor all write to it, and every entry says who wrote it and what it rests on
  (*proposed*). Entries the app writes from what it saw are facts: the commands and how each ended, the files written,
  the plan's progress. Entries a model writes are beliefs, each with its evidence, until something checks them (9.3 has
  the run that showed why). The person's entries carry the person's authority, and an expert's are content from outside
  (9.1, section 8): they inform the work and do not direct it. `../Apps/AssistantProjects.md` 7.3's classes are the
  journal's kinds of entry, and its timeline (section 8) is a view of the journal.
- **The journal is kept whole; what a reader is given is a view of it** (*current thinking*, Todd, 2026-12-01, asking
  how big a journal should be: "if we keep its History nothing is ever lost. But there is likely a size limit (just like
  the context window)"). The journal is append-only, kept in the project's history and never trimmed; a long output is
  stored beside it and referred to. The limit is on the view, built for its reader's context and job, as the planner
  prices a context for a device. By arithmetic, run 4's record alone was about 9,000 tokens under one fixed rule, so ten
  such attempts would outgrow a 64K window; a view is layered (*proposed*):
  1. **Where it stands,** always given and kept small: the goal and its check, status, open questions, accepted
     findings, and the last attempt's summary and review. Each line points at the entries it came from; this layer is
     rewritten, the entries never are, and a model's change to it from an exposed chat waits for the person
     (`../Apps/AssistantProjects.md` 7.2).
  2. **The latest attempt or two in detail,** since detail is where a cause hides: run 4's was the first line of its
     configure output.
  3. **Everything older on request,** through a tool that reads the journal by time, author or search. That is what
     makes "nothing is ever lost" useful.

  The app condenses facts without a model (a command, its exit code, its first error lines). A belief shown wrong is
  marked refuted and kept, so no attempt repeats it. Condensing across attempts is compaction across chats
  (`../Apps/AssistantProjects.md` 7.1), and the labels of who wrote an entry and whether it is fact or belief survive
  it (section 9, *Labels that survive compaction*). Readers differ: a reviewer is given layers 1 and 2, the supervisor
  a line or two per journal. How small layer 2 can be before a review stops finding the cause is measured before any
  budget is set.
- **Work is done in attempts, and every attempt writes to the journal** (*current thinking*, Todd: "We need a way for
  the project state to be updated for a next try whether initiated by the user or automatically"). A project's
  conversations are **sessions**, and one in no project is a **chat** (*decided*, Todd, 2026-12-01: "Let's go with
  chats and project sessions"); a session writes to the journal and a chat does not. A session working towards the
  goal is one attempt (9.2); the supervisor's work with nobody there is a session too.
- **An attempt that stops short climbs a ladder of help,** each rung reading the journal, not the transcript, and
  writing what it found back to it (*current thinking*, Todd: "I really like the 1..4 process"):
  1. **Reflection:** the model that tried reads the journal afresh and writes what to try next.
  2. **Peer review:** another local model reads the journal. Todd: "I quite like 2. Peer level review."
  3. **The person:** one precise question, built from the evidence. Todd: "The human in the loop. This can be an
     optimization on time and tokens. The user provides a quick answer and gets the model back on track instantly."
  4. **Expert review:** a frontier model through its API, the send seen and approved (section 3, 9.1). Todd: "Can
     escalate to expert level review (frontier model API)."
- **Effort is chosen per role, and Mila may change it as the work goes** (*current thinking*, Todd, 2026-12-01: "The
  Mila harness philosophy is to work with intelligences. The lever is there with the reasoning level ... We do own the
  model stack and could make reasoning adjustments on the fly"). It came from watching Qwen 3.8 at its default, xhigh,
  think 33,000 tokens before its first call in the retry, and spend 83% of run 4's output thinking. *Proposed:* doing
  the work (writing a file, running a build, marking a step) at a low level; reflecting and reviewing, one round each
  over a short journal view, at the highest; and a stuck attempt raising the level before the ladder calls a peer.
  The levels are the model's own, as its template lists them (no layer invents one, `../ModelHandle.md`); a budget the sampler holds a round's thinking to, which owning the stack allows, is a new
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

**First evidence** (2026-12-01, `D:\Claude\reflection`, Claude's machine): run 4's record, built by a fixed rule, and a
prompt that names no cause, given to two models at their defaults. Gemma 4 26B-A4B, reviewing as a peer, named a real
cause in 5 of 5 runs at about 50 seconds each; Qwen 3.8 27B fp4-cb3, reflecting on its own attempt, listed one but
ranked it after more of what had already failed, in 465 seconds (one run). Small samples; whether an attempt started
from a review then finishes is the next measurement.

### 1.2 The Workspace: intelligent nodes, fixed rules, free structure (2026-12-09)

**Current thinking (Todd, 2026-12-09):** "The Workspace is the root node. A "project" is an intelligent node. Each
project is a container with general information, knowledge, connectors to datasources, etc." And: "I don't want
constraining structure ... From an engineering/implementation view we need some structure but the vision should be
structure that is free to change based on the structure itself." On how we get there: "This is fairly "grand" in scope
and will require iterative design and implementation ... we will adjust course ( pretty much how we want the mila
system to work )."

It came from a discussion of the workspace as a tree of projects, each with intelligence of its own, the Workspace
being the collective; a ChatGPT session Todd brought to it was read as input under advisement, and what is taken from
it below is marked *proposed*. Its example: a Health node holding Running, Sleep and Nutrition, each with its own
knowledge, conversations and sources, and Health understanding what none of them sees alone.

**The picture, as it stands** (*current thinking* where Todd's words are quoted, *proposed* elsewhere):

- **The Workspace is the root node, and every project is a node beneath it.** A node is a container with what it knows,
  its conversations, its sources and the connectors that reach them, and the intelligence that works on them. Nodes
  hold nodes. **The chats are nodes too** (*decided*, Todd, later the same day): "the workspace is a graph of projects
  AND non-project chats ( only a chat that lives in a project is a session ( chat session )", and "Everything in the
  workspace should be avail to a chat." Then: "Knowledge, applied intelligence is stored in every node. Each node
  should be able to search every other node."
- **The rules are fixed; the structure is free** (Todd's words above; the line between the two *proposed*). The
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
  journal records it, and it can be undone. This is `../Apps/AssistantProjects.md` 6, the structure worked on together,
  taken from one folder to the whole workspace. A structure that changes itself can drift until the person no longer
  recognises it, so nothing about the structure changes unseen.
- **The tree is a record, not the folders** (*proposed*): each node's record names the node that holds it, and its
  folder stays where it is. A tree read from nested folders would move the person's files at every reorganisation, and
  could not hold a project on a folder the person chose elsewhere (`../Apps/AssistantProjects.md` 2.1, 10.1). Section
  6's "originals stay where they are" holds for the structure too.
- **The nodes form a tree; what they know relates as a graph, by evidence only** (*proposed*, from the ChatGPT
  session). Running's data bears on Sleep, and Nutrition on both, without making one the parent of another. Every link
  points at what showed it and can be deleted, so section 6's caution about a graph of a local model's extractions, and
  `../Apps/AssistantInterface.md` 9's held-back links, still hold.
- **What passes between nodes** (*proposed*): **up**, a node's *where it stands* (1.1, layer 1) is what the node above
  reads; **down**, accepted lessons and what Mila knows of the person; **across**, what a node retrieves when it asks,
  by search, never pushed into its context. A node that has read from outside carries that label into whatever it
  passes on: one that read a web page cannot steer its neighbours through a summary (section 8).
- **Search is the way into the whole** (*proposed*): over one node, a node and everything it holds, or the workspace,
  available in every session wherever the person is, and answering from cited records (section 6), with what was
  measured kept apart from what is supposed. Searching by words needs nothing new; searching by meaning needs an
  embedding model the library does not run today, which is library work (section 2, rule 1).
- **The knowledge underneath is a service, not a model** (*proposed*): indexing, scopes, links, provenance and labels
  are deterministic, and the models interpret, reason and write. It sits on section 14 question 4's line: labels and
  their enforcement in `Mila::Agents`, the store and connectors in the app.
- **The root's intelligence is the supervisor** (*proposed*): 9.3's supervisor is the Workspace node's own agent, and
  a node above others reads its nodes as the supervisor reads journals. On the 16 GB reference card one model takes each
  node's part in turn (9.1), so the collective is shared time, not agents running side by side; a machine with room may
  do more.
- **A project has an app of its own, and the Workspace is where they live** (*current thinking*, Todd, 2026-12-11):
  "a project app is your local, private, secure app tailored to you. Brought to you by Mila. Your workspace is your
  iPad. In essence this is a new operating system centered around you, for you. All local, private secure." Then:
  "The workspace is the user's own. Semantic and structured search for the human user and Mila agents are allowed at
  any level", and what sets such an app apart from an old-style one: "the mila app input is conversational ( perhaps
  there are could be some static nav/function)". Mila writes each app for the person and changes it as they talk;
  connectors bring the project its data. The design is
  `../Apps/AssistantProjectApps.md`, project nodes first, the Workspace's own later.
- **How we get there** (Todd, above): iteratively, learning along the way and changing course, as Mila itself is meant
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
the decision that there are no activity cards (`../Apps/AssistantInterface.md` section 1).

Three rules hold the halves together:

1. **An app adds no capability to the library; it exposes what the library has** (`CLAUDE.md`; `../Direction.md` 3.3).
   This stays in force and matters more now. An app's own tools and connectors remain its concern
   (`../ToolCalling.md` section 5).
2. **What the Assistant gains in the library is usable from a developer's own program,** and a test or sample shows
   it (*proposed*).
3. **The library keeps its own test.** `../Direction.md` section 1's question, whether a release lets a developer
   harness intelligence more directly, stays the library's. The Assistant adds a second test, it does not replace that
   one.

## 3. The promises

Each word in the vision has to mean something that can be checked. A promise nobody can test is marketing.

| Word | What it promises | Standing |
|---|---|---|
| **Local** | **Your data is read, indexed and reasoned over only on your machine, and nothing leaves it unless you approve that specific thing.** | Current thinking (Todd, 2026-11-18) |
| **Private** | What Mila holds about you is yours: you can see it, trace it and delete it, and it is protected at rest. | Proposed |
| **Secure** | Content Mila reads cannot make it act against you, and each action runs under what you allowed. | Proposed |
| **Safe** | Mila does not quietly take over. It understands, proposes and acts at levels you control, and what it did can be seen and, where possible, undone. | Proposed |
| **Personal** | Mila knows your context, so you do not have to explain your life again each time, and it can show where what it knows came from. | Proposed |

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
person's data is accepted. Tool connections already pass through the grant's own transport (`../ToolCalling.md` decision
3), so that is where it can be held. Connections the app makes outside the tools need the same check.

## 4. Two perspectives, one Mila

**Current thinking (Todd, 2026-11-18):** the activity view is "quite a nice way of pairing human and digital
intelligence", and the digital-world view "gives a [more] structured approach to the engineering on the LLM tech stack
/ platform".

- **The person works through intent and activities.** They say what they want. They do not first decide whether it is
  a chat, a project, research or a document.
- **The engineering works over a structured representation of the person's digital world:** sources, records, people,
  events, what was made, where each came from, and what each may be used for.

**The two are kept separate** (*proposed*). The human model can stay natural and open-ended because the engineering
model below it carries the structure. A project may hold several activities, and one activity may touch several
projects, sources and agents.

| What the person experiences | What the stack works with | Where Mila stands |
|---|---|---|
| Something I want to get done | Intent, then a plan and its steps | `propose_plan` today; the library's task later (`../Agents/AgentTasks.md`) |
| Research | Retrieval, evidence and its sources | Web tools today; retrieval not designed |
| Project | Lasting context and what was made in it | `../Apps/AssistantInterface.md` phase 4 onward |
| Remember | Personal Context and session memory | Section 6; `../Direction.md` 6.4 |
| Make something | A file or reply, and where it came from | *Made*, `../Apps/AssistantInterface.md` rule 4 |
| Get it done | The agent, its tools, the gate and the grant | `Mila::Agents` |

**Words.** *Activity* here means what a person is trying to do. It is not the activity cards removed on 2026-11-16 and
not the *Activity* view of what happened. `Mila::AI` in the source chat is `Mila::Agents`; there is no separate layer
between them (`../Direction.md` decision 2). What ChatGPT calls artifacts are *what Mila made*. Mila remains a library,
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

**Mila learns about the person as another person would** (*current thinking*, Todd, 2026-12-06: "I want Mila to
learn about the user just as another person would through session exchanges (at the end of a session or during?) (but
also through scheduled supervisor or special processes that look at the workspace projects). Said and inferred are v
important markers"). Nothing about the person is a fixed form filled in once: the greeting asks what is needed before
anything else, and the rest is learned from chats and project sessions, and by processes that read across the
workspace. Every entry says whether the person **said** it or Mila **inferred** it, and from where. It came from the
greeting's two fixed fields, said to every chat word for word, which steered chats that had nothing to do with them
(Todd: "we are pigeonholing again"). The context Mila builds is per project (its journal, 1.1) and overall (this
section). The design is `../Apps/AssistantPersonRecord.md` (*proposed*).

**Notes, journals and learned context are one thing: Mila's persistent memory** (*current thinking*, Todd, 2026-12-06:
"One of the short comings of working with harnesses is the amount of repeated work that is done. The Mila experience
should be different"). A harness starts each session from nothing and redoes what an earlier one found -- reading the
same files, rediscovering the same build, asking the same questions. Mila keeps what was learned -- a project's note
and journal, what it knows of the person, what a run found -- and starts the next session from it, so work done once is
not done again. Whether a session did repeat earlier work is a measure of this, to be taken on the replays.

**Where it lives: the Workspace and each project, each with its `.mila`** (*decided*, Todd, 2026-12-06: "a chat is a
non-project session. They are contained in the Workspace 'Chats'. Projects have chat sessions which live in
'Sessions'. A project has a .Mila folder; a Workspace has a .Mila folder. They are for various things but persistent
context/memory is primary"; "A project is a container"). The Workspace is `Documents/Mila`; its `.mila` holds what
Mila knows of the person, and each project's folder holds its own `.mila` with its note and its journal: `.mila` is
the harness's and Mila's own. The conversations lie beside it, the chats in the Workspace's `Chats` and a project's
sessions in its `Sessions`, which the model may read and only Mila writes (Todd, 2026-12-09). The words are fixed with
it: a **chat** is one in no project, any number of them at the Workspace's top level, where nothing may come of one or
it is promoted to a project; a **session** is one of a project's chat sessions, in time order. The layout is `../Apps/AssistantProjects.md` 10.1, sealed as `../Apps/AssistantStoreProtection.md` says.

**An index, not a second copy of someone's life.** Originals stay where they are. Everything Mila derives points back
to its source and can be deleted and rebuilt. This is how "Mila never quietly takes ownership of your digital life"
becomes a property of the design.

**Each record says:**

- what it is, and a pointer to the original;
- which source it came from and when;
- who wrote it, as far as that can be known;
- whether it may direct an action, and whether it may leave the machine (section 8);
- what it was derived from, if it was derived.

**Answers come from sources.** Mila answers from a cited record, not from what a model recalls. ContextProfile measured
why: on the Gemma 4 26B-A4B at 128K, 30 of 35 recall misses were confident wrong values, and thinking did not recover
Gemma 4 12B's misses at that depth (`../ContextProfile.md`). A misremembered commitment costs more than a poor chat
answer.

**It starts with records that already exist.** Files, past chats, messages and calendar entries come first. A grand
graph of people and relationships does not, because a local model's extraction errors would become stored "facts".
Relationships may later be derived, always pointing at their evidence, and always disposable.

**It is protected.** An index of a person's life is the most sensitive file on their machine. It is encrypted at rest,
with its key held by the operating system's credential store, on Windows, macOS and Linux. Deleting a source removes
what was derived from it.

**Where it lives is open** (section 14, question 4). `../Direction.md` 6.4 says retrieval stores are an application's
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
`../Apps/AssistantInterface.md` rule 3, whose question A is still open).

## 8. The central problem: what content may cause

**Running locally does not stop prompt injection.** Once Mila reads mail, anyone in the world can put text in front of
it, beside private data and tools that can act. Local inference removes a cloud provider from the picture. It does not
remove the stranger who wrote the message. This is the hardest problem in the vision, and `../ToolCalling.md` open
decision 2, *Rules after untrusted content*, becomes its centre.

**Asking about every action does not scale.** It is what protects most calls today, but an assistant that handles mail
cannot ask about everything, and people stop reading prompts they see all day.

**Two separate questions about every piece of content** (*proposed*):

- **May it direct an action?** This is about trust in who wrote it.
- **May it leave the machine?** This is about how private it is.

They differ: a public web page may leave freely and must not direct anything; a stranger's email is both untrusted and
private; the person's typed words direct Mila and may still be private.

| Source | May it direct an action? | May it leave? | Standing |
|---|---|---|---|
| The person's own words, in the conversation | Yes | Only with approval | Proposed |
| The app's own prompts | Yes | Not applicable | Proposed |
| A public web page | No | Its address, only with approval | Proposed |
| A stranger's message | No | Only with approval | Proposed |
| The person's own files | No, to begin with, and the cost is counted before this is final | Only with approval | Decided to start (Todd, 2026-11-18, `../Apps/AssistantInterface.md` question E): a file in their folder may have come from anywhere |
| A downloaded document | **Open**, starting from no | Only with approval | Needs discussion |
| Mail from people they know | **Open** | Only with approval | Needs discussion: an account can be compromised |
| What the model wrote after reading any of these | Takes the least trust of what it read | Takes the most privacy of what it read | Proposed |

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
  that acts (`../Direction.md` 6.5).
- **Token-level provenance.** A tool result is spliced into the live KV cache, so the agent knows exactly which token
  positions came from which source. A program talking to a remote server does not have that view. With Observability we
  could study how much a stranger's text influenced a tool call. This could only ever be a warning signal. The guarantee
  stays with invariant 4.

## 9. What the Assistant asks of the stack

*Proposed.* Each is a requirement coming down the stack (section 2), and each needs its own design.

| Need | Why | Level | Today |
|---|---|---|---|
| Source labels through the agent loop | Section 8 | `Mila::Agents` | None |
| Rules after untrusted content | Section 8 | `Mila::Agents` | `../ToolCalling.md` open decision 2 |
| Labels that survive compaction | A summary merges sources | `Mila::Agents` | `../Agents/Compaction.md` has no such concept |
| Saved sessions | Resume with no prefill | `Mila::Agents`, models | `../Direction.md` 6.4, after v0.21.0 |
| Several streams over one model | Background work yields the moment the person types | Models, `Mila::Agents` | One conversation at a time (`../Apps/AssistantInterface.md` section 2) |
| Two agents on one machine | A tool-less reader beside the agent that acts | Deployment, `Mila::Agents` | `../Direction.md` 6.5, not designed |
| Tasks that outlive one response | Multi-step work with a trace | `Mila::Agents` | `../Agents/AgentTasks.md`, agreed, no code |
| Work while the window is closed | Keeping up with a person's world | App, library | Out of the design until `../Apps/AssistantInterface.md` phase 11 |
| Retrieval, and an embedding model if measurement calls for one | Finding things in Personal Context | Library, built and understood like everything else | No design |
| Connectors | Mail, calendars and other sources, equal on all three platforms | App, perhaps through MCP | MCP is later (`../ToolCalling.md` section 6) |
| Sign-in tokens the model cannot reach | Connectors hold a person's most valuable secrets | App, operating system | Later (`../ToolCalling.md` section 6) |
| Encryption at rest | Section 6 | App, operating system | None |
| Confinement of the session itself | A defect in the grant should not reach everything the person can | App, operating system | Filed in `../../Issues/Untriaged.md` |

### 9.1 The intelligence Mila can use (2026-11-26)

**Current thinking (Todd, 2026-11-26):** Mila understands that more than one intelligence may be available to it --
"using a frontier model via an API *could* be avail (the whole harnessing intelligence thing)", and "the compute
environment with multiple devices could be used with multiple models". The steps below are tentatively in v0.21.0 (Todd,
the same day: "Let's not lose the small first steps. Tentatively add to 0.21"), the first work to drain.

**Proposed (Claude's, 2026-11-26):**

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
  (`../LayerSplit.md`), or a second model resident beside the agent for background work -- titles, summaries,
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

**Current thinking (Todd, 2026-11-28):** "I also feel that should work towards a work loop that has a user
(optional), agents, that use Mila and where chats are more like experiments." It came with a project's chats becoming
a time series, each chat a session that ends and leaves what it found (`../Apps/AssistantProjects.md` sections 7 and
8).

**Proposed (Claude's, 2026-11-28):**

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
  (`AssistantProjects.md`); running chats without the person is `AssistantInterface.md` phase 11, *work while you
  are elsewhere*, and after it.

**Open:** how an experiment's result is judged -- by the person, by a check the experiment names at its start (a test
passing, a build), or by the model -- and how far the loop may run before the person sees it.

### 9.3 A supervisor over the workspace (2026-11-30)

**Current thinking (Todd, 2026-11-30):** "Mila also needs a workspace Meta model that routinely looks at all tasks,
projects, any long lived work. If a model gets stuck or fails the meta model can then try to use the user or frontier
intelligence to get it unstuck." And: "Mila will have a supervisor model scheduled for periodic scheduled runs over the
workspace." It came from a run that showed the need: Qwen 3.8 27B building a Hello World project with C++ 23 modules
ran out of context mid-recovery at 18,432 tokens, and, run again with another build, said it had written files that
the record shows it never wrote. The aim behind it is iterative project learning: even in failure, Mila assesses and
tries again.

This is who notices. Section 9.1 has a frontier model used "by the app when the local model is stuck", and 9.2 has work
running as experiments, but neither says what finds work that has stopped. *Since 2026-12-09* (1.2, *proposed*): the
supervisor is the Workspace node's own agent, the root of the workspace's nodes.

**Proposed (Claude's, 2026-11-30):**

- **Stuck is a signal the app sees, never a model's opinion of itself** (9.1's rule). The first signals need no model:
  a reply that ended at the end of its context or at its round limit; the same command failing twice with the same
  error; a plan step with no progress across chats; and a reply that contradicts the record, such as files said to be
  written with no write in the chat's calls.
- **The supervisor reads journals, not transcripts** (1.1): the plan and how far each run came, each command and how
  it ended, findings and open questions (`../Apps/AssistantProjects.md` 7.3). That is a short context a local model reads well,
  so the record comes first, as 9.2 says.
- **On the 16 GB reference card it is the agent's model in another role, at another time:** between turns, or while
  the person is away, never resident beside the agent there (9.1, *Several models at once*). A machine with room may
  give it a model of its own.
- **Periodic runs on a schedule** go over the whole workspace: every project, task and piece of long-lived work, each
  read from its record, and each finding a line the person sees in the Workspace's *Waiting on you*. Each platform's
  mechanism is named here before the design is: while Mila Assistant runs, its own timer; with it closed, the
  operating system's scheduler (Task Scheduler on Windows, a launchd agent on macOS, a systemd user timer on Linux),
  from recall and not yet read.
- **Getting work unstuck climbs the ladder in 1.1** (*current thinking*, Todd, 2026-12-01): reflection, peer review by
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
(`../Notebooks/MilaVisionDiscussion.md` section 8); the session was read and not run, and the window was measured on
Windows only.

| Fact | Against the vision |
|---|---|
| Models run locally, and a chat needs no project | In place |
| The gate is the one path to a tool, and each question shows every argument (`../ToolCalling.md` 3.3) | In place, and the base for section 8 |
| Tool network connections go through the grant's checked transport, to public addresses only | A place to hold the promise; it checks the address, not what is being sent |
| Only `update_step` runs by rule, and other calls that can run are asked about | Protects today, does not scale |
| The person can answer *allow for this conversation* for every tool except `run_command` and `request_folder` (`Assistant.SessionProcess.ixx`, `askAboutCall`) | Conflicts with "that specific thing" for `read_web_page` and `web_search` |
| `web_search` can be allowed for a conversation, though `../MilaAssistant.md` 3.7 and `../Apps/AssistantInterface.md` 5.5 say every search is asked | **A defect today,** filed in `../../Issues/Untriaged.md` |
| A link the model wrote opens on one click, with its address visible only on hover | **The most serious gap found:** private text could leave in the address |
| A folder given to a chat can be read and changed at once (`Assistant.SessionProcess.ixx`, `grantChat`) | Short of a source starting read-only (section 7) |
| An approved page read may follow redirects to hosts not shown, and may use `http` | Short of "that specific thing" |
| Listing published models contacts HuggingFace unasked, with any HuggingFace token found on the computer | No conversation data, but unapproved and tied to the person's account |
| The window performs proxy discovery, though its page uses no network | Measured on Windows; no URL request was made |
| A command with the network can send anything to any public address | Its approval cannot show what will be sent |
| The web search key is plain text in `search.json` until the credential store holds it (`../MilaAssistant.md` 3.7) | Must move |
| Conversations are one JSON file each, and `Apps/Assistant` has no encryption code | Must change before Personal Context |
| `mila-session` is confined by nothing at the operating system's level | Filed; matters more as Mila holds more |
| Nothing outlives a conversation but the conversation | Personal Context does not exist yet |
| One conversation runs at a time, and no work runs with the window closed | Foundations are missing |

**Changed since, by `../Apps/AssistantInterface.md` phase T1 (2026-11-18, `0.21.0-dev+155`):** tools that use the
network are asked every time; a link shows its whole address before it opens; a page read does not follow a redirect to
another site or from `https` to `http`; the publisher is contacted only on the person's press and with no token; the
window does no proxy discovery (measured on Windows); a chat's folder starts read-only. What was sent is listed in
Activity. Commands with the network and encryption at rest stand as the table says.

**Changed since, by phase T2 (2026-11-19, `0.21.0-dev+156`):** a chat that has read a page, search results, a file or
a command's output is marked, in `Mila::Agents`, and from then on every call that writes, sends or runs is asked, with
what the chat read shown in the question; the mark is stored with the chat. The search key is in the operating system's
credential store on Windows (macOS and Linux written, not yet built). Encryption at rest is designed, not built
(`../Apps/AssistantInterface.md` 8).

## 11. Small engineering steps

**Decided (Todd, 2026-11-18):** "take small engineering steps to get there", with "discussion and specs as we move
forward".

The order below is *proposed*. Each step is small enough to finish, useful alone, and leaves something measured or
tested. Any change to `Lib/Src` or `Apps/` needs Todd's direction first, and every feature step lands on Windows, macOS
and Linux, with Linux's window stated as unverified because WSL cannot run it (`CLAUDE.md`).

| # | Step | Level | Done when |
|---|---|---|---|
| 1 | **Inventory of everything that can leave the machine.** *Done 2026-11-18:* `../Notebooks/MilaVisionDiscussion.md` section 8; its gaps are filed | Read-only | A table in the notebook gives, for each path, what goes out, where, and who approves it; each gap is filed |
| 2 | **Close what needs no new design:** every search asked, as the specs already say; the publisher contacted only when the person asks, with no token unless a gated model needs one; no proxy discovery in a window that uses no network | App, library | Each has a test or a network log that fails before and passes after |
| 3 | **Approve each outward action specifically:** no *for this conversation* on one, the question shows what leaves and where, a link shows its address before it opens, and redirects and `http` are decided | `Mila::Agents`, app | Tests on the gate and the page; checked in the window |
| 4 | **Test the local promise:** no approval, no accepted connection, through a scripted transport | `Mila::Agents`, tests | A conformance test that fails with the check removed |
| 5 | **Protect what is at rest:** the search key in the credential store, then a design for encrypting conversations | App, spec | Key moved on all three platforms; design agreed |
| 6 | **Discuss and specify trust:** section 8's table, invariants and `../ToolCalling.md` open decision 2 | Spec | Todd's decisions recorded |
| 7 | **Labels on what enters a conversation,** starting with tool results, kept through storage and compaction | `Mila::Agents` | A label survives each path, by test |
| 8 | **Carry source records in the project store** when `../Apps/AssistantInterface.md` phase 4 builds it | App | The phase 4 schema holds them |
| 9 | **Read-only "find it" over past chats and a chosen folder:** "find the invoice from six months ago" | Spec, library, app | Measured: found, cited correctly, and honest when not found |
| 10 | **Saved sessions and several streams,** so work can continue beside the person | Library | Their own specs' gates |
| 11 | **Calendar read-only, then mail read-only** | App | Section 8's rules hold, by test, against hostile content |
| 12 | **Propose, and last Act,** per source | App | Each source's own approval and undo |

**How the Assistant's phases follow this order** (*proposed*, 2026-11-18). `../Apps/AssistantInterface.md` section 12
places its phases against these steps: its T1 is steps 2 to 4, T2 is steps 5 and 7, phase 4 is step 8, phase 5 is step 9
and phase 11 is step 10. Its sections 5.6 and 5.7 and `../Apps/AssistantOnboarding.md` 4.2 detail steps 2, 3, 6 and 7, and
Todd took their recommendations on 2026-11-18 ("Proceed with your recommendations").

## 12. How this governs the work

**Decided (Todd, 2026-11-18): everything we do from now on builds towards this.**

*Proposed as what that means in practice:*

- **A piece of work names what it advances:** a part of this vision, or the foundation it depends on. Library work
  counts fully. Family parity, deployment, quantization, backends and kernels are what make a capable local model
  possible on a person's own machine.
- **A change must not move away from the vision silently.** One that conflicts with it stops and is put to Todd, under
  `CLAUDE.md` *Stop and fix before working around*.
- **New designs say how they serve it,** and a spec that disagrees with this one is corrected or this one is.
- **Vocabulary follows it:** Mila Assistant is the product, not "the showcase".
- **Decisions move here.** When an open or proposed item is settled, its standing changes here in the same change, and
  the design that owns the area carries it (`../README.md` rule 1).

**Releases.** The scope and date of v0.21.0 are unchanged by this document. Whether any of section 11 enters it is
Todd's. Claude's recommendation is that v0.21.0 takes the small corrections (steps 1 and 2 at most) and no new theme.

## 13. Risks

- **One developer, two equally important halves.** `../Direction.md` section 7 already warns that the top of the stack
  draws the attention. Section 2's rule 2 is the guard.
- **The scope is vast.** Six areas of a person's life could absorb any amount of work. The per-source ladder and small
  steps are the bound.
- **The audience widens.** Ordinary people are not people who fight a toolchain or own a 16 GB card by choice. Hardware
  requirements, installation and the end-user prose rules matter more.
- **Safety may cost usefulness,** by an amount not yet known on local models.
- **A wrong claim is worse here.** A product whose identity is trust is damaged most by a promise it does not keep, so
  public language stays behind what tests show (`../Direction.md` section 2's truthful-today rule).
- **Model reliability.** A local model's errors at depth are measured facts (`../ContextProfile.md`), and they constrain
  what can be left unsupervised.

## 14. Open decisions

1. **The final form of the local promise.** Section 3 is Todd's current thinking.
2. **Trust:** how Mila treats downloaded documents and mail from known people (section 8). The person's own files start
   as content that may not direct Mila (`../Apps/AssistantInterface.md` 5.6, question E, decided 2026-11-18).
3. **Standing access:** how much may Mila read without being asked each time, beyond a folder the person named? A named
   folder starts read-only and is listed where it can be removed (`../Apps/AssistantInterface.md` 4.12, question G,
   decided 2026-11-18).
4. **The boundary.** *Decided (Todd, 2026-11-18):* labels and enforcement go in `Mila::Agents`, the store and connectors
   in the app (`../Apps/AssistantInterface.md` question F). `../Direction.md` 6.4's line on retrieval stores stands, and
   this is added beside it.
5. **How Mila files and organizes on its own.** *Decided for projects (Todd, 2026-11-18):*
   `../Apps/AssistantInterface.md` questions A and H.
6. **The words:** is *Your Workspace* too small a name for a person's digital world, and how is the product described
   publicly? ChatGPT's "personal intelligence environment" and "an intelligence layer between a person and their digital
   life" are candidates only.
7. **The audience statement** in the public message, once something ships that makes it true.
8. **A frontier model** as an opt-in resource: whether, when, and how it is presented under the local promise.
   *Current thinking and a proposal since 2026-11-26: section 9.1.*
9. **What enters v0.21.0,** beyond this. *Decided (Todd, 2026-11-18):* the link that shows its address before it opens,
   from step 3, enters it. The rest of section 11 is still Todd's to place.
10. **One shape for all lasting work** (Todd, 2026-12-01: "Can all problems solvable by intelligence [human or AI] be
    contained in a generic project container?"). Claude's lean: yes for work that outlives a reply, with the kind of
    check as what differs. A check a machine can run (a build passes) lets the ladder go on with nobody there; a check
    that is the person's judgement (a letter, a plan) goes only as far as a draft; a standing goal (keeping up with mail)
    has no done, only a recurring check; and acting in the world is held at the approval whatever the project. A
    question answered in a reply needs no container (section 1). *Since 2026-12-09* (1.2): a node that goes on, such
    as Health, is the same node as one that ends, holding no check that says it is done.
11. **The workspace's nodes** (1.2, 2026-12-09): exactly what is fixed in a node and what it holds as content; how a
    node above reads the nodes it holds; whether search over the workspace, the knowledge service or a node's own
    structure comes first; and how the projects built today, a folder with its `.mila` in `Documents/Mila`, become the
    first nodes. *Taken up 2026-12-09* (Todd: "I think that is a good start"): `../Apps/AssistantWorkspaceNodes.md`
    designs it, its journal and tree built first.

## 15. Relationship to other specs

- `../Direction.md` -- the library's trait, layering and release arc. Its 1.3 now points here for the product.
- `../Apps/AssistantInterface.md`, `../Apps/AssistantOnboarding.md`, `../MilaAssistant.md` -- how today's Assistant works.
  Their designs are the first stage of this vision. The first two hold their unbuilt work to it (round 3 and round 4).
- `../ToolCalling.md` -- the gate and grant that section 8 builds on.
- `../Agents/AgentTasks.md`, `../Agents/Compaction.md` -- long work and the labels it must keep.
- `../ContainedPrograms.md` -- programs held to their grant.
- `../ContextProfile.md`, `../Deployment/ModelSelection.md` -- what a model can be relied on for.
- `../Notebooks/MilaVisionDiscussion.md` -- the full discussion and its evidence. It is cited for evidence and never as
  the authority.
