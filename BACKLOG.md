# Mila — Backlog

**Work committed to the release in flight, and nothing else.** Narrative and success criteria are in
[ROADMAP.md](ROADMAP.md); everything upstream of the commitment is in
[`Issues/`](Issues/README.md). Completed work is in the git history.

**Admission:** name the ROADMAP success criterion that fails if this never ships. If you cannot,
it belongs in `Issues/`.

Each `###` bucket is a theme of the release in flight, its name matching the ROADMAP section — the
only join. **This file describes a publish (a minor); a patch tag has no backlog.**

**Entry shape**, one level deeper than the same shape in `Issues/`:

```markdown
#### Llama throws away its long-context scaling factor

`open` · `llama`

The load path reads `rope_scaling` from the model metadata and discards it — the
`.withRoPEScalingFactor()` call at `Llama.ixx:703` is commented out, for a reason recorded as
unclear. 3.1 8B cannot reach the context length it advertises.
```

The **heading states the problem** and has to read cold: no term that exists only inside Mila.
The **metadata line** carries status — `open`, `in progress`, `done` — then area tags from
[Tags.md](Issues/Tags.md); status never appears in the prose. The **body** carries whatever
detail the work needs and ends in an anchor, unless the finding is an absence, in which case say so
rather than inventing a location.

An entry with no spec behind it says what comes first in a **Next** line above its anchor: *ready to fix*,
*needs a check*, *needs a decision*, *needs design* (naming the spec it goes in), or *follows a guide*. A change to
`Lib/Src` or `Apps` still needs its go-ahead.

**The gate is the entry count, and it only goes down.** A release in flight burns down, so an
addition is paired with a removal, or it is a deliberate admission that scope grew. **What bounds
this file is the release it describes and the date that release carries, not a fixed number.**
The release's date and what drains first are in [ROADMAP.md](ROADMAP.md). Whatever has not landed by that date
goes back to [`Vnext.md`](Issues/Vnext.md) and the release ships narrowed, rather than the date moving to
accommodate the list. A backlog that grows while the date holds is the signal to drain it early.

**Done means deleted**, in the same commit as the work — `done` is a working-tree marker and is
never committed.

---

## Current release (v0.21.0)

The families finished and measured, and a developer's program putting a model to work, in the themes ROADMAP gives
them. What remains of `Direction.md` section 5 -- a deployment's features, use cases and the inference server rebuilt
on the agents API -- is v0.22.0, and its items wait in [`Vnext.md`](Issues/Vnext.md).

### Gemma 4 Complete

#### Gemma 4 12B is multimodal and Mila drops its image and audio weights

`in progress` · `gemma` · `mila-src` · `agents` · `apps`

The 12B takes images and audio with no encoder: each 48-pixel patch or 40 ms of sound goes through one small projection into
the decoder, and `convert_weights.py` skips both projections. The attention mask an image needs is built on CUDA. Left, in the
design's order: the same mask in Metal's prefill, which refuses one today; the image embedder, soft-token placement and a prompt that carries media; prefill chunks that never split an
image, and prefix reuse keyed on the media rather than its token ids; the resize, matched to torchvision's; audio; the
converter, the manifest and the footprint; media in a `Mila::Agents` message, whose design comes first; then every
application, for every model that accepts them: Mila Assistant's attachments, Chat (`/image`, `/audio`), and the inference
server's content blocks in both protocols, over the binding. Loading a modality takes its markers out of
`GemmaModel::suppressedTokens`. Choosing a modality in a deployment request is v0.22.0's.

Gate: embedder parity against HuggingFace, then token for token on an image prompt and on an audio prompt, on CUDA and on
Metal; Mila Assistant, Chat and the inference server each answer about an attached image and an attached clip, and refuse one
by name on a model that takes none.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 7

#### The 26B-A4B's vision tower is dropped when it loads

`open` · `gemma` · `mila-src`

The loader skips the tower's 355 tensors: 27 layers, about 820 MB at BF16 and 410 at FP8. The image path the 12B's work builds
carries over, so the tower is the new piece, on CUDA and on Metal. On the 16 GB card its bytes are about 39K tokens of context.
Choosing a modality in a deployment request is v0.22.0's, so this release still needs a rule for when a tower is loaded, and
Qwen 4's needs the same one.

Gate: tower parity against HuggingFace, then an image prompt token for token, at a context the plan states.

**Next:** needs a decision: when a tower is loaded, in `Gemma4Modality.md` 5.3.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 4

#### Gemma caches each global layer's keys and values separately, though its checkpoint makes them equal

`open` · `gemma` · `mila-src` · `measured`

Storing one tensor and rotating the keys inside the attention kernels returns about half the global cache, on both models. Both
measurements that decide it passed (`RopeInAttention.md`), and the context profile gives the reason: the 26B-A4B is reliable to
96K on recall and fits 64K today. The kernels' shape is open.

Gate: G2's books and recall at depth equal to storing both; the 26B-A4B plans its measured reliable depth on the 16 GB card.

`Specifications/Dnn/Components/Attention/GQA/RopeInAttention.md` · `Specifications/Tools/ContextProfile.md` section 8

#### A Gemma reply longer than about 1,024 tokens costs the next turn a full prefill

`in progress` · `gemma` · `mila-src` · `measured`

Built: Gemma saves its sliding layers' rings at each prompt's end and goes back to them. Left: a turn of several rounds saves at
its last round's prompt, so a next prompt that parts from the history earlier in the turn still reads everything again. Whether
the agent tells the model which position to protect, through `GenerateParams`, is to be decided; it reopens `PromptCaching.md`
section 3's "no hint".

Gate: a turn after a reply of any length resumes without a full prefill, measured on the 12B at 128K; the reply identical to the
one the same reuse gives after a short reply.

`Specifications/Apps/Assistant/AssistantMasterSession.md` 8.2 · `Specifications/Dnn/Core/Generation/PromptCaching.md` section 6

#### Announce the Gemma 4 26B-A4B mixture of experts

`in progress` · `gemma` · `distribution`

It runs in Chat and through the inference server, at llama.cpp's rates or above, and no end user can install it. Left before it is
published: quality across the planner's range, by the method `ModelFamilyParity.md` section 9 item 18 settles; decode replay shown
equal to the called path on a routed network; active parameter bytes in the plan and in Chat's display; and the Python binding
running it with tool calls. Then its card, the capability row in the README and the package on the hub.

Gate: every parity row the 12B holds, on the 16 GB card.

`Specifications/Dnn/Models/ModelFamilyParity.md` 3.6, 8.2 (G5b, G6)

#### Gemma's quality has not been gated across the 262144 tokens the planner may choose

`in progress` · `gemma` · `quantization` · `gate`

Gemma 4 12B in Q4_0 has passed the first of the gate's three tests on two books to 262144: the whole book predicts no worse than the
sliding window alone. Left on the same text and build: the cost over BF16 within 0.05 nats a token to 32K, which also gates the
prefill's INT8 activations, and agreement with llama.cpp on Google's GGUF to 262144.

Gate: all three tests pass on both books, and the weights' 262144 stands. If not, the ceiling comes down to the last band where they
hold, in the library and not in an application (`ModelHandle.md` 10.3).

`Specifications/Dnn/Models/ModelFamilyParity.md` 8.2, G2

#### Gemma 4 packages do not carry Google's drafters, so no load can use them

`open` · `gemma` · `distribution` · `mila-src`

The drafted loop is built and measured for both models, and a load uses a package's drafter unasked wherever the plan stays as it is.
That has run on Qwen 4's package alone, since no Gemma package has a drafter. Left: each Gemma 4 package exported again with its own,
its head in the six-bit table format (about 0.53 GB).

Gate: each package carries its drafter as a manifest role; a load decodes with it token for token as without it, at the measured
speedup, wherever the planned context fits with it resident; `PlanEqualsBuild` holds with it; and Chat's setting turns it off.

`Specifications/Dnn/Models/Gemma/Gemma4Mtp.md` 4.7, 4.8 · `Specifications/Deployment/Deployment.md` 2.1

### Qwen 4, a General-Purpose Model

#### Qwen 4 35B-A3B's rates beside llama.cpp and Strata are from before its replies were made faster

`open` · `qwen` · `moe` · `perf`

The comparison was run before the draft head's rounds were cut, and Strata was last timed one comparison earlier still. Left:
llama.cpp and Strata on the same test again, like for like; the rate with a full cache (6.1); then the card's waits that remain.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` sections 6 and 8

#### Qwen 4 35B-A3B is known to run on Linux in Chat alone, not in Mila Assistant or the inference server

`open` · `qwen` · `apps`

No run of Mila Assistant's session or of the inference server with this model on Linux is recorded. Memory is where Linux differs:
the package that plans 262,144 tokens on the RTX 4070 under Windows plans 114,688 in WSL. The window is not run on Linux in this
project, so its session is what is tested, over stdio.

Gate: in WSL, on the 16 GB card, `mila-session` and `mila-server` each open the installed package by name at their defaults, hold a
conversation of several turns and complete a tool call; the window on Linux is still said to be unverified.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` section 8

#### Qwen 4 35B-A3B's vision tower is skipped when the model is converted

`open` · `qwen` · `moe` · `mila-src` · `apps`

The model reads images; `convert_weights.py` skips the tower's 333 tensors, 27 layers and about 447 million parameters. The
prompt that carries media, prefix reuse by content and the applications' part come from Gemma 4's image input, which goes first.
Left for this model: the tower on CUDA and Metal, a picture's three-part positions in the decoder's rotary embedding, the text
after a picture continuing from a position that is no longer its row, the preprocessing, and the tower's bytes in the plan,
where they compete with the context and the experts on the card.

Gate: tower parity against HuggingFace, then an image prompt token for token, at a context the plan states; Mila Assistant, Chat
and the inference server each answer about an attached image with this model.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1 · `Specifications/Dnn/Models/Gemma/Gemma4Modality.md` 5

### Llama 3 Measured

#### Nobody can say whether a published model scores like its original on standard benchmarks

`open` · `models` · `measured`

What a card says about quality today is perplexity ratios and KL against a reference build, which a reader cannot act on. The tools
are built and have made one 20-document smoke run on real weights. Work, in the design's order: Mila BF16 against HuggingFace BF16 on
Llama 3.2 3B, which sets the noise floor; that model's quantized builds; every published model of every family; then the agentic
models for agentic work. Every other model's BF16 weights are larger than the 16 GB card, so where their reference runs (decision 1)
is owed first.

Gate: Phase 1's, then each published build's scores beside the original's, its flips read against that floor.

`Specifications/Tools/ModelEval.md` · `Lib/Tools/Evaluation/README.md`

#### Nobody knows how deep into a conversation each model still finds a fact, obeys its instructions and calls a tool correctly

`in progress` · `models` · `agents` · `gate`

`Tools/ContextProfile` measures fit, loss by band and recall at depth, and has first profiles on recall alone. Left: instruction
retention, tool-call fidelity and the recovery arm (Phase 2), and thinking on as well as off; then one profile for every model the
release publishes -- Llama 3.2 3B and 3.1 8B, Gemma 4 12B and 26B-A4B, Qwen 4 35B-A3B -- at every band from 16K it fits on the 16 GB
card. Turn cost and the llama.cpp column (Phases 3 and 4) are not required. Llama 3.1 8B loses a system instruction by 65536 in
HuggingFace too, so its profile is where its user is told.

Gate: section 8's Phase 1 gate before any profile is recorded, then one profile per model; the reliable depth each reports is the one
compaction reads.

`Specifications/Tools/ContextProfile.md` sections 4, 8 and 9

### Applications Ship

#### The inference server's README says `pip install mila-llm-server`, and no such package is published

`in progress` · `apps` · `ci` · `distribution`

The package builds beside the wheels, requires the `mila-llm` of its own version, and has its place in RELEASING's steps, onboarding
table and clean room. Left: the rehearsal on TestPyPI and the first publish.

Gate: the clean-room install passes from TestPyPI on the release-step-1 snapshot, and `mila-server` starts and refuses cleanly with no
model installed.

**Next:** follows a guide, `RELEASING.md` steps 1 to 5.

`Apps/Server/setup.py` · `RELEASING.md` *Publishing the wheels*

#### Mila Assistant may carry Rust code inside MXC's library without that code's licences

`in progress` · `apps` · `distribution`

Which crates `mxc_ffi.dll` compiles in is not known, since MXC's release carries no notice for them, so their licence texts are not in
`Licences/`. `cargo tree` on Mila's own build of it answers that; neither the PC nor WSL has a Rust toolchain, and a lock file lists
every target's crates. Needed before any build reaches a tester, since handing one out is distributing it.

Gate: every crate the shipped library compiles in, on each platform, has its text in the installer and its row in `NOTICE.md`.

`NOTICE.md` · `Apps/Assistant/Session/CMakeLists.txt` (`mila_session_licence`) · `Specifications/Agents/ContainedPrograms.md` 4.10

#### A model whose manifest does not say what it can do is reported as able to do nothing

`in progress` · `distribution` · `apps` · `mila-src`

A manifest declares its model's capabilities and modalities, and the apps read them. Left: a manifest that omits them reads as *no*
rather than *unknown*, so `/v1/models` says a model that reasons and calls tools does neither, which is also why Codex warns "Model
metadata not found"; and every published model is still to be published with them, at the tag.

Gate: a manifest omitting every new field still loads and `/v1/models` does not deny what it does not know; every published model
declares them.

`Apps/Server/src/mila_llm_server/protocols/openai/models.py` · `Specifications/Distribution/ModelDistribution.md` *Capabilities and
modalities*

#### The website does not tell a user how to run Chat, the inference server or the model store

`open` · `docs` · `apps`

- An Applications section in the navigation, with a page each for Chat (built from source or run from the image), the inference server
  (`pip install`) and `mila-store`, since installing a model is step one for both.
- The server's page covers each harness it is tested with: install, start the server, the harness's settings, the models and their
  limits. The text stays in `Apps/Server/docs/harnesses.md`, mounted into the site rather than copied.
- A Get Started tab for a user who wants a local model behind a coding agent.

End-user prose throughout, written after the harness runs below so that every version and limit it states is measured.

**Next:** follows a guide, `Apps/Server/docs/harnesses.md`, once the harness runs are in it.

`Web/hugo.toml` · `Web/layouts/index.html` · `Apps/Server/docs/harnesses.md`

#### The inference server answers a request for any model name with the model it has loaded

`open` · `apps`

Nothing compares a request's `model` with the model loaded, so a harness configured for one model is served by another without a word;
a stale Hermes setting went unnoticed for three months that way. To check first: what OpenAI and Anthropic return for an unknown model
(OpenAI documents `model_not_found`), and whether every harness sends a name the server could match.

Gate: a request naming a model the server has not loaded gets the answer that protocol's own service gives, and each harness in the guide still
works.

**Next:** needs design: what the server returns for a name it has not loaded, in `InferenceServerWire.md`.

`Apps/Server/src/mila_llm_server/`

#### The inference server joins the text parts of one message with nothing between them

`open` · `apps`

Claude Code sends its `system` field as three text blocks and Codex sends one `developer` message in two parts; each is joined
straight onto the next, so the last word of one runs into the first of the other. To check first: how Anthropic and OpenAI join a
message's parts, and whether Claude Code's first block, a billing header, reaches Anthropic's models.

`Specifications/Apps/Server/InferenceServerWire.md` 3.1 · `Apps/Server/src/mila_llm_server/conversation.py` (`text_of`)

#### Claude Code's first requests to the inference server are refused, and one refusal ends its run

`open` · `apps`

**Effort:** for a model it does not recognise Claude Code sends `output_config.effort`, the server refuses it, and the run ends with no
round. The refusal is by design, since reasoning modes are the template's; only its words change. Claude Code's documentation (*LLM
gateway protocol*) says it goes on without effort when the 400 says "Extra inputs are not permitted" naming `output_config.effort`,
says the model does not support the effort parameter, or begins "Unexpected value(s)" naming `effort-2025-11-24`. **Thinking display:**
it sends `thinking.display: "updates"`, which the server refuses twice a session. Anthropic documents `updates` as text in
progress-update blocks and an empty string in reasoning blocks; no model here writes progress updates, so it is met as `omitted`.

Gate: Claude Code, with none of its environment switches set, completes a tool flow against the server, and the server's log holds no
400 for either setting.

`Specifications/Apps/Server/InferenceServerWire.md` 3.6 · `Apps/Server/src/mila_llm_server/protocols/anthropic/messages.py`

#### The inference server's guide does not say that Qwen 4 works with Codex, Claude Code and Hermes Agent

`open` · `apps` · `docs` · `qwen`

*Tested With* has a column for Qwen 3.8, which this release does not offer, and none for Qwen 4, which passed the coding tests with all
three. The advice on context and thinking is written round Qwen 3.8 too. Work: each harness at its current version run with every model
the release offers that calls tools, on the server as it will ship, and the guide rewritten from those runs, what does not work included.
It is the text the website's page for the server is made from, and it waits on the entry above.

Gate: every model offered that calls tools has a column, every cell comes from a run on the release's server, and Qwen 3.8 is not
recommended anywhere in the guide.

**Next:** follows a guide, `Apps/Server/docs/harnesses.md`, whose tables say what each run records.

`Apps/Server/docs/harnesses.md` *Tested With*, *Context Window*, *Thinking*

### The Desktop Agent

#### Two of the names that could lead a tool outside its folder are untested on Windows

`in progress` · `agents` · `gate`

The grant's checks are built and tested on Windows, macOS and Linux, a refused access beside the same access allowed. Left, on
Windows: the pair for short 8.3 names, which needs a volume that makes them, and the pair for mount points, which needs an
administrator to create one.

`Specifications/Agents/ToolCalling.md` 3.4 · `Lib/Tests/Agents/ToolGrant.Files.cpp`

#### Tool calling has never been driven through an app's task on Llama

`open` · `llama` · `apps` · `gate`

The theme's task -- read files in the chosen folder, edit one, read a web page -- has not been recorded on every published model that
calls tools. Llama 3.1 8B and 3.2 3B are the doubtful ones: given one question about the weather, they promised calls and did not make
them, made calls the template does not define, and called a result made up (`Issues/Vnext.md`, *What Llama's models do when they are
offered a tool*).

Gate: the task run in Mila Assistant on each of Gemma 4 12B and 26B-A4B, Qwen 4 35B-A3B, Llama 3.1 8B and 3.2 3B, the failures
included, and `README.md`'s Llama section saying what was seen.

`Specifications/Apps/Assistant/MilaAssistant.md` section 8

#### Every change in a project's files is recorded, and nothing brings an earlier version back

`in progress` · `apps`

A project is one folder, and each change Mila or its command makes there is recorded as a version, the person's own changes first.
Nothing reads those versions back yet. Left: what the person does in the Project Explorer recorded as versions of its own, and Delete
and Move there, which waited for that; `read_history` and `restore_version`; *History* on the project's page; then contained commands
run unasked, and a folder outside the root for one chat (2.3).

Four points a first look at real folders has to settle: a large folder is copied whole into `.mila/History` before Mila's first change, up
to half the drive's free space, the reply waiting with nothing said; `Data/Records`, written by Mila's connectors, is recorded as the
person's change; an outer project's commands can reach the `.mila` of a project whose folder lies inside it; and deleting a project
leaves its `.mila` in the folder, where the design says the history goes with it.

Gate: on Windows, macOS and Linux, any one recorded change is restored from the project's page and by asking Mila, with a `.git` in the
folder untouched.

`Specifications/Apps/Assistant/AssistantProjects.md` sections 2, 3, 4.3 and 12

#### A person cannot see what Mila has to work with on their computer

`open` · `apps` · `distribution`

Tentative, and among the first of this theme to drain. Settings shows each device, each model that runs there and what it is measured to
do, and what the network offers, read from the planner and the model metadata, never from a device's or a model's name. On Windows, macOS
and Linux, the Mac's memory as one pool.

`Specifications/Direction/MilaVision.md` 9.1, step 2

#### A second model on a computer with room for one does no work

`open` · `apps` · `perf`

Tentative, and among the first of this theme to drain. With a second card, or a larger memory budget on a Mac, a second model stays
resident and does Mila Assistant's background work: titles, summaries, compaction and project notes. The 16 GB card alone never depends
on it.

Gate: what it does, and what it costs the agent beside it, measured.

`Specifications/Direction/MilaVision.md` 9.1, step 3

#### A person cannot ask a frontier model for help from Mila

`open` · `apps` · `agents`

Tentative, and among the first of this theme to drain. A tool, off by default: the local model writes the question, and the person sees
exactly what would be sent and approves each send. The key is in the credential store, the spend is shown, and the reply is content from
outside. Proposed by the person, or by the app when the local model is stuck, never on the model's own judgement.

`Specifications/Direction/MilaVision.md` 9.1, step 4

#### Mila can write a project's app on Windows alone, and how well each model writes one is not measured

`in progress` · `apps`

The frame, the kit, the project's data and Mila writing the app are built on Windows. Left: those steps on macOS and Linux, and step 5,
the gate measured on Gemma 4 26B-A4B and Gemma 4 12B, which decides what a computer with less than 16 GB is offered.

`Specifications/Apps/Assistant/AssistantProjectApps.md` 12.2

#### A person cannot change what a project's app shows by talking to Mila

`open` · `apps`

The conversation beside the app is its input: Mila answers from what the person is looking at, drives what the app shows through one
fixed tool, so that opening a project costs no prefill, and rewrites the app only when it must. A few fixed controls stay where a touch is
quicker, the ones that act going through the gate.

`Specifications/Apps/Assistant/AssistantProjectApps.md` 4.7, 12.3 and 12.6

#### Mila cannot take data from another program's tool server

`open` · `agents` · `apps` · `mila-src`

There is no MCP client. It goes in `Mila::Agents`, a server's tools joining the gate with everything it says untrusted, and a connector
Mila did not write runs in the command's container on each platform.

`Specifications/Apps/Assistant/AssistantProjectApps.md` sections 6 and 12.4

#### A watch plugged into the computer brings nothing into a project

`open` · `apps`

How the watch appears, as a disk or an MTP device, and each platform's notice of a device arriving are measured first, on Windows, macOS
and Linux. Then a connector reads its activities into the project that reads them, while Mila is open.

`Specifications/Apps/Assistant/AssistantProjectApps.md` sections 6 and 12.5

#### Mila Assistant is one conversation on Windows alone

`in progress` · `apps`

A chat belongs to one context, moving between a project and the Workspace is never a
switch, and a project's chats update it when they end. Left: the same on macOS and Linux; a session test of the new chat a move begins;
and how a setup interview left unfinished goes on, an earlier chat being read only (`Issues/Vnext.md`).

`Specifications/Apps/Assistant/AssistantMasterSession.md` sections 2 to 5, 7 and 10, phase 2

#### Mila cannot hand a piece of project work to a worker and go on talking

`open` · `apps` · `agents`

Mila decides when a worker takes a piece of work in one project: a brief, waited on or left running, its changes in that project's
session, its calls that need the person asked in the chat, and the person told when it finishes. The person's message comes first: a
worker yields at its next step. Quitting with a worker running warns, with *Quit anyway*. On Windows, macOS and Linux.

`Specifications/Apps/Assistant/AssistantMasterSession.md` 4.3, 5, 8.3 and 10, phase 3 · `Specifications/Agents/AgentTasks.md`

#### On a Mac a command's Python cannot fetch from some sites, and what a command can do through AppleScript is not known

`in progress` · `agents` · `apps` · `mila-src`

A command runs, held to the chat's folder and reaching public addresses through Mila's proxy when the person allows it. Left: Python's downloader
refuses some sites' certificates (`MxcConformance.md` 7.3), and what a command can do to the screen, the clipboard and other apps through
AppleScript is not measured.

Gate: Python fetches from a public site a browser on that Mac accepts, and a test shows each of the three refused beside the same work
allowed.

`Specifications/Agents/ContainedPrograms.md` section 11

#### On Linux Mila Assistant cannot run a command

`open` · `agents` · `apps` · `mila-src`

The grant's file checks hold on Linux, and `run_command` has no container there. Work: the Linux part of `Agents.MxcProgramContainer`
over MXC's bubblewrap backend, and the environment, shell and program folders. The Project Explorer's git status waits on the same
container. Tested in WSL; the window there is unverified.

Gate: its accepts and refusals match Windows' (`Notebooks/MxcConformance.md`).

`Specifications/Agents/ContainedPrograms.md` section 8, phase 4; decision 16

#### Mila Assistant cannot be installed from the Microsoft Store

`in progress` · `apps` · `distribution`

The package builds, installs and starts. Left:

- the minimum Windows version, set to 1903 where the container may need a later one;
- from the installed package, signed with a test certificate: a model installed into the store `mila-store` and Chat read, and a
  contained command run, since MXC builds each run's profile from the `LOCALAPPDATA` it is given;
- the listing: a privacy policy, an age rating, the GPU requirement, the reason for `unvirtualizedResources`, and the Store's rules on
  generative AI read first; then the submission.

The Mac has the signed download instead. The matching channel for Linux, such as Flathub, is not decided.

`Specifications/Apps/Assistant/MilaAssistant.md` section 9, item 4

#### The guard that gets a model out of a loop is built on Windows alone, and two kinds of loop pass it

`in progress` · `agents` · `apps` · `mila-src`

On Windows repeated lines and repeated calls are seen as they happen and the thought is closed. Left: phase 1's
replays; Mila Assistant's thinking budget per round, set from them; a limit reached asking the person instead of ending the reply; the
guard built and tested on macOS and Linux, its Metal sampler written and not yet built; and two loops it does not catch, counting and
one inside a call's arguments.

`Specifications/Agents/RepetitionGuard.md` sections 9 and 11

#### Mila's file tools write inside a folder's `.git`

`open` · `agents` · `mila-src`

A model wrote `.git/COMMIT_EDITMSG` with `write_file` and ran `git commit --amend`, again and again. A write there can break a repository
or rewrite its history unseen. `GrantFolder::off_limits`, which keeps `.mila` from the file tools and from commands, is the likely means,
with one difference to settle: git run as a command still has to write there.

Gate: on Windows, macOS and Linux a file tool is refused a write under `.git` by any name that leads there, a `.git` that is a file
included, and git run as a command still commits.

`Specifications/Agents/ToolCalling.md` 3.4 · `Specifications/Agents/ContainedPrograms.md` 4.6.1 · `Lib/Src/Agents` (`FileTools`,
`ToolGrant`)

#### A tool call once ran in Mila Assistant's window without the person being asked

`open` · `apps` · `agents`

Seen once, in the first scripted window run (Llama 3.2 3B FP4, `get_weather`): the call ran while the script clicked nothing. Five later
runs each asked, and the first run's files are gone. The code that asked then has been replaced by `askAboutCall`, and nobody has looked
for the fault since. Work: the paths by which a call that must be asked about can run without an answer, read and tested in today's code.

Gate: a test per path by which a call is answered without the person, each showing the rule that allowed it; and a scripted window run of
the same two turns, repeated, in which every call that must be asked about is asked.

`Specifications/Agents/ToolCalling.md` 3.3 · `Specifications/Apps/Assistant/AssistantInterface.md` 5.6 ·
`Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` (`askAboutCall`)

#### What a person agrees to in Mila Assistant leaves out the terms of what it carries

`open` · `apps` · `distribution`

A person accepts Mila's `License.md`, which says nothing of the libraries beside it. NVIDIA's CUDA EULA (v13.5, 1.1.2 item 5) asks that
an application's terms be consistent with its own; Visual Studio's *Distributable Code* terms have asked the same, and the 2026 text has
not been read. Whether the accepted terms name them is a question for counsel. Two more of the same kind:

- **A model's licence** is a name on the first-run card with no way to read its text. Whether *Install* says the person accepts it is
  not decided.
- **Tavily's terms** have not been read for whether a saved conversation may keep search results, as it does today.

Gate: the terms shown before first use are the ones decided for everything the installer carries, a model's licence can be read before it
is installed, and what a conversation keeps of a search is what Tavily's terms allow.

`Apps/Assistant/Session/Src/Settings/Assistant.MilaLicense.ixx` · `NOTICE.md` *What Mila Assistant carries* ·
`Specifications/Apps/Assistant/AssistantOnboarding.md` 4.1

#### Mila Assistant cannot work through a long job while the person is away

`in progress` · `apps` · `agents`

A project's plan is saved in the project, and nothing works through it: its steps have no check and leave no notes, and a run with nobody
there stops at its first command unless commands were allowed for that chat. Work, in order: Mila works through the plan by itself,
checking each step; the person interrupts, pauses or stops it; and it picks up after being cut off. Contained commands run unasked first
(`AssistantInterface.md` 5.6), which waits on the project's history above. On Windows, macOS and Linux.

`Specifications/Apps/Assistant/AssistantMasterSession.md` 4.4 · `Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx`

#### Mila can start a second project for work asked for inside one

`open` · `apps`

Asked inside a project for a plan and its first file, Gemma 4 12B made another project without asking in one of three sessions, and the
work went there. `make_project` is allowed by rule and is not held back while a project is in focus, so only the prompt keeps the work
where the person is. Likely fix: with a project in focus the call is refused unless the person agreed to a new project, as another plan is
refused while one has steps left.

Gate: with a project in focus, no project is made that the person did not agree to, shown by a test of the refusal.

`Specifications/Apps/Assistant/AssistantInterface.md` 5.4 ·
`Apps/Assistant/Session/Src/Implementation/SessionProcess.ChatTools.cpp` (`focusRefusal`)

#### A file changed just as the Project Explorer opens can be missed on Windows

`open` · `apps`

The watcher asks Windows for changes from its own thread, after its constructor has returned, so a file made at once is never said and is
missing from the tree until its folder is read again. `ProjectExplorerTest.AChangeInAnOpenFolderIsSaidWhileTheRootIsWatched` fails every
time on a ReFS drive. Likely fix: the constructor waits until the first request is made. macOS's and Linux's watchers are not checked for
the same.

Gate: the test passes on NTFS and on ReFS, and a change made as soon as the watcher returns is said on all three platforms.

`Specifications/Apps/Assistant/AssistantProjects.md` 4.4 ·
`Apps/Assistant/Session/Src/Explorer/Assistant.FolderWatcher.Windows.ixx`

### A Developer Can Start

#### Compaction waits until a conversation fills its context, not until its model stops being reliable

`in progress` · `agents` · `apps`

Left: it triggers at the depth where the model stops being reliable, which waits
on the context profiles above, their retention and tool-call arms included; and the criterion's own measurement.

Gate: a tool session run past its model's measured reliable depth goes on after compaction with its system instructions still obeyed,
measured by the instruction-retention arm.

`Specifications/Agents/Compaction.md` section 8, decision 3 · `Specifications/Tools/ContextProfile.md`

#### A program that skips Mila's initialization is told its GPU reports no memory

`open` · `agents` · `api` · `mila-src`

`Mila::initialize` is the only thing that discovers the devices, by constructing `DeviceRegistrar`, so a program that skips it gets a
device count of 0 and a planner that refuses with `DeviceDoesNotReportMemory`; Python's `from_store` fails the same way. The registry
cannot import the registrar, since `CudaDevice` imports the registry. The shape discussed: the registry runs discovery once, on first
request, through a function the registrar module installs, leaving `initialize` as configuration only.

Gate: the ten-line program and the Python QuickStart run with no initialization call, and a device that cannot be read is refused naming
why.

**Next:** needs design: when devices are discovered and what `initialize` still does. No spec holds it.

`Lib/Src/Mila.ixx` · `Lib/Src/Dnn/Compute/Registry/DeviceRegistry.ixx`

#### A Python program cannot create an agent, or give one a Python function as a tool

`open` · `binding` · `api` · `agents`

`mila.Agent` projects the agent's contract and its plan, and a Python function registers as a tool under the same gate as a C++ one. The
binding stays consumer-blind and gains no component-level surface, and the per-family sessions stay beside it, since the inference server
runs on them. What the agents API adds to the wheel's size is not measured.

Gate: a program that installs `mila-llm` alone creates an agent, runs a Python tool under its permissions and reads the plan.

`Lib/Bindings/` · `Specifications/Direction/Direction.md` decision 2

#### Neither QuickStart shows a program putting a model to work

`open` · `docs` · `binding`

The C++ one becomes a `FetchContent` project that creates an agent, calls a tool and prints the plan; the Python one moves to
`mila.Agent`. Each keeps a path that builds a network from components. One thing to check on Clang: where CMake's feature table lacks
`cxx_std_23`, the exported target advertises `cxx_std_20` (`Lib/CMakeLists.txt`), and a consumer would compile Mila's modules under it.

Gate: both run from a clean machine with only the documented prerequisites.

`Lib/Samples/QuickStart/` · `Specifications/Direction/Direction.md` section 7

#### Every public surface describes Mila as a reference implementation first

`open` · `docs`

`README.md`, the website, `getting-started.md` and the model cards lead with the v0.20 message, and several use "adaptor". They move to
what Mila is, a library for developers to harness intelligence, written late in the cycle against what the tag ships, in end-user prose and
the site's marketing voice. `.internal/Marketing/Positioning.md` is revised first and the rest from it.

- **The message:** a C++ library for modern transformer architectures; a few models served deeply rather than many thinly; each published
  model with a small set of measured builds; agentic use quality-first on a 16 GB card, with 64K of context as the floor; and a developer
  free to choose their own build.
- **The landing page's four claims** each link to a page that explains the claim fully. *Explicit* and *the type is the configuration* go to
  the Design page, whose text on when quantization happens is out of date. *Validated* gets a page of its own -- what is checked, against
  what, at which precision and length, for every published model -- in place of a "token-for-token" claim wider than the tests. *Fast* goes
  to the performance page below.
- **Each model card** carries its quality measurements, what the recipe holds on 16 GB, and the reasoning for the recipe under its own
  heading.
- **What is wrong today:** `mis-with-claude-code-and-codex.md` announces a `ToolCallParser` and a `MILA_TOOL_CALLING_ENABLED` flag that were
  never built, and gets a dated note; the site's links to `Lib/Samples/QuickStart/Cpp` and its blog's source paths move with the tag.

Gate: no public surface describes Mila as a reference implementation first, or uses "adaptor"; and every landing-page claim links to a page
that states exactly what backs it.

`Specifications/Direction/Direction.md` 5.7 · `Web/` · `README.md` · `getting-started.md` ·
`Lib/Tools/ExportArtifact/ModelCards/`

### Upgrades Keep Your Models

#### Nobody can say which models Mila offers next, which it will drop, or when

`open` · `distribution` · `models` · `docs`

A model that another replaces has a rule, and nothing says when a model earns or loses its place. Work: for every model offered or in the
tree, who it is for, on which card and host memory, what else serves them, and whether it stays, is superseded or goes, and at which
release; the rule a new model is admitted by; and what a person with a dropped model on disk is told.

Already decided: Qwen 3.8 27B is deprecated and gets no new work, its v0.20 FP4 package still loading; Qwen 4 27B, the dense model,
replaces it, and since it has no official release yet, whether this release has it cannot be said -- when it is out, `Vnext.md`'s entry on
it moves here; and Qwen 4 35B-A3B has one build on the hub, `q4_0-q8_0`. Whether every model has one is open. Owed at the tag: the
README, `getting-started.md`, `SPONSORING.md`, the website, the server's harness guide and the binding's README stop offering Qwen 3.8,
and Mila Assistant's setup stops suggesting it.

Gate: the plan is in `ModelDistribution.md`, and `ROADMAP.md`, this file and the model cards agree with it.

`Specifications/Distribution/ModelDistribution.md` · `Specifications/Dnn/Models/ModelFamilyParity.md` section 2

#### A model installed under v0.20 stops loading when Mila is upgraded

`open` · `distribution` · `gemma` · `quantization` · `mila-src`

Each published v0.20 package is read again through v0.21 (`ModelDistribution.md` *Compatibility*):

- `gemma-4-12b-it-fp4` names its feed-forward tensors outside `ffn`, which becomes an alias at load, and keeps its tied table in FP8, which
  becomes a decode path of its own again: row gather, decode matvec and batched head. It is not converted to six-bit codes at load, which
  would quantize twice.
- The Llama packages are refused because their manifests record no position scaling.
- Qwen 3.8's FP4 package: confirmed that nothing it carries changed.

Gate: every model `mila-llm` published at v0.20 loads on this tree as installed and answers a factual prompt in a piped Chat session; and
both images pass their scripted checks, which run on those packages.

`Lib/Src/Dnn/Components/Transformers/Gemma/Gemma.Block.ixx` · `Lib/Src/Dnn/Models/Gemma/GemmaModel.ixx`

#### Models a person installed with v0.20 are not found after an upgrade, because the store has moved

`open` · `distribution` · `apps` · `mila-src`

The store moved from `%LOCALAPPDATA%\Mila` (and `~/.cache/mila`) to the Mila folder's `Store`, and Chat's `chat.json` from the top of
`%APPDATA%\Mila` (and `~/.config/mila`) to its `Chat`. Nothing moves a v0.20 install's models or settings, so an upgrade shows an empty
store and downloads again what is on the disk. Proposed, not decided: the library moves an old store into `Store` on first use, and Chat does
the same for `chat.json`.

Gate: on Windows and Linux, a store and a `chat.json` written by v0.20 are found by v0.21 at its first start, no model is downloaded again,
and a move cut off part way loses nothing.

**Next:** needs design: who moves the old store, when, and what a move cut off part way leaves, in `ModelDistribution.md`.

`Lib/Src/Distribution/Store/ModelStore.ixx` (`resolveStoreRoot`) · `Apps/Chat/Src/Settings/Chat.SettingsResolution.ixx`
(`resolveConfigRoot`)

#### A Mila one release behind the newest build of a model cannot install it

`open` · `distribution` · `mila-src`

A pull refuses when the manifest on `main` needs a newer Mila, even when an earlier commit in the repository holds a build this Mila reads.
Two halves: `publish_model.py` tags the commit it replaces `mila-<major>.<minor>`, after that commit's own minimum, before uploading a
package that raises it; and on that refusal the pull lists the repository's tags and installs the highest one its version satisfies, a query
`IModelHub` does not have.

Gate: against a hub whose `main` needs 9.0 and that carries a `mila-0.21` tag, a pull installs the tagged commit and records it; with no tag
it refuses as it does now.

`Specifications/Distribution/ModelDistribution.md`, *Newer weights, older Mila* ·
`Lib/Src/Distribution/Packaging/ModelManifest.ixx` (`requireCompatibleMilaVersion`) · `Lib/Tools/Publishing/publish_model.py`

#### A user with the Gemma 4 12B FP4 package is never told that a better 12B replaces it

`open` · `distribution` · `gemma` · `apps` · `mila-src`

Nothing in a manifest, the store or Chat can say a model has been replaced. Work: a `superseded_by` hub coordinate on the manifest and the
store record, read and written like `base_model`; `mila-store list`, `describe` and a `pull` of the model name the successor, and so does
Chat where it shows the model; `publish_model.py` commits the field alone to the replaced repository, and its card's first line names the
successor. A superseded model still installs and loads.

Gate: a manifest carrying `superseded_by` is read by this tree and by v0.20.0's reader alike, its minimum unchanged; `list`, `describe`,
`pull` and Chat name the successor for it and say nothing for a model without it; `mila-llm/gemma-4-12b-it-fp4` carries the field and the
card line once `gemma-4-12B-it-q4_0` is published.

`Specifications/Distribution/ModelDistribution.md`, *A model replaced by another* · `Lib/Src/Distribution/Packaging/ModelManifest.ixx` ·
`Lib/Store/Store.ixx`

### Performance Next to llama.cpp

#### The website cannot show how Mila performs next to llama.cpp on the models people run

`in progress` · `perf` · `models` · `docs`

The site's Fast claim is one measurement on an RTX 4070 from before this release's kernels. The design fixes the cells, what makes one fair
and what the page may claim. Left:

- the script runs Llama 3.1 8B and Gemma 4 12B; Llama 3.2 3B needs its Q4_0 GGUF, and the Gemma 4 26B-A4B and Qwen 4 35B-A3B a row each;
- a KV column: it always runs llama.cpp with an FP16 cache, so an FP8-cache cell has nothing to stand beside;
- llama.cpp's batch sizes swept per cell, and what each engine's timer includes stated;
- the data file, the page's tables and graphs drawn from it, and its public copy, measured once on the toolkit the tag ships.

Gate: the script reruns every cell unattended and enforces the design's rules, the site renders every cell from its data, and the landing
page's performance claim links to that page and claims nothing the cells do not show.

`Specifications/Profiling/PerformanceComparison.md` · `Lib/Profiling/Benchmarks/benchmark_comparison.py`

### Mila on Apple Silicon

#### A Mac runs Llama and Gemma 4 12B with its drafter, and their gates on it are not all settled

`in progress` · `architecture` · `quantization` · `mila-src` · `measured`

Left: Llama's FP8 and FP4 tests moved to the decided gate, HuggingFace FP32 on the format's decoded weights, since they still fail on the
old one (`Notebooks/MetalQuantizedWeights.md` 2.3); the drafter checked against HuggingFace, and sampled; and the planner's context, chosen at
99% of a Mac's working set, where the model runs and macOS swaps out everything else.

`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 9

#### The Gemma 4 26B-A4B has never run on a Mac

`open` · `gemma` · `moe` · `architecture` · `mila-src`

Its router and expert bank are built on Metal and checked one operation at a time. Work: the whole model in Q4_0 with the FP8 global cache,
its gate against HuggingFace FP32 and its rates beside llama.cpp's; the bank's grouped prefill, as CUDA has; and the FP8 cache widened inside
attention's tile, where Metal widens it in a separate pass (`gqa_expand_fp8_rows`). It needs a Mac of 24 to 32 GB or more, and the project has
none.

`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 9, Phase 6

#### Nobody has run Qwen 4 35B-A3B whole on a Mac

`open` · `qwen` · `moe` · `architecture` · `mila-src`

Every operation it needs is built on Metal and passes on the tiny reference. Work: the whole model on a Mac with the memory for it, its
logits, its rates and its longest context, and its published draft head loaded there at this size for the first time.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` section 8, *the platforms*

#### A Mac encodes every kernel of every token again, because Metal does not replay a decode step

`open` · `architecture` · `perf` · `mila-src`

CUDA records a decode step once and replays it every token; on Metal `createDecodeRecording()` returns null, so every network calls each step
whole. Each family turns replay on whatever the device, so the first decode of every Metal load also warns that it could not be recorded,
words that mean a real failure on CUDA. Work: a recording on Metal, with indirect command buffers the candidate, and the self-check on the
third decode step as on CUDA; whether a device says it records, or the network tells a null recording from a failed one, is decided with it.

Gate: a replayed step's output is that of running the step whole.

`Specifications/Dnn/Compute/DecodeGraph.md` · `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` 4.4

#### Mila Assistant for the Mac is neither signed nor notarized, so a person who downloads it cannot open it

`in progress` · `apps` · `distribution`

The signed build is written (`npm run build:mac:signed`), the certificate exists, and the two have not been run together. Not looked at:
whether GitHub's macOS runners reach Metal for CI.

Gate: a disk image downloaded in a browser on another Mac opens with no warning, and runs a model in a conversation with its file, web and
command tools held to the grant.

`Specifications/Apps/Assistant/MilaAssistant.md` section 9, item 4

#### Nothing tells a person how to build Mila on a Mac

`open` · `docs` · `build`

`getting-started.md` and the README name only Windows and Linux. Work: the prerequisites (Homebrew's Clang and libc++, Xcode with its Metal
Toolchain, macOS 27), the `macos-clang-release` preset, the build and the first run of Chat; the compiler table's row, the README's platforms,
and which models a 16 GB Mac holds. Not labelled experimental.

Gate: on a Mac with none of the toolchain installed, the written steps alone build Chat and `mila-store`, install a model and get an answer
from it.

**Next:** follows a guide, `getting-started.md`, whose Windows and Linux sections are the shape.

`getting-started.md` sections 1, 3 and 6 · `CMakePresets.json` (`macos-clang-base`)

#### Mila for Python does not build on a Mac

`open` · `binding` · `build` · `distribution`

`Lib/Bindings/Python/CMakeLists.txt` stops a configure without CUDA, and the binding names the CUDA device in three files
(`Mila_py.Runtime.cpp`, `Mila_py.Deployment.cpp`, `Wrappers/Mila_py.Wrappers.cpp`). No wheel is built for Apple silicon. Not labelled
experimental on PyPI's page or in the README.

Gate: `pip install mila-llm` on the M1 Pro opens a session on a published model and generates.

**Next:** needs design: how the binding names its device on each platform, and the wheel for Apple silicon, in `PythonBinding.md`.

`Lib/Bindings/Python/`

#### Nobody can see how Mila performs on a Mac next to llama.cpp

`in progress` · `perf` · `docs` · `measured`

Mila, llama.cpp and MLX have been measured on Llama 3.2 3B, Llama 3.1 8B and Gemma 4 12B on one Mac, by hand and partly before the decode
changes since. Left: a script in the tree that reruns all three, and a page that shows them, by the same method as the CUDA page. No published
surface shows a Mac number.

`Specifications/Notebooks/MetalRates.md` · `Specifications/Profiling/PerformanceComparison.md` · `Lib/Tools/MetalModelTiming`

#### Every Metal kernel launch finds its buffers by address, and a kernel Mila lacks is refused at load, where a CUDA launch is resolved when it is compiled

`in progress` · `architecture` · `perf` · `mila-src`

An operation resolves its kernels when it is constructed. Left: `MetalExecutionContext::dispatch` turns every bound address back into a buffer
and offset under a shared lock, in an autorelease pool of its own, at every launch of every token; a kernel's name is a string formatted from
template arguments, so a missing one is refused when a model loads and not when Mila compiles; and TensorOps' stateless functions look their
kernel up by name at each call. Considered: names fixed at compile time, a Metal tensor carrying its buffer and offset, and one pool a pass.
The most it can win is the GPU's idle time between command buffers, about 2 ms a token on Gemma 4 12B.

`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` 4.3

### Model fixes and parity

A model's own defects, and gaps between the families, the user admitted to this release with no ROADMAP criterion
behind them.

#### Accents, curly quotes and dashes reach Llama, Qwen and GPT-2 in pieces the models were not trained on

`open` · `tokenizer` · `llama` · `qwen` · `mila-src`

The tokenizer's Unicode pattern compiles in no standard `std::regex`, so every build falls back to an ASCII scanner, and two thirds of the
pieces of text holding any non-ASCII character differ from HuggingFace's. The fix is PCRE2, RE2 or a hand-written Unicode scanner, which makes
it a decision about a dependency as much as about the tokenizer. Qwen also has no NFC stage; measure what that leaves once the pattern is
exact, not before.

Gate: `BpeTokenizerLlama32` and `BpeTokenizerQwen`'s agentic-text tests gain a non-ASCII part and match HuggingFace's ids on it.

`Lib/Src/Data/Tokenizers/Bpe` (`BpePreTokenizationMode.ixx`, `BpeTokenizer.ixx`) · `Specifications/Dnn/Models/ModelFamilyParity.md` 8.2

#### The inference server gives the Gemma 4 26B-A4B about a third of the context Chat gives it on the same 16 GB card

`open` · `gemma` · `apps` · `binding` · `measured`

Chat and Mila Assistant choose the KV cache with `chooseDeployment`, which takes FP8 for this model and plans 75,776 tokens on the RTX 5060
Ti. The server and the Python binding hold it in BF16 unless told otherwise and load it at 27,648, under half of the 64K set as the minimum
for agentic work, where Claude Code's first request alone is about 20,400. A person has to know to set `MILA_KV_CACHE=fp8`. That the two do
not choose was written down with the rule, with no reason given.

Gate: at its defaults the server loads each published model at the context Chat plans for it on the same card, and a KV cache the person names
is kept.

**Next:** needs a decision: whether the server and the binding use the library's choice, in `Deployment.md` 12.11.

`Specifications/Deployment/Deployment.md` 12.11 · `Apps/Server/src/mila_llm_server/config.py` (`kv_cache`) ·
`Lib/Bindings/Python/Mila_py.cpp`

#### The Python binding and Mila's context measurements cut a Gemma tool result down to one field, where Google's template gives the model the whole text

`open` · `gemma` · `apps` · `mila-src`

`formatToolResponse` parses a JSON envelope and keeps one output field, for the sake of Codex's, where the template renders the text whole.
The agents, Chat and the inference server render through `GemmaChatProtocol`, which does as the template does; the binding's wrappers and
`Tools/ContextProfile` still cut. The cut belongs in the server's wire work, for the one client that needs it, if it is needed at all.

To check with it: a turn that carries both text and calls, which Codex and Claude Code send, renders its text again after the results and
starts the reply outside any turn. Mila's port matches the template; whether Google's own serving does this, and whether moving or dropping
the text helps Gemma, is not known.

**Next:** needs a decision: whether anything still needs the cut, or it goes.

`Lib/Src/Dnn/Models/Gemma/Gemma.Protocol.ixx` (`formatToolResponse`) · `Lib/Bindings/Python/Wrappers/Mila_py.Wrappers.cpp` ·
`Lib/Tools/ContextProfile/ContextProfile.ixx`

#### Gemma 4 12B's greedy reply changes early with its drafter on the RTX 4070

`open` · `gemma` · `mila-src`

The test holds drafted and plain greedy tokens equal for 256 tokens. It passes on the RTX 5060 Ti and fails on the RTX 4070, where they part at
token 104, at a near-tie that card's arithmetic rounds the other way. Left: what the test should hold a drafted reply to at a near-tie, so that
it passes on both cards and still fails on a real defect.

`Specifications/Dnn/Models/Gemma/Gemma4Mtp.md` 4.7 · `Lib/Tests/Dnn/Models/Gemma/Gemma.DraftModel.Cuda.cpp`
(`Gemma4_12B_GreedyGenerationIsUnchanged`)

#### Gemma 4 12B in BF16 strays ten times further from HuggingFace at two positions near its sliding window, on CUDA and on a Mac

`open` · `gemma` · `measured`

Positions 1011 and 1049 are about 3e-1 from HuggingFace FP32 on CUDA, every other at most 3.4e-2, and no argmax changes. On a Mac a change in
the order of float sums alone moves the first of them in and out of the bar, so both look like positions where BF16 magnifies any rounding
rather than a defect in either backend. Left: the activation ranges at those positions, which show what makes them sensitive.

`Specifications/Notebooks/MetalGemma.md` · `Lib/Tests/Dnn/Models/Gemma/GemmaModel.HuggingFaceReference.Cuda.cpp`
(`Q4_0_AcrossTheWindowEdge`)

#### Qwen 4 writes a yes or no argument as `True`, and the call is refused

`open` · `qwen` · `agents` · `mila-src`

An argument is read as JSON, where only `true` is a boolean, so `True` arrives as a string and the call is refused. Qwen's own template writes
`true`; the capital form is likely the model echoing a tool's description. To decide: whether the reader takes `True` and `False` for a
parameter the schema makes a boolean. It sees no schema today.

Gate: a call whose boolean is written `True` runs with the value it means, and a parameter that is text keeps the word `True` as text.

**Next:** needs a decision: whether the reader takes `True` and `False`.

`Lib/Src/Dnn/Models/Qwen/Qwen.Protocol.ixx` (`typedParameterValue`)

### Internal fixes

Defects in the library the user admitted to this release with no ROADMAP criterion behind them.

#### A load can take more of the card than its plan priced

`open` · `models` · `mila-src` · `measured`

Seen on Qwen 3.8, where a plan with a 26 MiB margin left the card with nothing free. Two device allocations are known to sit outside every
price: `CudaExecutionContext`'s decode position and its prefill key bounds, each made by its own `cudaMalloc` on first use, and a small
allocation can cost a whole granule. Work: Qwen 4 35B-A3B and Gemma 4 12B measured the same way, any gap attributed, and every allocation a
load or a decode step makes brought under the plan's price.

Gate: free memory after a load and the first decode steps is at least the margin the plan states, on both models; `PlanEqualsBuild` covers the
context's own allocations.

`Specifications/Dnn/Models/ModelFamilyParity.md` 8.3, Q4 · `CudaExecutionContext.ixx`

#### The FP8 batched path rounds every weight before it scales

`open` · `quantization` · `llama` · `mila-src`

`dequantize_fp8_to_bf16_kernel` stores `fp8 * scale` as BF16, so every staged weight is rounded before the GEMM, where the decode matvec
multiplies exact values and scales once, in FP32. Llama's FP8 packages still take the path. Decided: scale after the dot product.

Gate: a Linear-level test against exact FP64, and `Gemma.LogLikelihood.Cuda.cpp`'s window bound set back from 2e-3 to 1e-3.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Fp8Prefill/CudaFp8Prefill.cu` · `Specifications/Dnn/Models/ModelFamilyParity.md`
8.2, G1

#### A model under a Windows path with characters outside the ANSI code page cannot be opened

`open` · `distribution` · `build` · `mila-src`

`WeightsReader`, `SafeTensors`, `LocalDirectoryHub` and `TokenSequenceLoader` open files with `std::fopen( filepath.string().c_str(), ... )`,
which on Windows converts to the ANSI code page. The store lives under `%LOCALAPPDATA%`, so a user whose profile name has such characters
cannot load any model. Read from the code, not reproduced. The fix opens by `path::c_str()` without an `#ifdef` in a module; `SafeTensors` and
`TokenSequenceLoader` can take `<fstream>`, and `WeightsReader` keeps its positioned reads.

Gate: a model installed under a store path with characters outside the code page loads.

**Next:** ready to fix.

`Lib/Src/Dnn/Serialization/` · `Lib/Src/Distribution` (`LocalDirectoryHub`) · `Lib/Src/Data/Loaders/TokenSequenceLoader.ixx`

#### The published binaries and images are built on CUDA 13.3, and v0.21.0 is to ship on 13.5

`in progress` · `build` · `ci` · `distribution`

The tree declares 13.4.3 everywhere and the PC has 13.5.1. Work, as one move: every site RELEASING's toolkit paragraph names, and the docs that
name the minor, to one 13.5 patch, once Docker Hub carries its images; every preset reconfigured on it; the wheels and images built and
verified; `getting-started.md` saying the driver a 13.5 image needs, since the container toolkit refuses an older one; and the published rates
and the specs' cuBLASLt findings measured again, once, on the patch that ships.

Gate: every image `publish-image.sh` pushes is built from that patch and passes `verify-image.sh`; the wheels are built on it and pass the
clean room; no document declares another toolkit except RELEASING's records of earlier wheels.

**Next:** follows a guide, `RELEASING.md`'s toolkit paragraph, which names the sites that move together.

`RELEASING.md`, the toolkit paragraph · `Docker/` · `Publishing/pypi/build-wheel-windows.ps1` · `.github/workflows/build-pipeline.yml`

#### Releasing Mila is still a day of manual steps, and the release script stops before anything is published

`open` · `ci` · `build` · `distribution`

`release.py` builds and verifies a release from an export in nine unattended stages, and sets the version, merges and tags locally. It does not:

- build the server's wheel, or a Linux clang build with the full suite, so a patch tag builds nothing;
- publish: the TestPyPI upload and the wait for its index, PyPI, Docker Hub behind a real approval, the Hub overview, the tag push, the
  GitHub Release and Discussion, and the site's dispatch;
- stage the exact files, verify them and promote them; step 1 validates a `.devN` snapshot and step 8 ships a different build.

`ReleaseAutomation.md` is a draft with its section 8 decisions open.

Gate: v0.21.0 is released by the script, from one command, with the maintainer's approvals the only manual steps.

`Publishing/release/release.py` · `Specifications/Publishing/ReleaseAutomation.md` · `RELEASING.md`

#### The deployment types repeat their namespace in their names

`open` · `api` · `mila-src` · `breaking`

`Mila::Deployment::DeploymentPlan`, `DeploymentPlans`, `DeploymentRequest`, `DeploymentRefusal` and `DeploymentRefusedError` drop the prefix.
v0.21 is the release that first publishes them, so renaming before the tag costs no user a migration. `DeviceReading` is not part of this: its
name waits on `Deployment.md` 12.5 (`Vnext.md`).

Gate: the types, the bindings' projection and `Deployment.md` use the short names.

`Lib/Src/Deployment/`

#### A 64-bit sampling seed keeps only its low 32 bits

`open` · `mila-src`

`reseed( std::uint64_t )` narrows to what `std::mt19937::seed` takes, so seeds 2^32 apart -- and OpenAI's -1 and 4294967295 -- give the same
stream while the API says each is a different seed. A `std::seed_seq` of both halves would keep all 64.

`Specifications/Dnn/Samplers/TokenSampling.md` 4.3 · `Lib/Src/Dnn/Samplers/TokenSampler.ixx` (`reseed`)

#### A greedy reply through the inference server can depend on the request before it

`open` · `mila-src` · `binding` · `apps`

Reusing a cached prompt prefix rounds a prompt differently from a whole prefill. A seeded call prefills whole for that reason, and an unseeded
greedy request still reuses, so at a near-tie its reply depends on what the server ran before. Not checked: how often greedy flips on real
prompts, and so whether greedy calls should prefill whole too.

`Lib/Bindings/Python/Wrappers/Mila_py.Wrappers.cpp` · `Specifications/Dnn/Core/Generation/PromptCaching.md` section 5

#### Library doc comments still describe the retired operation registry and the removed operation bases

`open` · `docs` · `mila-src`

The runtime `OperationRegistry` is retired and no `UnaryOperation`, `BinaryOperation` or `PairedOperation` class exists, but the Doxygen of
Residual, Softmax, Lpe, SoftmaxCrossEntropy, Gelu and others still says they use them. The bounded part of `Vnext.md`'s "Public Doxygen still
describes a world that was refactored away".

Gate: a grep of `Lib/Src` for the registry and the three bases finds only `Mila.ixx`'s record that they are retired.

**Next:** ready to fix.

`Lib/Src/Dnn/Components/` (`Residual.ixx`, `Softmax.ixx`, `Lpe.ixx`, `Gelu.ixx`, `SoftmaxCrossEntropy.ixx`)

#### Code retired under the old keep-it-in-the-tree rule still sits in the tree

`open` · `mila-src` · `build`

Retired code is deleted and git history is the archive. Whole files, out of the build: `Gqa.Decode.Bf16.cu`, `Gqa.Flash.Wmma.cu`,
`Gqa.Flash.Bf16.cu`, `CudaRopeOp.Cache.ixx`, `MLP.Dispatch.ixx`, and the tests `CudaRopeOp.Calculated.Cuda.cpp` and
`Gemma.DelegatedFeedForward.Cuda.cpp`, with their commented-out entries in `Lib/CMakeLists.txt` and `Lib/Tests/CMakeLists.txt`. Retired
functions inside live modules: `pack_qwen.py` and `artifact.py` in `Tools/Quantization`. Specs that cite a retired file as a reference are
reread when it goes.

**Next:** ready to fix.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/`

#### A consumer build on Clang warns that a random-fill operation uses a cudaMalloc local to another translation unit

`open` · `mila-src` · `build`

`fill_uniform` and `fill_normal` instantiate `cudaMalloc<float>`, the CUDA runtime header's template, which the module's global fragment
declares, and Clang 22 gives four `-Wreference-tu-local-entity-in-other-tu` warnings. Not checked: whether it is only a warning or a real ODR
hazard.

**Next:** needs a check: whether the warning is a real hazard.

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Random.ixx`

#### Three Gemma 4 26B-A4B tests fail instead of skipping when its BF16 weights are a partial file

`open` · `gemma`

A conversion crashed and left a 32 KB weights file, and the tests run whenever the file exists. Work: the 26B's BF16 weights converted again;
the three tests skip, naming the reason, when the file is not complete; the Gemma converter writes beside its destination and renames on
success; and `ShardedCheckpoint` reads each tensor at its offset, since `safe_open` could not map Google's 49.9 GB shard. Not known: why the
converter crashed (0xC0000005).

Gate: the full suite passes with the 26B's BF16 weights absent, partial and complete, and a conversion killed part way leaves no file at its
destination.

**Next:** ready to fix.

`Lib/Tests/Dnn/Models/Gemma/GemmaModel.MixtureOfExperts.Load.Cuda.cpp` · `Lib/Tools/Converters/`

#### The inference server logs a client's dropped connection on Windows as an error with a traceback

`open` · `apps`

asyncio's Windows proactor loop reports a peer that reset an idle keep-alive connection as `Exception in callback
_ProactorBasePipeTransport._call_connection_lost()`, and the next request is served normally. Not checked: whether uvicorn's own loop setting
or a handler for that one exception removes it, and whether it appears on Linux.

Gate: a client that resets an idle keep-alive connection leaves no error and no traceback in the server's log, and an exception in a request
still logs one.

**Next:** needs a check: whether uvicorn's loop setting removes it, and whether Linux shows it.

`Apps/Server/src/mila_llm_server/app.py`

#### Zeroing part of a tensor on CUDA writes past the part, and can run past its memory

`open` · `mila-src`

The byte count is `getStorageSize()`, the whole buffer's, while the destination starts at the view's offset, so a view at offset k zeroes k
elements past the buffer's end. Read from the code, not run on CUDA; the same line failed a test on Metal. Whether any caller zeroes a view,
and whether `getStorageSize`'s other callers make the same mistake, has not been looked at.

Gate: a test zeroes a view in the middle of a tensor on CUDA and finds every element outside it unchanged; each other caller of
`getStorageSize` is read for views.

**Next:** ready to fix.

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Zero.ixx`

#### Destroying a token loader can hang the program for good

`open` · `training` · `mila-src`

`~TokenSequenceLoader` sets `stop_` and notifies without holding the mutex, so both can fall between the producer's check of `stop_` and its
untimed wait: the notify is lost and `join` never returns. A full suite once stopped there for two and a half hours; the cause is read from
the code, not reproduced. The constructor's error path sets it the same way. Beside it, a test sets `max_queue_size`, which the loader no
longer reads: the field goes, or the test does.

Gate: `stop_` is written under the mutex the producer waits with, and the loader's tests pass a thousand repeats.

**Next:** ready to fix.

`Lib/Src/Data/Loaders/TokenSequenceLoader.ixx` · `Lib/Tests/Data/Loaders/TokenSequenceLoader.cpp`

#### The commit check passes when `Version.txt` is empty

`open` · `ci`

"The release version is written consistently" compares the published sites with each other and reads `Version.txt` only under `--expect`.

Gate: the check refuses a `Version.txt` that is empty or is not a version.

**Next:** ready to fix.

`Publishing/hooks/commit_checks.py` · `Publishing/release/version_sites.py` (`command_check`)

#### Two Mila programs can take the same card, and the second is given whatever memory is left

`open` · `architecture` · `apps` · `mila-src`

A second program gets a shorter context, or a refusal about memory that does not name the cause, and the two slow each other. Decided: a card
has one owner, first come first served, and a second program is refused at once with the owner named. Open, among others: how a claim ends when
a program crashes, on Windows, macOS and Linux.

Gate: `Deployment.md` 3.7, H5, on each platform, and a program killed while it owns a card leaves the card free.

`Specifications/Deployment/Deployment.md` 3.7, 12.12 · `Lib/Src/Deployment/ModelHandle.ixx`
