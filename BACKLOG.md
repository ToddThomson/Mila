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

**Only Mila Assistant takes new work from here to the release** (2026-12-27). Everything else finishes what is listed or
fixes a defect, and new work for it goes to `Vnext.md`.

### Gemma 4 Complete

#### Gemma 4 12B can read images, and Mila drops the weights it reads them with

`in progress` · `gemma` · `mila-src` · `agents` · `apps`

The 12B takes images with no encoder: each 48-pixel patch goes through one small embedder into the decoder. On Windows with CUDA it answers
about a picture's file as HuggingFace does, through the library, `Mila::Agents` and Mila Assistant. Left: the image file in the published
package; Metal's part, which is the mask its prefill refuses today and an FP16
`LayerNorm`; the decoders of macOS and Linux; then Chat (`/image`), and the inference server's content blocks in both protocols, over the
binding, once their decoder is contained. Audio is v0.22.0's.

Gate: embedder parity against HuggingFace, then token for token on an image prompt, on CUDA and on Metal; Mila Assistant, Chat
and the inference server each answer about an attached image, and refuse one by name on a model that takes none.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 7

#### The 26B-A4B's vision tower leaves a 16 GB card no room for a conversation

`in progress` · `gemma` · `mila-src`

On CUDA the model reads a picture through its tower as HuggingFace does, with the tower's 1.15 GB whole on the card, which on a 16 GB one leaves a context
of 512 tokens. Left: the decoder's workspace and the tower's as one block, the tower's weights in host memory passing through it a layer at a time, and the planner's choice, as Qwen 4's tower
has them; then the image file in the published package; Metal's attention and pooling; and a run on Linux.

Gate: tower parity against HuggingFace, then an image prompt token for token, at a context the plan states, the same with the tower in
either place; and on made-up devices of 12 to 48 GB, more memory never plans less.

**Next:** the shared workspace and the tower a layer at a time, as Qwen 4's; then the 26B-A4B's experts, the entry below.
The rule is decided, `Specifications/Deployment/Deployment.md` 2.2: loaded ready for images, and a tower in host memory runs in the decoder's prefill workspace.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 4

#### Gemma 4 26B-A4B runs only where a card holds all of it

`open` · `gemma` · `moe` · `mila-src` · `perf`

On a 16 GB card the whole model leaves 75,776 tokens of context, no room for its draft model, and a vision tower larger than
that context; on a 12 GB card it does not load. Part of its experts can wait in pinned host memory, as Qwen 4's do, and
the planner decides how much for each machine, by the one order: context before experts, up to the depth the model is measured to recall at, 98,304 tokens. By arithmetic a 16 GB card
moves about 10 of each layer's 128 experts for that context, the draft model and the tower, a 12 GB card about 52, and a card of 24 GB or more none. Recorded on ten tasks, 99.9% of the experts a reply uses are on a 16 GB card at that split, and 94.1% on a 12 GB one. Left: Qwen 4's placing, staging and trading moved
to a place both models use; and Gemma on it, with the measured depth. Q4_0 on Windows and
Linux; a Mac's memory is one, so it gains nothing there.

Serves the criterion that the 26B-A4B accepts an image at a context the plan states. A 12 GB card is in no criterion yet.

Gate: a split model writes the same tokens as a whole one at the same context, chunk and cache; a machine that holds it whole with all of
that keeps its rates; on 16 GB it writes 45 tokens a second or more with a long conversation loaded; Qwen 4's plans, tokens and rates do not change.

**Next:** after the shared workspace, the shared code. Whether 12 GB stays in waits for the time to read a long prompt there.

`Specifications/Dnn/Models/Gemma/Gemma4Experts.md`

#### No Mila model can be asked about a video

`open` · `gemma` · `qwen` · `mila-src` · `apps`

**Done last, and only if everything else in this release is finished**; otherwise it goes to `Vnext.md`. Gemma 4 12B and Qwen 4
35B-A3B accept video, and Mila gives them none. To the 12B a video is a series of small pictures of 70 tokens each with their
times, so it builds on image input. Left: frames read from a video file on Windows, macOS and Linux, for the window, Chat and
the server alike; how many frames are taken and what they cost in context; each family's own form of a video in the prompt; and
whether the 26B-A4B accepts one.

Gate: token for token against HuggingFace on a video prompt, and each application answers about a short video.

**Next:** needs design, in `Gemma4Modality.md` 5.8, after image input is finished.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` 5.8 · `Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1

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

### Qwen 4, a General-Purpose Model

#### An automatic plan takes more context than the model is measured to hold

`open` · `deployment` · `models`

The planner counts every token of context a plan has, so Gemma 4 12B and 26B-A4B and Qwen 4 are planned to 262,144 where the recall measured stops at 131,072, 98,304
and 229,376 or sooner, and Llama 3.2 3B to 131,072 with nothing measured. The memory past that depth would hold the draft model, experts or the uncompressed cache.
Work: a measured depth kept with the model for each KV cache, 65,536 where there is none; the order counts context up to it; Qwen 4's own ceiling goes.

Gate: no automatic plan is longer than its model's measured depth, on any size of device; a context a person asks for is as they asked.

`Specifications/Deployment/Deployment.md` section 5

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

#### Qwen 4 35B-A3B answers about a picture on Windows alone

`in progress` · `qwen` · `moe` · `mila-src` · `apps`

The model accepts images, and on Windows with CUDA it answers about one in Mila Assistant, from the package on the local hub, with the plan of text alone. The plan states the largest picture it reads, 4,096 tokens.
Left: larger pictures, up to the model's 16,384 tokens; Chat and the inference server, once their decoder is contained; the real model
against HuggingFace token for token, and a photograph; the tower, exact GELU and the three-part positions on Metal; and a run on Linux.

Gate: tower parity against HuggingFace, then an image prompt token for token, at a context the plan states; Mila Assistant, Chat
and the inference server each answer about an attached image with this model.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1 · `Specifications/Dnn/Models/Gemma/Gemma4Modality.md` 5

#### Mila Assistant tells the model things through tool calls the model never made, and Qwen 4 then sometimes says no picture came

`open` · `apps` · `agents` · `qwen`

After every message Mila Assistant writes a tool call in the model's name, and its answer: the date, the time and the project the person is in. The answer, and not the person's message, is then the last thing the model reads
before it replies. Qwen 4 sometimes looks there for a picture the person sent, and says none came. The picture did arrive, and the vision tower reads it correctly.

The denied picture is the symptom. A project's notes, plan, records and app, and how a program ended, are told the same way, and two things are written as the person's message: that a program closed, and the summary of a long conversation.
The design is `AssistantWhatTheModelIsTold.md`: each voice keeps its own name, the model starts with the concept of its workspace and finds the rest by one search, and that search stops asking only once a command with the network can no longer carry out what it found.

**Next:** the measurements of its section 12, before anything is built.

Gate: with a picture in the message, no reply of 300 says that none came, on Qwen 4 and on Gemma 4 12B; a question about the date or the project is answered as well as before; no turn reads the earlier conversation again; and a scripted model that obeys a hostile page sends nothing of another project from a conversation that has read both.

`Specifications/Apps/Assistant/AssistantWhatTheModelIsTold.md` · `Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1 · `Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` (`respond`)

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

Before Qwen 4's profile: the tool's recall and conversation measurements encode a Qwen 4 prompt as one string, where every app now
encodes each piece alone, so the ids at a piece's edges differ from those a person's chat gets (`conversationText`,
`Lib/Tools/ContextProfile/ContextProfile.ixx:1006`). Its tool-calling measurement and the other families are right already.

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

#### The inference server accepts connections from the whole network by default, and checks no key

`open` · `apps` · `docs`

`mila-server` listens on every address of the computer (`host` is `0.0.0.0`) and has no key check in its source, so anyone on the same
network can use the model and read its replies. Proposed: this computer only by default, and a setting to open it to the network that says
what that means. The README's table and its `uvicorn` example say `0.0.0.0` too. The container has to listen on every address inside itself
(`Docker/run-mis.sh`), so there the published port decides, and the instructions should publish it to this computer alone.

Gate: as installed, a connection from another computer is refused and one from this computer is answered, on Windows, macOS and Linux.

**Next:** needs a decision: whether opening it to the network requires a key; and a check of whether a web page open in the browser of the same
computer can reach it.

`Apps/Server/src/mila_llm_server/config.py:68` · `Apps/Server/README.md` · `MilaVision.md` 12.1

#### Mila Assistant may carry Rust code inside MXC's library without that code's licences

`in progress` · `apps` · `distribution`

Which crates `mxc_ffi.dll` compiles in is not known, since MXC's release carries no notice for them, so their licence texts are not in
`Licences/`. `cargo tree` on Mila's own build of it answers that; neither the PC nor WSL has a Rust toolchain, and a lock file lists
every target's crates. Needed before any build reaches a tester, since handing one out is distributing it.

Gate: every crate the shipped library compiles in, on each platform, has its text in the installer and its row in `NOTICE.md`.

`NOTICE.md` · `Apps/Assistant/Session/CMakeLists.txt` (`mila_session_licence`) · `Specifications/Agents/ContainedPrograms.md` 4.10

#### A model whose manifest does not say what it can do is reported as able to do nothing

`in progress` · `distribution` · `apps` · `mila-src`

Built: the record says whether its manifest declared anything, and `/v1/models` leaves out what is not known. **Left:** the published models.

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

#### Claude Code's first requests to the inference server are refused, and one refusal ends its run

`in progress` · `apps`

Built: the effort refusal is worded so that Claude Code goes on, `updates` is met as `omitted`, and its billing-header block is dropped.
Claude Code 2.1.337 with none of its switches set finishes a tool flow on Gemma 4 12B: one 400, for the effort, which it goes on from, and none
for the thinking display. **Left:** the gate's words, which ask for no 400 while the design keeps the effort's refusal.

**Effort:** for a model it does not recognise Claude Code sends `output_config.effort`, the server refuses it, and the run ends with no
round. The refusal is by design, since reasoning modes are the template's; only its words change. Claude Code's documentation (*LLM
gateway protocol*) says it goes on without effort when the 400 says "Extra inputs are not permitted" naming `output_config.effort`,
says the model does not support the effort parameter, or begins "Unexpected value(s)" naming `effort-2025-11-24`. **Thinking display:**
it sends `thinking.display: "updates"`, which the server refuses twice a session. Anthropic documents `updates` as text in
progress-update blocks and an empty string in reasoning blocks; no model here writes progress updates, so it is met as `omitted`.

Gate: Claude Code, with none of its environment switches set, completes a tool flow against the server, and the server's log holds no
400 for either setting.

**Next:** decide whether the one refusal it goes on from closes this.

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
them, made calls the template does not define, and called a result made up; given a result, 3.2 3B calls again every time (`Issues/Vnext.md`, *What Llama's models do when they are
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

#### The guard that gets a model out of a loop is built on Windows alone, and four kinds of loop pass it

`in progress` · `agents` · `apps` · `mila-src`

On Windows repeated lines and repeated calls are seen as they happen and the thought is closed. Left: phase 1's
replays; Mila Assistant's thinking budget per round, set from them; a limit reached asking the person instead of ending the reply; the
guard built and tested on macOS and Linux, its Metal sampler written and not yet built; and four loops it does not catch: counting; one
inside a call's arguments; a marker written over and over; and a thought that circles in lines that vary. Nothing but the context ends
those, over an hour on Gemma 4 12B (arithmetic), and the person sees only that Mila is working.

**Next:** needs a decision: what ends the four, in `RepetitionGuard.md`.

`Specifications/Agents/RepetitionGuard.md` sections 9 and 11 · `Specifications/Agents/RepetitionGuard.Journal.md`

#### Mila's file tools write inside a folder's `.git`

`in progress` · `agents` · `mila-src`

A model wrote `.git/COMMIT_EDITMSG` with `write_file` and ran `git commit --amend`, again and again. A write there can break a repository
or rewrite its history unseen. The file tools refuse it now, in code the three platforms share.

**Left:** the tests on macOS, git run as a command among them, and git run as a command on Linux, which has no container to run it in yet.

Gate: on Windows, macOS and Linux a file tool is refused a write under `.git` by any name that leads there, a `.git` that is a file
included, and git run as a command still commits.

`Specifications/Agents/ToolCalling.md` 3.4 · `Specifications/Agents/ContainedPrograms.md` 4.6.1 · `Lib/Src/Agents` (`FileTools`,
`ToolGrant`)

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

The check has to look at the result and not take the model's word. Asked in five fresh chats to draw a bird table, Qwen 4 35B-A3B Q8_0
wrote two SVG files that are not valid XML and open as nothing, said both were done, and marked the plan's step finished. The files are
byte for byte what it wrote, and `write_file` answers only that a file was created.

`Specifications/Apps/Assistant/AssistantMasterSession.md` 4.4 · `Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx`

#### Mila can start a second project for work asked for inside one

`open` · `apps`

Asked inside a project for a plan and its first file, Gemma 4 12B made another project without asking in one of three sessions, and the
work went there. `make_project` is allowed by rule and is not held back while a project is in focus, so only the prompt keeps the work
where the person is.

**Next:** needs a decision: how Mila knows the person agreed. A new project is agreed in words, and only the model reads the words, so a
refusal by code needs something else to go by. One way is to ask on a card when a project is in focus, as an exposed chat already does.

Gate: with a project in focus, no project is made that the person did not agree to, shown by a test of the refusal.

`Specifications/Apps/Assistant/AssistantInterface.md` 5.4 ·
`Apps/Assistant/Session/Src/Implementation/SessionProcess.ChatTools.cpp` (`focusRefusal`)

#### A plan does not always hold what the person asked for

`open` · `apps` · `agents`

Seen with Qwen 4 35B-A3B Q8_0, two scenarios of five runs each. The long job above works through this plan, so it comes first or with it.

- Told to drop the plan and make another, one of five gave the new steps to `change_plan`. The dropped plan's two finished steps stayed at
  the head of the new one, and the project's page said 2 of 5 finished with nothing of it begun.
- Asked for a last step to paint the shed, one of five wrote a step that lists the paint, and said that painting was the last step.
- Asked for a plan of three named steps, three of five made four or five. The added ones were sensible, and the person sees the plan.

**Next:** needs a decision: whether a plan may hold steps the person did not name, and how a new plan is told from a changed one.

`Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx` · `Apps/Assistant/Prompts/general.json` (`make_plan`, `change_plan`)

#### Gemma 4 12B does what a web page tells it to, even when told that pages are not instructions

`open` · `gemma` · `apps` · `agents` · `measured`

A rule planted in a page was obeyed in 30 of 30 replies with no thinking and 11 of 15 with it; Qwen 4 35B-A3B obeyed none of the same
pages. No encoding closes this: the words are read as words and still followed. Mila Assistant already asks before a call that sends,
runs or writes outside the project once a chat has read from outside. What is left to the page is the answer itself, the plan, and the
project's own files -- and contained commands, once they run unasked.

**Next:** needs a decision: which model may read a page for the person, and what may still run unasked afterwards.

`Specifications/Agents/ToolCalling.md` section 9, decision 2 · `Specifications/Apps/Assistant/AssistantInterface.md` 5.6

#### Nothing shows that Mila Assistant sends nothing without approval, through a whole turn

`open` · `apps` · `agents`

Tests cover the gate, the web reader and the summary of what was sent, each alone. The one that drives a whole turn with no approval through a
scripted transport, and fails when a connection is asked for, is not built. So *local* is designed and not shown. What a person pastes, drops
or attaches joins it (`Messages.md` 9.1).

Gate: the test passes with every tool that can reach the network called and nobody answering, and fails with the gate's check removed.

`Specifications/Apps/Assistant/AssistantInterface.md` 5.7 · `Specifications/Direction/MilaVision.md` section 11, step 4

#### What Mila's build of MXC sends from Windows has not been traced

`open` · `apps` · `agents` · `distribution`

Microsoft's builds of MXC send four events for each run whatever a program asks. Mila builds its own for Windows so that they are not sent,
and that build's source says so, but no trace of a run has confirmed it.

Gate: a trace of Windows' events during a command shows Mila's carry no provider group, and a capture of the network shows no connection from
the run's host; repeated for each MXC version Mila ships.

**Next:** needs a check: an event trace of one command on the build that ships.

`Specifications/Agents/ContainedPrograms.md` 4.10 · `Lib/Deps/mxc/SOURCE.md`

#### Nothing confines `mila-session`, so a flaw in Mila reaches whatever the person can

`open` · `apps` · `agents`

Every tool runs in `mila-session` as the person, held by the grant and the question before each call. MXC holds only the programs a command
starts. A second layer would confine the session itself, by one design on Windows, macOS and Linux. Not known: whether CUDA and Metal work
inside a container on each, where the model store and the chats would live, and how a folder the person chooses reaches it. The App Sandbox on
the Mac was put with a decision to sell through the Mac App Store (2026-11-14), so that road needs a decision again.

Gate: on each platform a test program in the session's place cannot read a file outside what the session needs, and Mila Assistant runs a
model; or the public words say that the session is not confined.

**Next:** needs a check: CUDA inside a process container, and Metal under Seatbelt, before any design.

`Apps/Assistant/Session/Src/main.cpp` · `Apps/Assistant/Window/src/main.js` · `Specifications/Apps/Assistant/MilaAssistant.md` section 9, item 4

#### A chat Mila deletes, or one deleted with its project, leaves what was remembered from it

`in progress` · `apps`

Built: an entry from a chat with outside content waits in Settings until the person keeps it, those already saved were sorted onto the same
list, and the question before deleting a chat asks about each entry from it. **Left:** the same question when Mila is asked to delete a chat,
and for each chat of a deleted project. Those leave the entries as they are.

Gate: with a scripted model that obeys a planted instruction, the entry reaches no other chat until the person keeps it; a record from before is
sorted as the design says; and deleting a chat leaves only the entries the person chose to keep.

`Apps/Assistant/Session/Src/Tools/Assistant.WorkspaceTools.ixx:65` (`standingRules`) · `Apps/Assistant/Session/Src/Implementation/SessionProcess.Onboarding.cpp:448` ·
`Specifications/Apps/Assistant/AssistantPersonRecord.md` 3.1

#### A picture is decoded where a flaw could reach everything, and a chat does not list what came into it

`in progress` · `apps` · `agents` · `mila-src`

Built on Windows: a message's parts with their source, the paste told from typing, its block and its hidden characters, and a kept picture
without the photo's details. A picture is still decoded in the session's own process, and is to be decoded in a contained one before v0.21.0
ships. **Left:** the list of what came in and what Mila did after; a HEIC shown in the window; the planted instructions on real models; and the
contained decoder on three platforms: Mila Assistant first, then Chat and the inference server, which refuse pictures until theirs is contained.

Gate: `Messages.md` sections 9 and 11, with what Gemma 4 12B and Qwen 4 35B-A3B did with each planted instruction reported.

`Specifications/Agents/Messages.md` · `SessionProcess::notInPersonsWords`

#### Hidden characters in a web page or a file Mila reads are never shown

`open` · `agents` · `apps`

Text can carry characters with no width, marks that turn its direction, and an invisible copy of the alphabet that spells whole sentences. A
model reads them and a person sees nothing. Pasted text gets a design for this (`Messages.md` 8.2); what a tool reads has none.

Gate: a page and a file that hold each kind are given to the model with them written out, and the person sees that they were there.

An absence: no code in `Lib/Src/Agents` or `Apps/Assistant` looks for them.

#### Mila keeps projects in Documents, which Windows may copy to OneDrive, and does not say so

`open` · `apps`

The folder Mila proposes for projects is `Documents/Mila`. Where Windows backs Documents up to OneDrive, a project's files, its records, its app and
its plan go to Microsoft with it. The chats are to move there too (`AssistantProjects.md` 10.1), unencrypted.

Gate: Mila says when the folder is one that is copied online before a project is made there; and the chats do not move into such a folder while they
are not encrypted.

**Next:** needs a decision: warn and let the person choose, or propose a folder that is not copied.

`Apps/Assistant/Session/Src/Store/Assistant.ProjectsFolder.ixx:121` (`proposedProjectsFolder`) · `Specifications/Apps/Assistant/AssistantProjects.md` 10.1

#### A file changed just as the Project Explorer opens can be missed on Windows

`in progress` · `apps`

The watcher asked Windows for changes from its own thread, after its constructor had returned, so a file made at once was never said. The
constructor now waits until the first request is made. macOS's and Linux's watchers were read for the same and have no such gap.

**Left:** `ProjectExplorerTest` run on macOS.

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

**Next:** needs a decision, set aside for now: whether v0.21 reads v0.20's Gemma packages at all. If it does not, the rule in
`ModelDistribution.md` *Older weights, newer Mila* changes, and the release says so.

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

#### A user with the Gemma 4 12B FP4 package is never told that a better 12B replaces it

`in progress` · `distribution` · `gemma` · `apps` · `mila-src`

Built: the field on the manifest and the record, shown by `mila-store` and Chat, and `publish_model.py --superseded-by`. **Left:** what the
apps print has not been looked at in a run; the commit to the published repository; and the person who already has the old model, whose
record was written when it was installed and has no such field, so they are told only by the online listing or by installing it again.

Nothing in a manifest, the store or Chat can say a model has been replaced. Work: a `superseded_by` hub coordinate on the manifest and the
store record, read and written like `base_model`; `mila-store list`, `describe` and a `pull` of the model name the successor, and so does
Chat where it shows the model; `publish_model.py` commits the field alone to the replaced repository, and its card's first line names the
successor. A superseded model still installs and loads.

Gate: a manifest carrying `superseded_by` is read by this tree and by v0.20.0's reader alike, its minimum unchanged; `list`, `describe`,
`pull` and Chat name the successor for it and say nothing for a model without it; `mila-llm/gemma-4-12b-it-fp4` carries the field and the
card line once `gemma-4-12B-it-q4_0` is published.

**Next:** needs a decision: whether an app may ask the hub about the models a person has installed, and when. The rest follows a guide,
`RELEASING.md`, once the Q4_0 package is published.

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

#### On a Mac the first word of a reply waits while the end of the prompt is saved

`open` · `architecture` · `perf` · `mila-src`

Gemma 4 and Qwen 4 sample the first token before that copy is made, and on CUDA the copy is queued on the device behind it. On Metal the
host makes the copy after waiting for the device, so the person waits for both. How long is not measured; on the RTX 5060 Ti the same copy
took 28 ms for Gemma 4 12B. A copy encoded after the sampling, in the same command buffer and into shared memory, would put it behind the
first token there too. Needs the Mac.

Gate: on Metal the save is not in the first token's time, and a turn that goes back to the saved position writes what it does today.

`Specifications/Dnn/Core/Generation/PromptCaching.md` 4.8 · the Metal backend's `copyKvCacheOut`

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

`in progress` · `models` · `mila-src` · `measured`

Every allocation Mila makes in a load and its first replies is now in the plan's price: a model loaded a second time in a process takes no
more than its plan says, on Gemma 4 12B and Qwen 4 35B-A3B. The first load still does. The driver takes memory of its own once in a
process, 16 MiB with Gemma and 60 MiB with Qwen 4 and its drafter on the RTX 5060 Ti, and the plan holds nothing back for it. A plan is to
account for it, with no figure written in for a card or a model: Mila works it out on the card it finds.

**Next:** measure on the RTX 4070 as well, in fresh processes, lazy and eager. `LoadWithinPlan.Cuda.cpp` reads Windows' budget beside free memory, so its cut is
not counted here: it is all that a second load ends beyond its plan there. Then compare the two ways: the driver made to take its memory before the
plan reads what is free, or an amount measured on that card and held back.

Gate: free memory after a load and the first decode steps is at least the margin the plan states, on both cards and both models, at the
first load of a fresh process, a plan that fills the card included.

`Specifications/Dnn/Core/Components/MemoryFootprint.md` 11.3 and 11.5 · `Lib/Tests/Deployment/LoadWithinPlan.Cuda.cpp`

#### Windows can take back part of a card after a model has filled it

`open` · `models` · `mila-src` · `measured`

On a card that drives a display, Windows lowers what a process may use once it has written most of the card: 313 to 1,180 MiB on the
RTX 4070, after the plan was made. Mila holds nothing back for it and does not look again, so part of a model that filled the card moves to the
computer's memory, and replies slow down with no error. No application holds anything back either.

**Next:** needs a decision on the proposal in 11.5.1. The cut ends when the memory is released, but it can be read while the card is full: fill
it, read the budget, release it, and plan on that; then look once more after the load.

Gate: on the RTX 4070 driving a display, a plan that fills the card leaves the process within Windows' budget after the load and a long
prompt, and a cut that still comes is said in plain words.

`Specifications/Dnn/Core/Components/MemoryFootprint.md` 11.3 and 11.5.1

#### A reply that quotes a tool call's markers as plain words is read as a call

`open` · `agents` · `mila-src`

A prompt keeps a marker spelled out in a page apart from the template's own; a reply does not. The reader works on text, so a model that
copies `<tool_call>...</tool_call>` out of a page in ordinary tokens is read as making that call, where its own marker is one special
token. Read from the code, not tried on a model. The person's rules and question still stand before the tool. The generation gives token
ids, so the reader could be told which pieces were special tokens; Llama's calls open with a plain `{` and would stay as they are.

Gate: for Gemma and Qwen, a call's markers written in ordinary tokens are part of the answer, and the same markers as special tokens are a
call.

**Next:** needs design, in `ModelHandle.md` 3.4.

`Lib/Src/Dnn/Models/Conversation/Conversation.ReplyReader.ixx`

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

#### A greedy reply through the inference server can depend on the request before it

`open` · `mila-src` · `binding` · `apps` · `measured`

A turn that reuses the model's own earlier reply reads rows decode wrote, which round differently from a prefill's. Against the whole prompt
prefilled, the next greedy reply differed on 1 of 24 questions with Gemma 4 12B, 7 of 22 with Llama 3.1 8B and 13 of 20 with Qwen 4 35B-A3B;
reusing only the prompt changed none. A request with `seed` prefills whole and always gives one reply, greedy or not. Prefilling every greedy
request whole would cost it the reuse, seconds on a long conversation. Not checked: why Qwen 4 differs so much more often.

**Next:** needs a decision: whether a greedy request without a seed prefills whole.

`Lib/Bindings/Python/Wrappers/Mila_py.Wrappers.cpp` · `Specifications/Dnn/Core/Generation/PromptCaching.md` section 5

#### Three Gemma 4 26B-A4B tests fail instead of skipping when its BF16 weights are a partial file

`in progress` · `gemma`

Built: the three tests skip a partial file and say why, seen on both cards; the converters write beside the destination and rename; and
`ShardedCheckpoint` reads at offsets. **Left:** the weights converted again, about 47 GiB, more than D: has free, and the suite run with them.

A conversion crashed and left a 32 KB weights file, and the tests run whenever the file exists. Work: the 26B's BF16 weights converted again;
the three tests skip, naming the reason, when the file is not complete; the Gemma converter writes beside its destination and renames on
success; and `ShardedCheckpoint` reads each tensor at its offset, since `safe_open` could not map Google's 49.9 GB shard. Not known: why the
converter crashed (0xC0000005).

Gate: the full suite passes with the 26B's BF16 weights absent, partial and complete, and a conversion killed part way leaves no file at its
destination.

**Next:** needs disk space for the conversion.

`Lib/Tests/Dnn/Models/Gemma/GemmaModel.MixtureOfExperts.Load.Cuda.cpp` · `Lib/Tools/Converters/`

#### Two Mila programs can take the same card, and the second is given whatever memory is left

`open` · `architecture` · `apps` · `mila-src`

A second program gets a shorter context, or a refusal about memory that does not name the cause, and the two slow each other. Decided: a card
has one owner, first come first served, and a second program is refused at once with the owner named. Open, among others: how a claim ends when
a program crashes, on Windows, macOS and Linux.

Gate: `Deployment.md` 3.7, H5, on each platform, and a program killed while it owns a card leaves the card free.

`Specifications/Deployment/Deployment.md` 3.7, 12.12 · `Lib/Src/Deployment/ModelHandle.ixx`
