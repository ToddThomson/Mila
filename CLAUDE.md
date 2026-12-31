# CLAUDE.md

---

## Project Overview

Mila is a C++23 module-based library for open LLMs on CUDA — inference and training, built from explicit neural-network components. Its first production release was `0.20.0`; `0.21.0` is the cycle in flight (see `Version.txt`). The design philosophy: device and precision are compile-time decisions, every forward pass is explicit, and there is no hidden execution engine. Breaking changes to the API are acceptable — backward compatibility is not a goal there. **Weights on a user's disk are the exception:** a format a published minor wrote is read by the next minor, and an older Mila can still install a model it can run (`ModelDistribution.md` *Compatibility*, decided 2026-10-03).

### Where Mila is going

**Everything we do builds towards [`Specifications/Direction/MilaVision.md`](Specifications/Direction/MilaVision.md)** Mila Assistant, a safe, secure, private and local personal assistant for navigating a person's digital life, is the top-level product. The Mila library beneath it is equally important: the technology is built and understood from bottom to top, then put to use through a general purpose meta app. We get there by small engineering steps, each discussed and specified. The vision marks each of its statements decided, current thinking, proposed or open, so a proposal in it is not a decision.

### There is no feature freeze right now

v0.20 ran under one, scoped to `Lib/Src` and lifted when that release shipped. **`Lib/Src` is open for the 0.21.0 cycle** — the release's goal is Src work. Do not cite a freeze; if a change is refused it is for a reason that has to be named, and "the library is frozen" is no longer one of them.

What can still close the tree is a **release-window hold**: during a release the user may close `dev` to *all* commits so that built artifacts (wheels, tagged trees) stay valid. It is temporary, covers the whole tree regardless of scope, and lifts when step 12 commits — not when the tag is pushed, which is two steps earlier and is where this has been got wrong before. Say which one is blocking a change; "the tree is frozen" is ambiguous and has caused this exact error more than once.

One rule outlives the freeze, because it was never really about it: **an app adds no capability to the library**, it only exposes what the library already has. So a gap between what Mila can do and what Chat or MIS reaches is a defect in the demonstration, not a feature request.

Primary validated targets: Llama 3.2 3B Instruct (BF16, FP8, FP4), Llama 3.1 8B Instruct (FP4 default, FP8 alternative), Gemma 4 12B Instruct (Q4_0), Gemma 4 26B-A4B Instruct (Q4_0), and Qwen 4 35B-A3B (Q4_0 experts, Q8_0 dense layers). Qwen 3.8 27B is deprecated (2026-12-27): its v0.20 FP4 package still loads, it gets no new work, and Qwen 4 27B replaces it once it has an official release. The chat harness has **no compiled-in default model** — a fresh store has none, and one is installed by name.

---

## Build

The user builds exclusively inside **Visual Studio 2026**. Ninja is required — C++23 module incremental builds need it.

**The C++23 modules constrain the compiler:** MSVC (VS 2026 18.6.2+ — earlier 2026 builds have a module regression that breaks Mila) or Clang 22+ with a standard library that ships a `std` module (libstdc++ 15, libc++ 17). Every module does `import std;` -- never `std.compat`; C names are written `std::size_t`, `std::uint32_t` -- from `MilaStd`, the library's own `std` module target (`cmake/StdModule.cmake`); Clang 21 rejects libstdc++'s `shared_ptr` friends once `std` is reachable (LLVM #156604). On MSVC a translation unit that does `import Mila;` keeps its standard `#include`s before it. **GCC is not supported:** 14.2 and the GCC 15 on Ubuntu 25.04 failed to compile the modules (GitHub issue #2), and GCC 16 has never been tried. Never write that GCC 16 works — that claim shipped in v0.20.0 unmeasured. In CUDA builds the C++ compiler handles the module units while nvcc uses a separate host compiler for `.cu` files, so an older host GCC is fine in that role. Cross-compiler builds surface missing `#include`s that MSVC resolves transitively — those are real portability fixes, not Clang being difficult.

Presets are in `CMakePresets.json`; output is always `out/build/<preset-name>`. VS 2026 shows each preset's `displayName`, not its `name` (`x64-validate` appears as "x64 Release (full validation - run before committing)"). A test lives with what it tests: the library's build into **one binary**, `Lib/Tests/MilaTests` — narrow with `--gtest_filter` — with `AgentsHtmlTextTests` beside it for a module that imports nothing of Mila, and each app's are its own, `ChatRichTextTests` in `Apps/Chat/Tests` and `AssistantSessionTests` in `Apps/Assistant/Session/Tests`. The full suite is all of them.

---

## Repository Layout

Browse the tree for what is where. What the tree does not tell you:

- **`Lib/Src/`** is the library. `Dnn/` holds the models API's core: `Components/`, `Compute/`, `Models/`, `Quantization/`, `Tensors/`, `Serialization/`; beside it are `Agents/`, `Deployment/`, `Distribution/` and `Networking/`. Paths below that start at `Components/`, `Compute/` or `Models/` are under `Lib/Src/Dnn/`. `Models/` and `Components/Transformers/` are split per family (`Gemma`, `Gpt`, `LlaMa`, `Qwen`) — a family owns its model, config and chat protocol together.
- **Mila is one library with one install.** `Lib/` holds it, and `Mila` the repository and the brand. A program reaches
  the models API as `Mila::Dnn` and `Mila::Deployment`, and the agents API as `Mila::Agents`; "models API" and "agents
  API" are words for the docs, not namespaces (`Direction.md` decision 2).
- **`Lib/Src/Agents/`** is `Mila::Agents`, the agents API applications are built on (`Direction.md` 3.2): a folder of
  the Mila target like the others, brought by `import Mila;`, and imported by no other folder (`Publishing/hooks/check_layers.py`). Tool calling is its
  structure, and it provides the tools both apps offer, for files and web pages; an application chooses which to offer, and every other tool is its own (`ToolCalling.md` 5). `Lib/Src/Agents/` holds the agent, `Mila::Agents::Agent` (`Direction.md` 4), the `Session` it holds -- what
  the program gave it and the conversation, which outlives the model (4.3) -- and `ToolGate`, the one path a model's
  call takes to a tool: the arguments checked, the person's rules and question, the call's limits. The model handle
  (`ModelHandle.md`) stays in Mila, in `Lib/Src/Deployment/`: opening a model by name is the model level's.
- **`Lib/Bindings/`** is the Python projection, and is **consumer-blind**: it knows nothing about Chat or MIS. Session depth only, never components.
- **The apps are in `Apps/`**, first-class consumers, not samples — `Apps/Chat/` (`mila-chat`, human gate), `Apps/Assistant/` (Mila Assistant, the end-user app: Electron window, page, and `mila-session`, an agent and its session, with settings and prompts of its own) and `Apps/Server/` (MIS, `mila-server`, which imports the binding). `Lib/Store/` is `mila-store`, the model store from the shell. All of them ship; every command a user types is lowercase-hyphenated with the `mila-` prefix. See `Specifications/Direction/MilaProductFamily.md`. `Specifications/` and `Issues/` are at the top.
- **`Lib/Samples/`** is teaching code and must run in any user's environment. `QuickStart/Cpp` and `QuickStart/Python` are the paths the website's Get Started tabs link to, so they are a published surface.
- **`Lib/Tools/`** is developer tooling and **none of it ships** — the wheel excludes it and a FetchContent consumer never configures it. `Tools/README.md` is the index.
- **`Data/`** holds weights, packages and corpora, all gitignored; only directory READMEs are tracked.
- **`Dev/`** is gitignored and is **not part of the project**. Never read from it or reference it.

`Linear` (`Components/Linear/Linear.ixx`) is the reference implementation of every dispatch pattern — read it first when touching a component or operation.

---

## Architecture

The detail is in [`Lib/Src/CLAUDE.md`](Lib/Src/CLAUDE.md). **Read it before working on the library.** In short:

### Compile-Time Type Axes

Every component and operation is templated on its device and precision, and `Linear` on its weight quantization too. BF16 is CUDA's reduced precision; Metal runs FP16 on every chip.

### Operation Dispatch — OperationTraits

`OperationTraits` resolves a component's operation at compile time. A missing specialization is a **hard compile error**; there is no runtime registry.

### Component Lifecycle

Each component owns its parameters and gradients, with no shared global state. Operations derive directly from `Operation`.

### Model Entry Points

`<Family>Model::planDeployment(path, request)` plans, and `load(path, plan)` executes exactly that plan. Dispatch **never keys on an app's type**: `Lib/Src` must not know `ChatConfig` exists.

### Quantization Pipeline

Published weights are exported pre-quantized, and quantize-on-load is a supported user path for FP8 and FP4. Design of record: `Specifications/Dnn/Quantization/Quantization.md`.

**Trap:** the `getDeviceScratchBuffer()` grow-on-demand buffer in `ExecutionContext` backs the FP8 dequant staging — **fetch it at `forward()` time and never cache the pointer across calls**, since it is reallocated on grow.

**A decode step must be a pure function of device memory.** Under replay (`DecodeGraph.md`) the launches of a decode step are recorded once and replayed every token. So a decode op may not pass a per-token value as a launch argument (read the decode position from the execution context), may not update host state that a later call reads, and may not allocate or read device memory back to the host after its first call. A violation is caught by the self-check on a network's third decode step, which turns replay off and warns. A decode op tested on its own is given the position first, as a network's `decode` gives it: `context->setDecodePosition( p )`.

---

## Chat Harness (`Apps/Chat/Src/`)

Chat is a first-class app (peer of MIS and Mila Assistant), not a throwaway sample — a
maintained surface that gains tests and rigor over time.

**API Boundary:** the source of the library and of every app needs Todd's direction before it changes: `Lib/Src/` and `Apps/`.

Chat runs **instruct models only** — a base model is refused at the catalogue, so GPT-2 has no `ModelType` and no load path here. It remains a first-class Mila model for training and reference; "Mila supports GPT-2" and "Chat runs GPT-2" are separate claims.

Its key files, how a model is named and how replies stream are in [`Apps/Chat/CLAUDE.md`](Apps/Chat/CLAUDE.md); read it before working on Chat.

---

## C++ Module Conventions

Source files use `.ixx` for C++23 module interface units and module partitions. The module naming convention mirrors the directory structure (e.g., `Compute.OperationTraits`, `Dnn.Components.Linear`).

Module partition files (such as `:Cuda`) are used to separate backend specializations while keeping a single aggregator module. Example: `OperationTraits.ixx` re-exports `OperationTraits.Template.ixx`, `:Cuda` and `:Metal`.

**One module per file, one type per module.** A type other modules must name is exported from its own module file: exactly one class, struct, enum, union or concept per file. A type only its own file uses is not exported. A nested type is part of its owner only when it is never used apart from it — nesting is not a way to keep two separately used types in one file. Internal detail that needs its own impl-only module is a partition (such as `Gemma.Block.Workspace.ixx`), and it follows the same rule. Free functions and constants beside their type do not count, nor does an `export using` alias of a type another module defines. Two types are two `.ixx` files in the same directory, two `FILE_SET` entries, and two `export import` lines in `Mila.ixx`; never a combined file to keep the diff small. Files that predate the rule are tracked in `Issues/Vnext.md`, and **any module a change touches is brought under the rule in that same change**; every new file follows it.

**A plain class with real bodies keeps them in an implementation unit**: a module that is not a template, not on a per-token path, and has real bodies or includes a backend header puts its member definitions in `Implementation/<Type>.cpp` beside the `.ixx`, as a module implementation unit (`module Agents.Agent;`) listed in a plain `target_sources( Mila PRIVATE ... )`. Value types, accessor-only classes and templates stay in one `.ixx`; existing code moves when a change touches it substantially. Measured on `Agent` at `0.21.0-dev+127`: one body edit rebuilt 263 build steps in 268 s with the bodies in the interface, and 19 in 20 s with them in `Implementation/Agent.cpp`. An implementation unit that instantiates a family's model imports `Compute.OperationTraits` and `Dnn.TensorOps` itself, because MSVC does not complete a backend's specialization that is only reachable (`Dnn/Tensors/Operations/TensorOps.ixx`).

---

## Code Style

- **No abbreviations in identifiers.** All names must be spelled out in full: `Quantization` not `Quant`, `Parameter` not `Param`, `Context` not `Ctx`, `Index` not `Idx`, `Implementation` not `Impl`. Template parameters follow the same rule: `TWeightQuantization` not `TWeightQuant`. Exception: established acronyms like `Kv` (Key-Value), `Gqa`, `Mha`, `Mlp`, `Lpe`, `Bpe` are acceptable.
- **The user has a model. Mila has that model's weights. CI has artifacts.** Applies to identifiers, CLI text, error strings, model cards and docs alike. A *model* is the thing a user names, installs and runs — it has an identity, a card and a licence. A *package* is the directory that carries one: manifest, weights, tokenizer, licence, card. The safetensors file itself is **weights** — which is what the manifest role and `--weights` already call it — never an "artifact". Reserve **artifact** for its universal build sense: wheels, Pages bundles, CI uploads. It is not a synonym for either of the other two, and the model cards are the surface where getting this wrong is most expensive.
- **`dim_t` is the type of anything that describes a tensor axis** — its extent, a position within it, or a count of its elements — at every API, config, component, and operation-interface boundary. `size_t` never describes a dimension. Narrowing to the 32-bit index that kernels use happens exactly **once per call path**, at the kernel launch site, through `narrowToKernelIndex()` (`Tensor.Types.ixx`); kernel internals and the `*.Dispatch`/`*.Plans` layers stay `int`. Token ids are values, not extents, and are out of scope for this rule.
- **`size_t` begins where element counts become bytes, or cross into a CUDA/std API.** Mila-owned helpers that only forward an element count keep `dim_t`. So `Tensor::size()` and `Component::parameterCount()` are `dim_t`, while `TensorBuffer` is `size_t` throughout (allocation layer — its overflow guards depend on unsigned semantics), and the `TensorOps` helpers carry `dim_t` and convert at the `cudaMemcpy` / `launch_*_kernel` edge. Note `TensorShape::size()` is the **rank** (a count of axes, not of elements) and stays `size_t`.
- No column alignment with extra spaces — single-space formatting throughout.
- Blank line before control flow blocks (`if`, `for`, `while`, `switch`).
- Blank line after closing brace of blocks.
- No blank line between `} else {` or `} catch {`.
- Blank line before final `return`. No blank line for early-return guard clauses.
- Comments explain WHY or state a non-obvious contract — never restate what the code does.
- ASCII only in code comments (no Unicode symbols, emojis).
- File-level Doxygen: one to three sentences maximum. Detail belongs on the symbol.

---

## End-User Prose

Engineering language is right for **developers** and wrong for **users**. The split is by audience, and the test is which side of Mila's API someone stands on — not whether they write code. A developer calling `from_store()` is a user.

- **Developers** — people working on Mila. Commit messages, `BACKLOG.md` / `ROADMAP.md` / worklogs, `Specifications/`, code comments, internal `NOTE:` / `REVIEW:` notes. Full technical depth, rejected alternatives, unfinished work, measurement methodology. The end-user rules do not apply here.
- **Users** — people running Mila. Model cards, `Web/`, `README.md`, `getting-started.md`, Chat's console output (`--help`, `/help`, error strings), MIS's user-visible errors, the pybind docstrings that become `help()`, `Samples/QuickStart/`, and public Doxygen on the API a consumer calls.

**Read [`Specifications/Writing/EndUserProse.md`](Specifications/Writing/EndUserProse.md) before writing or editing anything a user reads.** It holds the five rules and the words to search a draft for. In short: name the reader and serve only what they came for, and never defend a decision.

---

## How We Work

The standing rules of this collaboration, kept here so they load as instructions. Memory keeps the history behind
each; where the two disagree, this file decides and the memory is corrected.

### Stop and fix before working around

**The workflow's one recurring weakness is working around a prior decision or older code instead of stopping to fix
it**. When what is in the way is a limit, a default, a refusal, an earlier decision, or code that
predates the current direction:

1. **Find where it came from** -- `git blame` and `git log`, the spec that decided it -- and whether its reason still
   holds. A value with no recorded reason is itself a finding.
2. **If it is wrong and the fix is small and in scope, fix it first**, then continue. Inside `Lib/Src` that means
   proposing the fix, since library changes need agreement.
3. **Otherwise stop and put it to Todd:** what it is, why it is in the way, the fix. Never route around it silently.
4. **A workaround happens only when Todd chooses one**, and it is filed in `Issues/Untriaged.md` the same day.

The usual triggers: our own server refusing something the library supports; a constant nobody can explain; a test
bound a new input fails; a default written for an older model; a harness setting that changes what is measured.

### Windows, macOS and Linux have the same features, by design

For the 0.21.0 release work, every feature of the library and the apps exists on Windows, on macOS and on Linux.
A design names each platform's mechanism
in the same section; where one platform lacks a primitive, the shared design changes and no platform is left short.
A feature is not done while any platform's part is missing -- say so in the recap, the spec's phase entry and the
commit -- and is never described as one platform's normal state. The tells, worth a grep of any draft: *Windows only*,
*Mac first*, *for now*, *left out on the Mac*, *not on Linux*.

Linux is reached here only through WSL (Ubuntu-Dev on the PC): the library, its tests and the command-line apps are
built and tested there, and Mila Assistant's window is not, since WSL gives no Linux desktop to run it on. So a Linux
part of the window is built and its own tests run, and the window itself on Linux is said to be unverified wherever
it applies, never assumed to work.

### Mila Assistant's UI and UX

Mila Assistant is a consumer application. The rules every change to its window is checked against before Todd sees it,
and how UI work runs, are in [`Apps/Assistant/CLAUDE.md`](Apps/Assistant/CLAUDE.md). **Read it before any UI work**,
prototypes and specs included.

### Proposals

- **Critical before advocacy:** premises, costs and scope before the case for anything. A proposed shortcut names
  the standing rule it bends, if any -- and one that bends a rule is not offered as the default.
- **Measure before promising.** A time estimate follows a timing run, not the other way round.
- **Never harden an inferred number into a rule**, and label arithmetic as arithmetic.

### Measurement

- **A model is measured at its defaults:** the template's default thinking and effort, the publisher's recommended
  sampling, and a reply budget its card allows. When time is short, shrink the sample, never the configuration.
  Greedy decoding is for comparing two engines on the same weights.
- **What a model does in an app is measured on three models, each on the card it is for:** the two mixtures of experts,
  Gemma 4 26B-A4B and Qwen 4 35B-A3B, on the 16 GB RTX 5060 Ti, and Gemma 4 12B on the 12 GB RTX 4070. A result names
  its model and its card, and the two cards' runs are not made at once unless the host's memory is shown to hold both.
- **A model runs in the format it was trained for.**
- **Comparisons are fair:** like for like (the KV cache too), the competitor tuned, the same conditions, the same work
  timed. Honesty is never traded to promote Mila.
- **One large job at a time**; never two test suites at once, and no build during a benchmark.
- **Green means Todd's environment:** `x64-profile`, both GPUs, all targets and the full suite. Claude's own build
  directory is `out/build/x64-claude-verify`; Todd's directories are never configured by Claude.

### Long tests run overnight

Time together goes to developing code in quick iterations.

- **While Todd is working:** only the tests for what changed, aiming for a couple of minutes. A new test or harness is
  proven on its shortest case. A longer run goes on the night's list, kept in the worklog, and is not raised mid-session;
  the work goes on with what does not depend on it.
- **Overnight:** the list runs when Todd says so at the end of a session, one job at a time, on that day's last commit.
- **In the morning:** the result first and short, with the output behind every failure already read.
- Every check still runs. A decision that needs a long test waits for its result, and work not yet through the full
  suite is said to be so.

### Sources

- **Papers are found by active search, not recall.** Fetch each abstract to confirm the id and that it says what is
  attributed to it, say when only the abstract was read, and attribute Mila's own findings to Mila's specs. Cite an
  idea where it lands: title and arXiv id.
- **Verify external behaviour** -- an API, a harness, a library -- from its documentation or source before
  recommending on it.
- **No design comes from an engine Mila is measured against**. llama.cpp is
  the rate reference, as HuggingFace is the accuracy reference: its rates are measured, and its source is not read for a
  kernel, an algorithm or a layout, nor its implementation described in a spec. A source published for others to build
  on -- a paper, MLX -- may be taken and cited where it lands. Ask before reading a comparator's source
  for any reason.

### Models are published to the local hub until 0.21 launches

`Data/Hub` is the publisher for the 0.21 cycle, reached through `MILA_HUB_DIRECTORY`. Nothing goes to HuggingFace until Todd says it is ready, and what `mila-llm` there holds is the 0.20
set, not something to fix, rank or test against. When an installed build and a development build choose different
models, check which hub each reads first; the fix is the local hub, never a publish.

### The machine and its tools

- **Git reads are fine** (`status`, `diff`, `log`, `show`, `blame`); never run a git command that writes the index,
  refs, working tree or config (`add`, `commit`, `push`, `mv`, `rm`, `stash`, `checkout`, `reset`).
- **C: is off limits** for anything Claude creates; `D:\Claude` is Claude's scratch space, kept small. Downloads go
  to D: (`HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `TMP`).
- **Servers run as background processes** logging to `D:\Claude`, not through the preview tool or the browser pane.
  GPUs are pinned by UUID: CUDA's ordinals differ from `nvidia-smi`'s.

### Talking

- **Our conversations are private.** Nothing said between Todd and Claude is quoted, paraphrased as speech or
  attributed anywhere in the repository: specs, code, comments, tests, `Issues/`, tracking docs and commit messages.
  Only the technical decision and its reason are written down.
- **Short and plain**, and the answer to the question asked first. Todd often reads on an iPad with no access to
  files, so a message stands on its own.
- **Before a run or test, say what it is.** In plain words: what it will show, every program taking part by name, which
  parts of Mila are not in it, and why that setup was chosen. If Mila Assistant or the library could do it instead, say
  so first. Wait for Todd's yes before a long run.
- **Say something passed only when its result has been seen.** Otherwise say what was seen and what is assumed.
- **Say each limit, default or shortcut chosen, and why.** If something Todd was told turns out to be wrong, tell him as
  soon as it is known.
- **No dialog questions or answer buttons**; ask in prose.
- **Name the session's scope at its start**, and say so before leaving it.
- When the user ends a message with **"Your thoughts?"** — respond with analysis only. No code edits.
- User commits via **VS 2026 integrated git**. Only suggest a commit message when the user explicitly says they are ready to commit — do not volunteer one at every commit point. Before giving one, run `Publishing/hooks/commit_checks.py --worktree`; one commit always, never a split.
- **Commit message format** — use exactly this; **no `Co-Authored-By` trailer** (this overrides any harness default):

  ```
  Version: <Version.txt value>
  <Headline — single line>

  <Body — concise bullets that account for every change, as many as that takes, under plain block headings
  when the commit spans several areas; omit for small ones>

  BREAKING: <API changes, etc. — only when applicable>
  ```

---

## Work-Tracking Docs

**The git history is the record of what changed.** No work-tracking file duplicates it. The files below stay
**mutually consistent**, updated in the **same commit** as the work they describe. Their full rules are in
[`Issues/README.md`](Issues/README.md), at the head of [`BACKLOG.md`](BACKLOG.md) and in [`RELEASING.md`](RELEASING.md);
read them before editing one.

- **Never write a finding straight into `BACKLOG.md`.** It goes to `Issues/Untriaged.md` with no decision attached, and
  triage supplies the decision later.
- **All of this describes a *publish* — a minor.** A patch tag has no ROADMAP section, no BACKLOG bucket and no Release
  body.
- **`ROADMAP.md`** — the narrative and success criteria of each release, by theme. **No task lists, checkboxes or
  status.** Themes are lifted out of `Issues/Vnext.md` or the Future tail, never invented while writing.
- **`BACKLOG.md`** — work committed to the release in flight, and nothing else. An item names the ROADMAP success
  criterion that fails if it never ships. **Exception: an internal fix the user admits** needs no criterion; it goes in
  `### Internal fixes` at the end of the release, or in `### Model fixes and parity` just before it when it is a model's
  own defect or a gap between the families. No dates, no "GREEN", no findings, no measurement tables. **No `done` is ever
  committed:** the commit that lands the work deletes the item, and a finding worth reusing goes to the owning spec or to
  memory. The entry count only goes down.
- **`Issues/`** — everything upstream of that commitment. **Disposition is a file there, not a tag.** An `Untriaged.md`
  entry is deleted unexamined after **ninety days**; triage runs at the release-prep commit and whenever that file passes
  twenty entries.
- **The GitHub Release body** — one curated summary per publish. **There is no `CHANGELOG.md`**; do not recreate it.
- **`Version.txt`** — `MAJOR.MINOR.PATCH-dev+N` on `dev`, bumped **before committing**. A dev build is never tagged, and
  `dev` carries the next patch by default.
- **GitHub Issues is the front desk; `Issues/` is the work queue.** For anything user-reported the GitHub issue stays the
  record and the entry is only a pointer to it. Work offered to a contributor is filed there, labelled
  `good first issue`. Milestones and Labels are an end-user triage layer, outside this workflow.

---

## Key Specifications

`Specifications/README.md` is the index: each document's role and the area it decides. What the work needs is in the spec, kept current. Beside it, `<Spec>.Journal.md` tells the story of designing and building it, in dated prose entries added as we go; it decides nothing. A decision made in a plan is carried to the design that owns the area in the same change. A spec is the **design of record** for its area: where one exists, it decides, and a decision that contradicts it is either wrong or a spec edit — not a silent divergence. `OperationDispatch.md`, `Quantization.md` and `ModelDistribution.md` are the three that most often settle an argument.

Work is tracked across `ROADMAP.md` / `BACKLOG.md` — see **Work-Tracking Docs** above.
