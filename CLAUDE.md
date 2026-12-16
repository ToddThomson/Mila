# CLAUDE.md

---

## Project Overview

Mila is a C++23 module-based library for open LLMs on CUDA — inference and training, built from explicit neural-network components. Its first production release was `0.20.0`; `0.21.0` is the cycle in flight (see `Version.txt`). The design philosophy: device and precision are compile-time decisions, every forward pass is explicit, and there is no hidden execution engine. Breaking changes to the API are acceptable — backward compatibility is not a goal there. **Weights on a user's disk are the exception:** a format a published minor wrote is read by the next minor, and an older Mila can still install a model it can run (`ModelDistribution.md` *Compatibility*, decided 2026-10-03).

### Where Mila is going

**Everything we do builds towards [`Specifications/Direction/MilaVision.md`](Specifications/Direction/MilaVision.md)** (Todd, 2026-11-18). Mila Assistant, a safe, secure, private and local personal assistant for navigating a person's digital life, is the top-level product. The Mila library beneath it is equally important: the technology is built and understood from bottom to top, then put to use through a general purpose meta app. We get there by small engineering steps, each discussed and specified. The vision marks each of its statements decided, current thinking, proposed or open, so a proposal in it is not a decision.

### There is no feature freeze right now

v0.20 ran under one, scoped to `Lib/Src` and lifted when that release shipped. **`Lib/Src` is open for the 0.21.0 cycle** — the release's goal is Src work. Do not cite a freeze; if a change is refused it is for a reason that has to be named, and "the library is frozen" is no longer one of them.

What can still close the tree is a **release-window hold**: during a release the user may close `dev` to *all* commits so that built artifacts (wheels, tagged trees) stay valid. It is temporary, covers the whole tree regardless of scope, and lifts when step 12 commits — not when the tag is pushed, which is two steps earlier and is where this has been got wrong before. Say which one is blocking a change; "the tree is frozen" is ambiguous and has caused this exact error more than once.

One rule outlives the freeze, because it was never really about it: **an app adds no capability to the library**, it only exposes what the library already has. So a gap between what Mila can do and what Chat or MIS reaches is a defect in the demonstration, not a feature request.

Primary validated targets: Llama 3.2 3B Instruct (BF16, FP8, FP4), Llama 3.1 8B Instruct (FP4 default, FP8 alternative), Gemma 4 12B Instruct (FP4), and Qwen 3.8 27B (FP4, and a mixed 2/3-bit codebook build averaging 2.82 bits). The chat harness has **no compiled-in default model** — a fresh store has none, and one is installed by name.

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
  API" are words for the docs, not namespaces (`Direction.md` decision 2, Todd, 2026-11-02).
- **`Lib/Src/Agents/`** is `Mila::Agents`, the agents API applications are built on (`Direction.md` 3.2): a folder of
  the Mila target like the others, brought by `import Mila;`, and imported by no other folder (`Publishing/hooks/check_layers.py`). Tool calling is its
  structure, and it provides the tools both apps offer, for files and web pages; an application chooses which to offer, and every other tool is its own (`ToolCalling.md` 5,
  Todd, 2026-11-01). `Lib/Src/Agents/` holds the agent, `Mila::Agents::Agent` (`Direction.md` 4), the `Session` it holds -- what
  the program gave it and the conversation, which outlives the model (4.3) -- and `ToolGate`, the one path a model's
  call takes to a tool: the arguments checked, the person's rules and question, the call's limits. The model handle
  (`ModelHandle.md`) stays in Mila, in `Lib/Src/Deployment/`: opening a model by name is the model level's.
- **`Lib/Bindings/`** is the Python projection, and is **consumer-blind**: it knows nothing about Chat or MIS. Session depth only, never components.
- **The apps are in `Apps/`**, first-class consumers, not samples — `Apps/Chat/` (`mila-chat`, human gate), `Apps/Assistant/` (Mila Assistant, the end-user app: Electron window, page, and `mila-session`, an agent and its session, with settings and prompts of its own) and `Apps/Server/` (MIS, `mila-server`, which imports the binding). `Lib/Store/` is `mila-store`, the model store from the shell. All of them ship; every command a user types is lowercase-hyphenated with the `mila-` prefix. See `Specifications/MilaProductFamily.md`. `Specifications/` and `Issues/` are at the top.
- **`Lib/Samples/`** is teaching code and must run in any user's environment. `QuickStart/Cpp` and `QuickStart/Python` are the paths the website's Get Started tabs link to, so they are a published surface.
- **`Lib/Tools/`** is developer tooling and **none of it ships** — the wheel excludes it and a FetchContent consumer never configures it. `Tools/README.md` is the index.
- **`Data/`** holds weights, packages and corpora, all gitignored; only directory READMEs are tracked.
- **`Dev/`** is gitignored and is **not part of the project**. Never read from it or reference it.

`Linear` (`Components/Linear/Linear.ixx`) is the reference implementation of every dispatch pattern below — read it first when touching a component or operation.

---

## Architecture

### Compile-Time Type Axes

Every component and operation is templated on independent axes:

- **`TDeviceType`** (`DeviceType::Cuda` and `DeviceType::Metal`, the two compute backends; `DeviceType::Cpu` is the host, with memory and tensor ops but no compute operations since 2026-10-11; `DeviceType::Rocm` is a device scaffold with no operations) — determines memory resource and kernel dispatch.
- **`TPrecision`** (`TensorDataType::FP32`, `BF16`, etc.) — activation input and compute type. BF16 is CUDA's reduced-precision target, and FP16 is not used there. **Metal runs FP16 on every chip**, until a measurement shows which chips have native BF16; there is no FP32 model path on Metal (`Specifications/Metal/MetalBackend.md` 3.2).
- **`TWeightQuantization`** (on `Linear` only) — compile-time weight quantization policy. Defaults to `NoWeightQuant`. Setting `PerChannelFp8<>`, `PerGroupFp4<128>` or a codebook policy selects the storage format the weights must already carry — no runtime config object.

### Operation Dispatch — OperationTraits

Components resolve their concrete operation type at compile time via:

```cpp
using OpType = typename Compute::OperationTraits<
    Compute::OperationType::LinearOp,
    TDeviceType, TComputePrecision, TWeightQuantization>::type;
```

The `OperationTraits` primary template is in `Compute/Operations/OperationTraits.Template.ixx`. Specializations live in `Devices/Cuda/Operations/OperationTraits.Cuda.ixx` (`:Cuda` partition) and `Devices/Metal/Operations/OperationTraits.Metal.ixx` (`:Metal`), both under `Compute/`. **Metal has every weight and cache format CUDA's components use** (`MetalBackend.md` 1, with its short list of exceptions), and in v0.21.0 the Mac has full parity with Windows, not labelled experimental (Todd, 2026-11-27): Llama and Gemma 4 12B (with its drafter) run whole today; Qwen 3.8 whole, the Gemma 26B-A4B and decode replay on Metal are `BACKLOG.md` work, the first two needing a Mac with more than 16 GB to test. `MetalBackend.md`'s status line is the current word. A missing specialization is a **hard compile error**, not a runtime miss. The old `OperationRegistry` string-keyed runtime dispatch is retired (`Mila.ixx`); a few components' doc comments still describe it, and are wrong.

`Linear` is the canonical reference implementation of the full dispatch pattern.

### Component Lifecycle

Each component owns its parameters and gradients. Composition is explicit with no shared global state, and `IExecutionContext*` is passed at construction.

Operations derive directly from `Operation`. The `UnaryOperation` / `BinaryOperation` / `PairedOperation` intermediate bases are gone; doc comments that still name them are stale.

### Model Entry Points

- `<Family>Model::planDeployment(path, request)` decides how the model runs on a device -- context length, prefill chunk -- from one reading of it, returning ranked plans or a refusal; `load(path, plan)` executes exactly that plan, and `load(path, config, device_id)` is the fully fixed request, refused when it does not fit. The planner lives in `Lib/Src/Deployment/` (`Mila::Deployment`), beside `Dnn/` rather than in it: a deployment is not a model. See `Specifications/Deployment.md`. One per family: Gemma, Llama, Qwen (Gpt keeps its own `load`).
- The dispatch is `Models/QuantizationDispatch.ixx`. It keys on `LanguageModelConfig`'s own enum — **never on an app's type.** `ChatConfig` lives in Chat and `Lib/Src` must not know it exists.
- All use a two-phase KV-cache: prefill (full sequence) + decode (one token at a time, outer_size == 1).

### Quantization Pipeline

Weight quantization is offline: `Tools/ExportArtifact` produces pre-quantized safetensors weights that declare their policy in `__metadata__["mila_quantization"]`, a load refuses weights whose policy is not the compiled one, and `Linear::loadParameter` uploads packed bytes directly. Sub-4-bit codebook formats have no other path — their tables are fitted offline against calibration data by `Tools/Quantization`, and `ExportArtifact` is the only writer. Design of record: `Specifications/Quantization.md`.

Quantize-on-load is a **supported user path** for FP8 and FP4 (decided 2026-09-14): it runs full-precision weights nobody has exported, and it is the exporter's own engine. Converters always write BF16; `Linear::loadParameter` branches on the stored dtype and calls `operation_->quantize()`. Published models are still exported pre-quantized. Its staging buffer belongs to the load, not to the forward scratch — see `Quantization.md` *Load Pipeline* for that and the per-format kernel detail.

**Trap:** the `getDeviceScratchBuffer()` grow-on-demand buffer in `ExecutionContext` backs the FP8 dequant staging — **fetch it at `forward()` time and never cache the pointer across calls**, since it is reallocated on grow.

**A decode step must be a pure function of device memory.** Under replay (`DecodeGraph.md`) the launches of a decode step are recorded once and replayed every token. So a decode op may not pass a per-token value as a launch argument (read the decode position from the execution context), may not update host state that a later call reads, and may not allocate or read device memory back to the host after its first call. A violation is caught by the self-check on a network's third decode step, which turns replay off and warns. A decode op tested on its own is given the position first, as a network's `decode` gives it: `context->setDecodePosition( p )`.

---

## Chat Harness (`Apps/Chat/Src/`)

Chat is a first-class app (peer of MIS and Mila Assistant), not a throwaway sample — a
maintained surface that gains tests and rigor over time.

**API Boundary:** the source of the library and of every app needs Todd's direction before it changes: `Lib/Src/` and `Apps/` (Todd, 2026-10-31).

Key files:
- `Chat.Session.ixx` — `ChatSession`: the model as one `Mila::Agents::Agent`, which runs every turn and its tool calls; model hot-switching, the round measurements; never draws or reads input, and reports through `SessionEvents`
- `Console/Chat.ConsoleFrontEnd.ixx` — the console over the session: slash commands, tables, the live display, Ctrl+C stops a reply
- `Models/Chat.ModelCatalog.ixx` — resolves a store name to a loadable model, and owns the load refusals
- `Settings/Chat.Config.ixx` — `ChatConfig`: the model a store name resolved to (its `WeightQuantization`), its device, context length, effort and sampling
- `Models/Chat.Footprint.ixx` — what a model would allocate at a context length, without allocating it
- `Console/Chat.Renderer.ixx` — `ConsoleRenderer` (standalone non-exported module): braille spinner, solid-color response blocks, word-wrap with leading-indent preservation, Unicode welcome box, ANSI stats line
- `Settings/Chat.SettingsResolution.ixx` — the layered config resolution, compiled defaults included
- `main.cpp` — entry point and the command line

Models are named by their store name, not by an alias table — `/model <name>` reports, `/model load <name> [quant]` loads, and lookup case-folds. See `Specifications/ChatConfiguration.md` for the layered config resolution.

Chat runs **instruct models only** — a base model is refused at the catalogue, so GPT-2 has no `ModelType` and no load path here. It remains a first-class Mila model for training and reference; "Mila supports GPT-2" and "Chat runs GPT-2" are separate claims.

Every family streams live: each round's reply is read as it arrives by the template's `Conversation::ReplyReader` in the library, which routes reasoning, answer and calls by the template's own markers, and is the same reader `parseReply` runs, so what streamed is what was parsed. The console's stream validator still checks the streamed transcript against the buffered render.

---

## C++ Module Conventions

Source files use `.ixx` for C++23 module interface units and module partitions. The module naming convention mirrors the directory structure (e.g., `Compute.OperationTraits`, `Dnn.Components.Linear`).

Module partition files (such as `:Cuda`) are used to separate backend specializations while keeping a single aggregator module. Example: `OperationTraits.ixx` re-exports `OperationTraits.Template.ixx`, `:Cuda` and `:Metal`.

**One module per file, one type per module.** A type other modules must name is exported from its own module file: exactly one class, struct, enum, union or concept per file. A type only its own file uses is not exported. A nested type is part of its owner only when it is never used apart from it — nesting is not a way to keep two separately used types in one file. Internal detail that needs its own impl-only module is a partition (such as `Gemma.Block.Workspace.ixx`), and it follows the same rule. Free functions and constants beside their type do not count, nor does an `export using` alias of a type another module defines. Two types are two `.ixx` files in the same directory, two `FILE_SET` entries, and two `export import` lines in `Mila.ixx`; never a combined file to keep the diff small. Files that predate the rule are tracked in `Issues/Vnext.md`, and **any module a change touches is brought under the rule in that same change**; every new file follows it.

**A plain class with real bodies keeps them in an implementation unit** (Todd, 2026-11-07): a module that is not a template, not on a per-token path, and has real bodies or includes a backend header puts its member definitions in `Implementation/<Type>.cpp` beside the `.ixx`, as a module implementation unit (`module Agents.Agent;`) listed in a plain `target_sources( Mila PRIVATE ... )`. Value types, accessor-only classes and templates stay in one `.ixx`; existing code moves when a change touches it substantially. Measured on `Agent` at `0.21.0-dev+127`: one body edit rebuilt 263 build steps in 268 s with the bodies in the interface, and 19 in 20 s with them in `Implementation/Agent.cpp`. An implementation unit that instantiates a family's model imports `Compute.OperationTraits` and `Dnn.TensorOps` itself, because MSVC does not complete a backend's specialization that is only reachable (`Dnn/Tensors/Operations/TensorOps.ixx`).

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

- **Developers** — people working on Mila. Commit messages, `BACKLOG.md` / `ROADMAP.md` / worklogs, `Specifications/`, code comments, internal `NOTE:` / `REVIEW:` notes. Full technical depth, rejected alternatives, unfinished work, measurement methodology. Nothing below applies here.
- **Users** — people running Mila. Model cards, `Web/`, `README.md`, `getting-started.md`, Chat's console output (`--help`, `/help`, error strings), MIS's user-visible errors, the pybind docstrings that become `help()`, `Samples/QuickStart/`, and public Doxygen on the API a consumer calls.

**Name the reader and what they came for, then serve only that.** The reader differs per surface and the voice follows: a model card reader arrived from a model search and has never heard of Mila; an API-reference reader is calling a function and needs the contract exact; a website reader is deciding whether to look further. A model card answers five questions and nothing else — what is this, will it run on my hardware, how do I run it, is it any good, what may I do with it. Point at any sentence and name which question it serves; if you cannot, delete it.

Five rules, all checkable. A rule that needs good taste in the moment fails, because in the moment the error does not feel like one:

- **Could the reader act differently if this were false?** If not, cut the mechanism and keep the consequence. "The packing is done once here instead of on every load" is our pipeline; "loads without a wait" is what the reader gets.
- **An alternative appears only where the reader might choose it.** "Deliberately not NVFP4 or MXFP4, so `transformers` and vLLM cannot consume it" stays — a reader really may try that. "Instead of on every load" goes; that is not a choice they have. Work we have not done yet is never actionable, so it never appears at all.
- **A term the reader would not meet in the model's own upstream docs is a developer's term.** `chassis`, `oracle`, `residency`, `content-addressed` exist only inside Mila. `perplexity`, `safetensors`, `context`, `quantization` are the user's, and are fine.
- **Depth increases down the page.** The first screen is plain answers; specification detail (E2M1, per-group scales, packed layouts) lives under its own heading below it.
- **Never defend a decision.** The reader raised no objection. State the fact and stop.

The tells are greppable, and worth a pass before anything is published: **deliberate/deliberately, on purpose, rather than, instead of, which is why, that is why, the reason**. Each marks a sentence that may be arguing rather than informing. Not banned — checked.

**Mila's own positioning is the trap.** The project is a reference implementation, the stack you read, so its internals genuinely are the product — *in the repository*. A model card on HuggingFace is not the repository, and its reader did not come for them. Applying the repository's voice to an end-user surface is the single error that every symptom above falls out of.

---

## How We Work

The standing rules of this collaboration, kept here so they load as instructions. Memory keeps the history behind
each; where the two disagree, this file decides and the memory is corrected.

### Stop and fix before working around

**The workflow's one recurring weakness is working around a prior decision or older code instead of stopping to fix
it** (Todd, 2026-10-18). When what is in the way is a limit, a default, a refusal, an earlier decision, or code that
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

For the 0.21.0 release work, every feature of the library and the apps exists on Windows, on macOS and on Linux
(Todd, 2026-11-15 for macOS, restated 2026-11-17; Linux added 2026-11-17). A design names each platform's mechanism
in the same section; where one platform lacks a primitive, the shared design changes and no platform is left short.
A feature is not done while any platform's part is missing -- say so in the recap, the spec's phase entry and the
commit -- and is never described as one platform's normal state. The tells, worth a grep of any draft: *Windows only*,
*Mac first*, *for now*, *left out on the Mac*, *not on Linux*.

Linux is reached here only through WSL (Ubuntu-Dev on the PC): the library, its tests and the command-line apps are
built and tested there, and Mila Assistant's window is not, since WSL gives no Linux desktop to run it on. So a Linux
part of the window is built and its own tests run, and the window itself on Linux is said to be unverified wherever
it applies, never assumed to work.

### Mila Assistant's UI and UX

Mila Assistant is a consumer application. Check every change to its window against these before Todd sees it; each
is his, restated more than once (Todd, 2026-12-12: "what we are doing right now is a bit painful").

- **KISS.** One plain line; detail one click deeper, never up front. Say a thing once, at the moment it matters.
- **No UI explaining the UI.** No notes, legends or parentheticals; an explanation that is truly needed sits behind a
  small circle-i (`helpMark`). Tooltips name a state in a word.
- **No clutter.** No empty panels, no repeated lines (tries fold into one), no marks whose meaning is not obvious.
- **The conversation is always in the main area, never a side panel.** Side panels hold the explorers and properties.
- **Mila converses.** It tells the person in words what it is doing and what it found; tool calls are its work, never
  how it speaks. Asked for something, it does it: no "Shall I start?". A card appears only for a grant, and never
  shows a whole document.
- **Honest state.** A failure shows as a failure; nothing says done that is not.
- **The person's words, not ours.** No engine or Mila-internal terms on screen (*Reading*, *prefill*, *records*).
- **A control names its object.** *Delete project*, never *Delete it*: a label reads alone, to a scanning eye, a
  screen reader and a translator (Todd, 2026-12-16).
- **The mark's colours only**, blue and teal-green.
- **The platform's gestures** (double click, context menu) before an invented control.

How UI work runs: **build first, no spec** -- the code and its comments are the record, a decision of Todd's quoted
where it lands and in the commit message. **Claude runs a flow end to end itself before handing it over** (in the
window through computer use, or a scripted drive), so Todd judges the experience, not the plumbing. **The loop is
short:** Todd's observations; one numbered line per fix, plus what is his to decide; his go; the fixes in one batch;
a look in the window; three lines back. Session (C++) changes are batched into one build; page changes show by live
reload.

### Proposals

- **Critical before advocacy:** premises, costs and scope before the case for anything. A proposed shortcut names
  the standing rule it bends, if any -- and one that bends a rule is not offered as the default.
- **Measure before promising.** A time estimate follows a timing run, not the other way round.
- **Never harden an inferred number into a rule**, and label arithmetic as arithmetic.

### Measurement

- **A model is measured at its defaults:** the template's default thinking and effort, the publisher's recommended
  sampling, and a reply budget its card allows. When time is short, shrink the sample, never the configuration.
  Greedy decoding is for comparing two engines on the same weights.
- **A model runs in the format it was trained for.**
- **Comparisons are fair:** like for like (the KV cache too), the competitor tuned, the same conditions, the same work
  timed. Honesty is never traded to promote Mila.
- **One large job at a time**; never two test suites at once, and no build during a benchmark.
- **Green means Todd's environment:** `x64-profile`, both GPUs, all targets and the full suite. Claude's own build
  directory is `out/build/x64-claude-verify`; Todd's directories are never configured by Claude.

### Sources

- **Papers are found by active search, not recall.** Fetch each abstract to confirm the id and that it says what is
  attributed to it, say when only the abstract was read, and attribute Mila's own findings to Mila's specs. Cite an
  idea where it lands: title and arXiv id.
- **Verify external behaviour** -- an API, a harness, a library -- from its documentation or source before
  recommending on it.
- **No design comes from an engine Mila is measured against** (Todd, 2026-09-28, restated 2026-11-07). llama.cpp is
  the rate reference, as HuggingFace is the accuracy reference: its rates are measured, and its source is not read for a
  kernel, an algorithm or a layout, nor its implementation described in a spec. A source published for others to build
  on -- a paper, MLX -- may be taken and cited where it lands. Ask before reading a comparator's source
  for any reason.

### Models are published to the local hub until 0.21 launches

`Data/Hub` is the publisher for the 0.21 cycle, reached through `MILA_HUB_DIRECTORY` (Todd, 2026-11-30, after
several reminders). Nothing goes to HuggingFace until Todd says it is ready, and what `mila-llm` there holds is the 0.20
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

- **Short and plain**, and the answer to the question asked first. Todd often reads on an iPad with no access to
  files, so a message stands on its own.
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

**The git history is the record of what changed.** No work-tracking file duplicates it. The five
entries below stay **mutually consistent**, updated in the **same commit** as the work they describe —
never deferred to "later".

**Capture and commitment are separate acts, and conflating them is what makes a backlog
unbounded.** Finding something mid-task leaves seconds for judgement, so anything requiring a
decision at that moment defaults into the current release — a commitment nobody meant to make.
`Issues/Untriaged.md` takes the finding with no decision attached; triage supplies the decision
later. **Never write a finding straight into `BACKLOG.md`.**

**All of this describes a *publish* — a minor. A patch tag has no ROADMAP section, no BACKLOG
bucket and no Release body; a fix is not a goal, and its commit is its own record.** See
[RELEASING.md](RELEASING.md) for the split between the two acts.

- **`ROADMAP.md`** — the durable **narrative + success criteria** of each release, organized by
  **theme** (not milestone). Shows the release in flight plus a single **Future** tail. **Narrative
  only — no task lists, checkboxes, or status** (they drift; point to BACKLOG). When a release ships,
  its section is deleted — the GitHub Release body is the record of what shipped. **A release's
  themes are lifted out of `Issues/Vnext.md`** (or the Future tail), and the narrative is
  written around them — never a theme invented while writing.
- **`BACKLOG.md`** — **work committed to the release in flight, and nothing else.** `## Current
  release` holds one **theme bucket** per ROADMAP theme (matching names — the only join). Five rules
  keep it usable:
  - **Admission is earned.** Point at an item and name the ROADMAP success criterion that fails if
    it never ships. If you cannot name one it belongs in `Issues/`. Membership in this file
    *is* the claim that the item blocks the release, so an unearned item makes the claim worthless
    for every other item too. **Exception: an internal fix the user admits** (a correctness or
    hygiene defect in the library, with no user-visible criterion behind it) needs no ROADMAP
    criterion -- the user's decision is its admission (Todd, 2026-10-05). It goes in the
    `### Internal fixes` bucket at the end of the release, outside the theme join -- or, when it is a
    model's own defect or a gap between the families, in `### Model fixes and parity` just before it
    (Todd, 2026-10-17).
  - **An item is a `####` heading that reads cold**, then a metadata line, then a body ending in an
    anchor. The heading states the problem in no term that exists only inside Mila; the body carries
    whatever detail the work needs, and says so plainly when the finding is an absence rather than a
    location.
  - **Status lives in the metadata line** — `open`, `in progress` or `done`, then area tags from
    [Tags.md](Issues/Tags.md) — and never in the prose. No dates, no "GREEN", no findings, no
    measurement tables. **Disposition is a file in `Issues/`, not a tag** — parked is
    `Future.md`, next cycle is `Vnext.md`.
  - **Done means deleted**, in the same commit as the work. `done` is a **working-tree marker only** —
    it makes finished items visible while the change is reviewed, and the commit that lands the work
    deletes them. **No `done` is ever committed.** The commit that landed the work is the record; a
    finding worth reusing goes to the owning spec or to memory.
  - **The gate is the entry count, and it only goes down.** A release in flight burns down, so an
    addition is paired with a removal, or it is a deliberate admission that scope grew. **What
    bounds the file is the release it describes and the date that release carries, not a fixed
    number** — a dated release whose scope drains back to `Vnext.md` is a stronger bound than a
    count, and it is the one v0.21.0 runs on.
- **`Issues/`** — everything upstream of that commitment; the funnel and its categories, with
  the flow and the rules in [`Issues/README.md`](Issues/README.md). `Untriaged.md` is
  untriaged capture, one line per entry, and is **lossy by design**: an entry that has sat there
  **ninety days** is deleted unexamined. Triage runs at the release-prep commit and whenever
  `Untriaged.md` passes twenty entries, and gives every line a destination — `BACKLOG.md`, a
  category file, or deletion. A category names **what happens to an item**, never what it is about.
  **`Vnext.md` has no expiry** and drains by theme extraction instead; the promotion rules — and the
  reason the success criteria are written *before* the item list — are in that README.
- **The GitHub Release body** — one curated summary per **publish**, authored from that tag's commit
  range at release time. A patch tag gets none, which is what keeps GitHub's "Latest release" badge
  on the version that exists on PyPI and Docker Hub. **There is no `CHANGELOG.md`**; it was deleted
  at `0.20.0` because it duplicated this body, written by the same hand from the same commits at the
  same moment. Do not recreate it.
- **`Version.txt`** — `MAJOR.MINOR.PATCH-dev+N` on `dev`, dropping the tail at the tag; bumped
  **before committing**. One stage, one tag per version, a dev build never tagged, minor steps by
  one. **`dev` carries the next patch by default** (`0.21.1-dev+1` after `v0.21.0`); promoting to a
  minor is a deliberate rename at release step 2. **A minor is a publish, a patch is a tag** — see
  [RELEASING.md](RELEASING.md) for the scheme and the split.

**GitHub Issues is the front desk; `Issues/` is the work queue.** Someone with no repo access
files there and gets a notification when it is fixed, which a file in a repository can never do.
The funnel inward is **manual** — a human decides which reports earn an entry — and for
anything user-reported **the GitHub issue stays the record while the entry is only a pointer
to it**, which is what makes the lossiness safe. Outbound, **GitHub is the whole mechanism** —
work offered to a contributor is filed there with the `good first issue` label by the triage pass
that decided it, never staged in a file here first, and what earns the label is capability the
library lacks rather than tidying it needs. Contributors looking past those read `BACKLOG.md` and
`ROADMAP.md`. "Issue" is ambiguous between the two directions only if the distinction goes unsaid;
this is it being said. GitHub Milestones and Labels remain an end-user triage layer, decoupled from
this workflow.

---

## Key Specifications

`Specifications/README.md` is the index: each document's role (design, notebook, plan, direction) and the area it decides. A decision made in a notebook or a plan is carried to the design that owns the area in the same change. A spec is the **design of record** for its area: where one exists, it decides, and a decision that contradicts it is either wrong or a spec edit — not a silent divergence. `OperationDispatch.md`, `Quantization.md` and `ModelDistribution.md` are the three that most often settle an argument.

Work is tracked across `ROADMAP.md` / `BACKLOG.md` — see **Work-Tracking Docs** above.
