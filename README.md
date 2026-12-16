# Mila

**A C++23 library for local LLMs at the metal — inference and training, built from explicit neural-network components you can read and understand.**

*Mila is a **craft project** — built for working at the metal: understanding exactly what every forward pass, gradient, and kernel does, which is also how you make them fast. Mastery is what that craft leads to.*

Mila is built for researchers, engineers, and developers who find high-level frameworks too opaque—who want to understand exactly what happens in every forward pass, trace every gradient,
and write kernels that do precisely what they intend. No autograd engine. No runtime
dispatch magic. Just C++23, CUDA, and full control.

> *Current release: `0.20.0`. Mila is pre-1.0, and breaking changes are expected between releases, so pin a tag.*
> *Active development lands on the [`dev`](https://github.com/ToddThomson/Mila/tree/dev) branch; `master` tracks tagged releases.*
> *See the [Roadmap](https://github.com/ToddThomson/Mila/blob/dev/ROADMAP.md) for what comes next.*

---

[![master](https://github.com/ToddThomson/Mila/actions/workflows/build-pipeline.yml/badge.svg?branch=master)](https://github.com/ToddThomson/Mila/actions/workflows/build-pipeline.yml?query=branch%3Amaster)

---

## What Mila Is

Mila is a component-based neural-network library for local LLMs, crafted so that **device and precision are chosen at compile
time, every forward and backward pass is explicit, and every gradient is yours to inspect**.

There is no hidden execution engine. When you call `forward()`, you know exactly what runs.
When you call `backward()`, you know exactly what accumulates. The architecture is designed
to be read, understood, extended, and challenged.

That philosophy fixes Mila's product shape: a **library plus a small family of apps**,
distinguished by who closes the generation loop. **Mila Assistant** closes it for a person at their
own computer, with an agent that works on their files and asks before it acts; **Chat** closes it
in-process with a human at the prompt; the **Mila Inference Server (MIS)** serves it over OpenAI- and
Anthropic-compatible APIs, so agent harnesses such as Codex and Claude Code can drive Mila. Mila is a
**library, not a framework**: your application owns `main()`, the loop, and the tools — Mila makes the
model an ordinary C++ object inside them, and its agents API, `Mila::Agents`, puts that object to work
when you want an agent rather than a model.

Mila does not try to run everything the way the industry standards do — llama.cpp and vLLM already
do that. It aims instead to *crest the wave*: to run the current best local models as they arrive
and put them within reach on home and edge hardware — a 12 GB card on your desk, not a rack in a
datacenter. A short, curated set, each one raised from the metal and held to parity or better. Not a
model zoo, and not second-best on the models it runs.

**This makes Mila well-suited for:**
- Researchers implementing novel architectures who need full visibility into compute
- Engineers studying training dynamics, gradient flow, or numerical precision
- Developers building custom CUDA kernels who want structured, modern C++ around them
- Anyone who learns best by reading code that does not hide what it does

---

## Design Principles

**Explicit over implicit.** Forward and backward passes are implemented manually per
component. Gradient flow is auditable by design, not by accident.

**Type safety at compile time.** Device type and precision are template parameters.
A CPU tensor and a CUDA tensor are different types. Mixing them is a compile error,
not a runtime surprise.

**Ownership is clear.** Every component owns its parameters and gradients. Composition
is explicit. There is no shared global state.

**C++23 throughout.** Modules, deducing-this, std::format, concepts — Mila is written
in modern C++ and intends to stay there. No header soup. Fast incremental builds with Ninja.

**CUDA-native.** Matrix operations via cuBLASLt. Hand-written kernels where control
matters. Vectorized memory access throughout — float4 for FP32, uint4 for BF16.

**Precision and quantization.** BF16 is the primary reduced-precision compute target — it
matches FP32's exponent range, avoiding overflow and underflow without loss scaling, with
native Tensor Core support on Ampere and newer. FP16 is not a Mila target; BF16 supersedes
it for all current use cases. Weight quantization is a compile-time decision — a
`TWeightQuantization` policy on `Linear`, with no runtime dispatch. Weights reach it one of two
ways: a published model arrives already quantized, in safetensors that declare their policy, and
refuses to load as anything else; BF16 weights you convert yourself are quantized to FP8 or FP4 as
they load. FP8
(`PerChannelFp8<>`) fits 8B-class models in a 12 GB budget through per-channel BF16→FP8_E4M3
with cuBLASLt mixed-precision GEMM, and needs SM 8.9 or newer. FP4 E2M1 (`PerGroupFp4<128>`)
halves weight storage again — packed nibbles dequantized per group inside the GEMM, on SM 8.0
and newer. Below four bits, codebook policies (`PerGroupCodebook2`, `PerGroupCodebook3`) carry
tables fitted offline against calibration data.

---

## Model Families

Mila's validated targets, in priority order — the current best local models that fit home and edge
hardware.

### Qwen 3.8 27B — the largest

The biggest model Mila runs, on a single 16 GB card at FP4. Its attention is hybrid: 48 of its 64
layers are Gated DeltaNet recurrences carrying a fixed-size state, and only 16 are full attention,
so context costs far less memory than the parameter count suggests. It reasons before it answers
and it calls tools.

Token-for-token comparison is not available here — a BF16 27B fits no card on hand to compare
against — so the bar is perplexity on wikitext-2, held under a threshold written down before the
sweep that tested it. Hidden states are checked against a HuggingFace reference one decoder block
at a time.

### Gemma 4 12B

Gemma 4 12B Instruct runs the full Gemma 4 architecture — per-layer sliding-window local/global attention, dual local/global RoPE,
GeGLU, RMSNorm, and final logit softcap — validated **token-for-token against HuggingFace**.

- **Fits a 12 GB consumer card at FP4**, with a large context window: weight-tying reclaims ~2 GB and
  a bounded-KV sliding-window ring cache holds persistent KV growth to the global layers, so long
  chats stay inside the budget.
- **Tensor-core flash-attention prefill** — a warp-tiled flash-attention kernel on the sliding local
  layers.
- **On-device sampling** — logits never leave the GPU; only the sampled token is read back.
- **Native tool calling** — Gemma's trained tool grammar, reconciled byte-for-byte to Google's
  canonical chat template, driven end-to-end through MIS by agent harnesses (Codex CLI, Claude Code)
  across plain-chat, single-tool, and tool-result-resume flows.

### Llama 3.x

Mila's primary validated inference lineage — Llama 3.2 1B, 3.2 3B, and 3.1 8B — built from RMSNorm,
SwiGLU, Grouped Query Attention, and RoPE, with BPE tokenization and HuggingFace weight
conversion. Each is validated **token-for-token against HuggingFace**: 1B at FP32, 3B at BF16, and the
quantized paths (FP8 E4M3 per-channel, FP4 E2M1 per-group) against that baseline. Llama 3.1 8B at FP4
(~6 GB) is the small-footprint workhorse — it fits a 12 GB card with room to spare — with FP8 as the
finer-precision alternative.

### GPT-2 — where it started

GPT-2 is where Mila began — built from scratch in the spirit of Karpathy's [`llm.c`](https://github.com/karpathy/llm.c)
and its ethos of *understanding a model by building it*. Mila took that in its own direction — a
component-based C++23 library rather than a single file, but the same conviction that a language model
should be readable all the way to the metal. The full stack — BPE tokenizer, learned positional embeddings, multi-head attention,
MLP, and KV-cache — is validated **token-for-token against HuggingFace** (greedy and sampled). It
remains Mila's training reference — the Bard sample trains a GPT-2 from scratch — and the simplest
place to read one token's journey end to end.

---

## Current Status — first production release

`0.20.0` is Mila's first production release: validated, packaged and documented. Mila is pre-1.0,
and breaking changes are expected between releases — an API-stability promise is a separate 1.0
decision.

It ships inference and training as one package. Inference covers Llama 3.2, Llama 3.1, Gemma 4 and
Qwen 3.8, each checked against HuggingFace; GPT-2 is the training reference, and the MNIST and Bard
samples train against the current API. Training a Llama is not part of this release.

See the [release notes](https://github.com/ToddThomson/Mila/releases) for what this release
contains and [ROADMAP.md](https://github.com/ToddThomson/Mila/blob/dev/ROADMAP.md) for what comes
after it.

---

## Validated Capabilities

The complete validated surface — the model paths from **Model Families** above, plus the components,
tokenizers, and tooling beneath them.

| Capability | Status |
|---|---|
| Qwen 3.8 27B inference — FP4 E2M1 per-group quantization | Validated — 15.1 GiB, fits a 16 GB card |
| Qwen 3.8 27B — hidden-state parity against HuggingFace | Validated — one decoder block at a time |
| Gemma 4 12B Instruct inference — greedy decode | Validated against HuggingFace (token-for-token) |
| Gemma 4 12B Instruct — FP4 E2M1 per-group quantization | Validated — runs a large context window in 12 GB (weight-tying + bounded-KV ring) |
| Llama 3.1 8B inference — FP4 E2M1 per-group quantization | Validated — ~6 GB, fits 12 GB |
| Llama 3.1 8B inference — FP8 E4M3 per-channel quantization | Validated — ~11.6 GB at ctx 8192 |
| Llama 3.2 3B inference — FP4 E2M1 per-group quantization | Validated — coherent generation |
| Llama 3.2 3B inference — FP8 E4M3 per-channel quantization | Validated — coherent generation |
| Llama 3.2 3B inference — greedy decode at BF16 | Validated against HuggingFace |
| Llama 3.2 1B inference — greedy decode at FP32 | Validated against HuggingFace |
| GPT-2 inference — greedy and sampled | Validated against HuggingFace |
| Two-phase KV-cache — prefill + decode | Complete |
| HuggingFace Gemma weight converter | Complete |
| HuggingFace Llama weight converter | Complete |
| HuggingFace GPT-2 weight converter | Complete |
| Model store — install, list, remove; shared by Chat and MIS as separate processes | Complete |
| Model install from HuggingFace — digest-verified | Validated — installed independently on Windows (C++) and Linux (Python), byte-identical files |
| Published models — Qwen 3.8 27B FP4, Gemma 4 12B FP4, Llama 3.1 8B FP4, Llama 3.2 3B FP4 (`mila-llm`) | Complete — ungated; licence and notice travel with the weights |
| Model packaging and publishing — manifest, package, publish | Complete |
| Instruction following — Llama 3.2 3B Instruct | Validated |
| Tool calling framework | Complete |
| Chat CLI | Complete |
| Mila Inference Server (MIS) — OpenAI/Anthropic wire | Validated — Codex and Claude Code CLI round-trips on Gemma 4 12B FP4 |
| MNIST training — ~97.9% test accuracy | Complete |
| AdamW optimizer | Complete |
| cuBLASLt Linear — forward + backward | Complete |
| LayerNorm, RMSNorm, GELU, SiLU, Softmax | Complete |
| SwiGLU MLP — forward + CUDA kernel | Complete |
| Multi-Head Attention — forward + backward | Complete |
| Grouped Query Attention — GQA with KV-cache | Complete |
| Sliding-window attention — per-layer local/global, dual RoPE (Gemma 4) | Complete |
| GeGLU FFN (Gemma 4) | Complete |
| Final logit softcap (Gemma 4) | Complete |
| RoPE — rotary positional encoding | Complete |
| BPE tokenizer | Complete |
| SentencePiece tokenizer | Complete |

Published models are FP4, as the published-models row lists. The FP8 and BF16 rows are reached by
converting a checkpoint yourself ([getting-started.md](https://github.com/ToddThomson/Mila/blob/dev/getting-started.md), section 5b) and choosing
the precision at load.

---

## Agents — `Mila::Agents`

*On the [`dev`](https://github.com/ToddThomson/Mila/tree/dev) branch, for 0.21.0.*

The models API makes a model an ordinary C++ object; the agents API puts one to work. It comes with
`import Mila;`, and Mila Assistant and Chat are both built on it.

- **`Agent`** — a model and its turn. It streams the reply as the model writes it, routes reasoning,
  answer and tool calls by the model's own chat template, runs the calls, and goes round again until
  the model answers.
- **`Session`** — what the program gave the agent, and the conversation, kept apart from the model.
- **`ToolGate`** — the one path a model's call takes to a tool: its arguments checked against the
  tool's schema, the person's rules and their answer when a call needs one, and the call's limits.
- **Grants** — the folders a tool may read or change, given by the program and checked on every path
  a call names.
- **Provided tools** — files (`list_folder`, `read_file`, `find_files`, `search_text`, `write_file`,
  `edit_file`) and web pages (`read_web_page`). An application chooses which to offer, and every other
  tool is its own.
- **Contained programs** — a command the model runs is held to its grant: it sees the folders the grant
  holds, and reaches the network only when the call asks for it.
- **Limits and compaction** — how far one response may run (rounds, time, reply tokens, tool time and
  result size), and what happens when a conversation outgrows the model's context.

---

## Apps

The library plus a small family of apps, each closing the generation loop for a different
consumer, and `mila-store`, which installs and removes the models they run.

### Mila Assistant — a person and their work

*On the [`dev`](https://github.com/ToddThomson/Mila/tree/dev) branch, for 0.21.0.*

Located under `Apps/Assistant`. A desktop app for a person rather than a developer: the model runs on
their own computer, so what they tell it stays there. A first run installs a model that suits the
computer. Lasting work becomes a project with a folder of its own, where Mila writes files and runs
builds and tests; work of several steps is planned with the person before it starts, and Mila asks
before using a tool they have not allowed. Its workspace keeps the person's projects, chats and what
Mila did in them. The agent is `Mila::Agents`, the same one Chat runs.

### Chat — a human at a prompt

```
You: In one sentence, what is a KV-cache?
Mila: It stores the key and value tensors from earlier tokens so each new token attends
      over them instead of recomputing the whole sequence each step.
```

Located under `Apps/Chat`. An instruction-following chat harness that closes the
loop in-process with a human at the prompt — models load through the two-phase (prefill + decode)
KV-cache pipeline, with model hot-switching (`/model load <name> [quant]`) and tool calling. Models
come from the local store, and a fresh store has none: `/model list --online` lists what Mila
publishes, `/model install <name>` installs one, and `/model list` shows what is installed and
what each costs in memory. On a 12 GB card, Gemma 4 12B FP4 runs a large context window.

### Mila Inference Server (MIS) — an agent harness over the wire

Located under `Apps/Server`. Serves the generation loop over OpenAI- and Anthropic-compatible
APIs, so an agent harness you did not write — Codex, Claude Code — can drive Mila from another
process.

---

## Samples

Everything lives under [`Lib/Samples`](https://github.com/ToddThomson/Mila/blob/dev/Lib/Samples/README.md),
split by what it is for.

### Quick Start — getting Mila running

[`Lib/Samples/QuickStart`](https://github.com/ToddThomson/Mila/blob/dev/Lib/Samples/QuickStart/README.md)
holds one directory per path to a first run. Both do the same thing — one prompt in, tokens
streamed out, same model and template — so they read side by side with only the language
differing. **Python** is `pip install mila-llm` and a script; **C++** is a standalone CMake
project whose `CMakeLists.txt` doubles as the worked example of depending on Mila with
`FetchContent`, the supported consumption path for a C++23 module library. Both need a CUDA GPU
and a model in the local store. See also
[getting-started.md](https://github.com/ToddThomson/Mila/blob/dev/getting-started.md) for the
long-form version, including building Mila from a clone.

### Demonstrations — what Mila does

**MNIST Classifier** (`Lib/Samples/MNIST`) trains a 3-layer MLP to ~97.9% test accuracy —
the full training loop: data loading, forward pass, loss, backward pass, AdamW step.

**Bard** (`Lib/Samples/Bard`) trains a small GPT-2-style transformer on Tiny Shakespeare to
coherent, Shakespeare-structured text — the transformer counterpart to MNIST's MLP.

---

## Build

### Prerequisites

| Requirement | Version |
|---|---|
| C++ compiler | MSVC (Visual Studio 2026 18.6.2+) on Windows; Clang 22+ on Linux, with libstdc++ 15 or libc++ 17 |
| CUDA Toolkit | 13.4 |
| CMake | 4.0 or newer |
| Git | 2.x or newer (validated on 2.54.0) |
| Doxygen | latest (optional — docs only) |
| C++ Standard | C++23 |

Ninja is the recommended generator — significantly faster than MSBuild for
incremental C++23 module builds.

Mila builds against CUDA 13.4, the version its CI builds with, and moves to each new CUDA
release once NVIDIA publishes its Ubuntu 26.04 build image.

On Windows, use Visual Studio 2026 18.6.2 or newer — earlier 2026 builds have a regression
that breaks the C++23 module build.

On Linux, **Clang compiles the C++23 module units and GCC is nvcc's host compiler for the `.cu`
files**, which contain no modules. The two carry different requirements: CI and the container use
clang-22 with gcc-15 as the host. Clang 21 cannot build Mila. Its standard library must ship a
`std` module, which libstdc++ 15 and libc++ 17 do. GCC cannot be used for the module units: 14.2
and 15 fail to compile them, and GCC 16 has not been tried.

Git must be installed and on `PATH`: the first CMake configure fetches dependencies via CPM
(`git clone`), so it is needed beyond the initial repository clone. GitHub Desktop is an
optional convenience, not a requirement.

`MILA_ENABLE_DOCS` is `ON` by default, and building the API docs needs Doxygen. Without it
installed you still get a normal library build — the configure prints a warning and offers no
`docs` target.

### Quick Start

```bash
git clone https://github.com/toddthomson/mila.git
cd mila
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMILA_ENABLE_TESTING=ON
cmake --build build
ctest --test-dir build
```

`MILA_ENABLE_TESTING` is already `ON` for a clone like this one, so the flag above is explicit
rather than required. It is `OFF` when Mila is embedded in another project, which is what keeps a
consumer from building Mila's tests. Pass `-DMILA_ENABLE_TESTING=OFF` for a library-only build.

### Visual Studio

Open the repository folder — Visual Studio detects CMakeLists.txt automatically.
Select the Ninja generator and Release configuration. Build with F7.

### Linux (native / WSL)

On Linux — including WSL 2 — build with Clang against the bundled CMake presets. Requires
Clang 22+ and CUDA 13.4:

```bash
cmake --preset linux-clang-release
cmake --build out/build/linux-clang-release
ctest --test-dir out/build/linux-clang-release
```

`linux-clang-debug` is the Debug equivalent. The `linux-clang-cpu-debug`/`-release` presets
build the CPU-only configuration (`MILA_ENABLE_CUDA=OFF`) — the same path the CI test ratchet
exercises, requiring no CUDA toolkit.

### Docker

A development container provides a reproducible Linux build toolchain (CUDA 13.4,
Clang 22 with a gcc-15 nvcc host, CMake 4.x, Ninja) — the simplest way to build Mila without
installing the toolchain locally, for example from WSL. It mounts the repo at `/mila` with GPU access.

```bash
# Build and start the dev container (requires the NVIDIA Container Toolkit for GPU access)
docker compose -f Docker/docker-compose.yml run --rm mila-dev

# Inside the container:
cmake -S . -B out/build/linux-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DMILA_ENABLE_TESTING=ON
cmake --build out/build/linux-release
ctest --test-dir out/build/linux-release
```

VS Code users can instead **Reopen in Container** — see `.devcontainer/`.

Model weights are not included. The image sets `MILA_CACHE_DIR=/mila/Data/Models/Store`, which sits
on the repo bind mount, so a model installed with `/model install` survives `run --rm` and is the
same store the host uses — install it once from either side.

> To run a model without building anything, use the slim runtime image published as
> `toddthomson/mila-llm:<version>-runtime`. The two commands are on
> [mila.toddt.me](https://mila.toddt.me/library/#evaluate).

---

## Documentation

Site: https://mila.toddt.me — including the
[blog](https://mila.toddt.me/blog/) on the CUDA kernels and architecture work.

API reference: https://mila.toddt.me/api/

Both are rebuilt when the site is published, so the API reference tracks `dev` as of the last
publish rather than the last release.

---

## Contributing

Mila welcomes contributors who share its philosophy. Work offered to new contributors is on GitHub
under the [`good first issue`](https://github.com/ToddThomson/Mila/labels/good%20first%20issue)
label; [BACKLOG.md](https://github.com/ToddThomson/Mila/blob/dev/BACKLOG.md) and
[ROADMAP.md](https://github.com/ToddThomson/Mila/blob/dev/ROADMAP.md) show the work that moves the
current release.

1. Fork the repository and create a branch from dev
2. Make changes with clear, focused commits
3. Ensure new components include forward and backward pass tests
4. Open a pull request targeting dev

New contributors: [getting-started.md](https://github.com/ToddThomson/Mila/blob/dev/getting-started.md) walks through a fresh clone,
build, running inference, and opening your first PR.
See [CONTRIBUTING.md](https://github.com/ToddThomson/Mila/blob/dev/CONTRIBUTING.md) for coding standards and the pull request process.

---

## Attributions

For research and open-source acknowledgements, see [ATTRIBUTIONS.md](https://github.com/ToddThomson/Mila/blob/dev/ATTRIBUTIONS.md).

---

## License

MIT License — see [License.md](https://github.com/ToddThomson/Mila/blob/dev/License.md) for details.
