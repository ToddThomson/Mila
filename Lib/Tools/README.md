# Lib/Tools

Developer tooling. None of it ships: the wheel excludes it, and a consumer building Mila via
FetchContent never configures it.

| Directory | Language | What it does |
|---|---|---|
| `AgentBatch/` | C++ | `mila-agent-batch`: Qwen 4 35B-A3B agents decoded as one batch, 1 to 8 of them, against the same agents taking turns with the draft head (`Specifications/Direction/DynamicDeployment.md` 14.6); CUDA |
| `ChatTemplates/` | Python | Renders the protocol tests' conversations through each checkpoint's own chat template, for their goldens |
| `ContextProfile/` | C++ | What a model configuration is worth to an agent at each context length it fits |
| `Converters/` | Python | HuggingFace weights and tokenizers to Mila format, per family |
| `Drafting/` | C++ | Whether a draft model pays on its target: what a verify costs, and how many drafts are accepted |
| `Evaluation/` | Python | Standard benchmarks (IFEval, GSM8K, RULER, BFCL) on Mila, transformers and llama.cpp from the same token ids, compared by document; Hugging Face Hub benchmarks (MMLU-Pro) run to their own definition and written as the model repo's result |
| `ExportArtifact/` | C++ | Artifact, package and local-store lifecycle |
| `ExpertRouting/` | C++, Python | `mila-expert-routing` records which experts Qwen 4 35B-A3B or Gemma 4 26B-A4B routes each token to; `make_expert_ranking.py` ranks each layer's experts from them for the load (`expert_ranking.safetensors` beside the weights); `expert_cache_report.py` replays the traces through expert caches of each size and policy, Mila's own placement among them; `make_prompts.py` writes the prompts with the checkpoint's chat template (`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` 7, `../Gemma/Gemma4Experts.md` 5); CUDA |
| `KvCacheDivergence/` | C++ | `mila-kv-cache-divergence` measures how far an FP8 or NVFP4 KV cache moves Qwen 4 35B-A3B's next-token distribution from a BF16 cache's at a given depth of a text, by KL divergence, with the cache's values rounded on the host between chunks, and last the network built with the FP8 cache |
| `QuantizationDivergence/` | C++ | `mila-quantization-divergence` measures how far each weight format moves Qwen 4 35B-A3B's next-token distribution from BF16's, by KL divergence, one layer resident at a time; it writes BF16's hidden states to `--reference` once and reuses them |
| `MetalMatrixTiming/` | C++ | Linear's matrix multiply on Metal, timed by each path and tile, each output checked against a double-precision reference; `mila-metal-product-timing` beside it times the library's own product, padded and not, and `mila-metal-quantized-timing` Linear's operation on FP8 or FP4 weights at a number of rows |
| `MetalModelTiming/` | C++ | Llama on Metal through `load` and `generate`, prefill and decode timed at llama-bench's shapes in FP16 and BF16, with memory against the plan and the working set |
| `MetalReport/` | C++ | What a Mac's GPU reports, and whether every Metal kernel compiles on it |
| `Mxc/` | PowerShell | Writes `Lib/Deps/mxc` for one MXC release, once per Mila release: Windows' library built here from source, unrouted, and macOS's and Linux's from Microsoft's release |
| `Measurement/` | C++ | Header-only harness: a network built from weights, scored teacher-forced; PG-19 books |
| `ReplyLatency/` | C++ | `mila-reply-latency`: the wait for a reply's first token when a short message is sent deep in a conversation, at each depth and message length, and which components it goes to, through the library's observation on CUDA and the device's own kernel times on Metal; `--draft-model` drafts, for what that adds to the wait |
| `SavedStateTiming/` | C++ | `mila-saved-state-timing`: a model's state saved and restored at each depth against the prefill it replaces, and with `--turns` the master's wait for its first token over a working agent (`Specifications/Apps/Assistant/AssistantMasterSession.md` 8.4); CUDA or Metal |
| `Publishing/` | Python | Uploads a model package to the HuggingFace Hub |
| `Quantization/` | Python | Fits, encodes and gates a sub-4-bit weight quantization scheme |
| `Tokenize/` | C++ | Trains, encodes and decodes vocabularies |

## Build

`CMakeLists.txt` here adds the C++ tools; the Python ones are run in place from a virtual
environment and are not part of any build.

`Tokenize` always configures. `ExportArtifact` configures only under `MILA_ENABLE_CUDA` — it reads
quantized weights back off the device, which needs a built, weights-loaded model.

Both are behind `PROJECT_IS_TOP_LEVEL` in `Lib/CMakeLists.txt`, so they build when Mila is the top
level project and not when it is a subproject.

`Measurement` is added from `Lib/CMakeLists.txt` directly, whenever the tools or the tests are, since
the tests link it and build without the tools. Include it after `import Mila;`.

## Converters

`convert_weights.py` and `convert_tokenizer.py` under `Gpt2/`, `Llama/` and `Gemma/`, over a shared
`MilaWeightWriter` in `common.py`. `Gemma/convert_drafter.py` converts Google's Gemma 4 draft model into a file of
its own, `drafter.*` (`Specifications/Dnn/Models/Gemma/Gemma4Mtp.md`). Converters write a model's weights in BF16, and a draft
model's packed where its package carries it so; quantization is otherwise a separate offline step — `Quantization/` for the sub-4-bit formats, `ExportArtifact` for FP8 and FP4. Requires PyTorch
and Transformers — see `Converters/README.md` for the interpreter constraint.
`Gemma/gemma_4_26b_moe/hf_gemma_router_reference.py` captures the HuggingFace router reference that
`Specifications/Notebooks/Gemma4MoE.md` Phase 5 gates against; it reads the router tensors by byte range and
needs no checkpoint download. Beside it, `hf_gemma_experts_reference.py` captures the Phase 6
expert-bank reference from `Gemma4TextExperts` on seeded synthetic weights, offline, and
`hf_gemma_moe_model_reference.py` captures the Phase 8 wiring reference: a tiny random Gemma 4 MoE
model, its logits, and its own checkpoint converted by `Gemma/convert_weights.py` at FP32 and BF16.
`Qwen4/` is Phase 0 of `Specifications/Dnn/Models/Qwen4/Qwen4.md` and the tooling of `Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md`
phase A: `hf_qwen4_tiny_reference.py` captures a tiny random `qwen4_exp` or `qwen4_moe` model per component,
`convert_weights.py` is the converter skeleton (BF16 or Qwen's FP8 checkpoint), `qwen4_phase0_gate.py`
runs the phase's gate, and `hf_qwen4_layer_stream.py` is the real model's reference, one decoder layer resident.
`hf_gemma_layer_stream.py` is the HuggingFace half of the 26B BF16 parity gate: it runs the real
checkpoint one decoder layer at a time and writes each layer's last-token hidden state and the
last-position logits. Run `--self-test` first — it proves the streamed driver bitwise against the whole
model, with two negative controls.

## Quantization

`quality_gate.py` drives four modules: `formats.py` (the level sets, grouping and codebook fitting),
`fit.py` (activation calibration and sequential GPTQ), `artifact.py` (Mila-named safetensors
emission) and `evaluate.py` (perplexity and greedy agreement against a BF16 reference).
`packing.py` is the packed-layout codec, held to `Src/Dnn/Quantization/Weight/Packing/CodebookPacking.ixx`
by a generated fixture the C++ oracle test bit-matches. Shares the `Converters/` virtual environment.

## ExportArtifact

Nine modes selected by flag. `ExportArtifact` with no arguments prints the full surface.

Producing an artifact:

- default — load a `.bin` with a quantization policy and write safetensors (GPU, loads the model)
- `--transcode` — rewrite a model file as safetensors tensor for tensor, no GPU and no numeric change

Packaging and the local store:

- `--package` — assemble a directory with a `mila.json` carrying real digests
- `--validate` — read every declared byte and report whether a package agrees with its manifest
- `--install` — install a package into the local model store
- `--rename` — rename an installed model, rewriting one record without moving bytes

Diagnostics:

- `--compare` — diff two artifacts
- `--fingerprint` — print a logits fingerprint for a fixed prompt, to diff two files that should
  hold the same model
- `--fetch` — pull one URL through Mila's own HTTP client and report byte count and digest. Takes a
  URL rather than a coordinate: what it exercises is the transport, below the level at which a hub
  knows anything. `--resume` continues from whatever the destination already holds, replaying it
  into the digest and sending a `Range` header, so the resume protocol the store uses for every
  large transfer can be driven on a small file:

```
ExportArtifact --fetch <lfs-url> probe.bin              # full copy, note the digest
# truncate probe.bin to any size
ExportArtifact --fetch <lfs-url> probe.bin --resume     # digest must come back identical
```

There is no upload here. Publishing is `Publishing/publish_model.py`, and the library itself never
uploads.

## ChatTemplates

`record_template_goldens.py qwen|gemma [--case NAME]` renders a fixed set of conversations -- tools, one and
several calls, results out of order, multi-turn, every template variable at each value -- through the
checkpoint's own `chat_template.jinja` with transformers' `render_jinja_template`, and prints each as a C++
literal. Those are the goldens `Lib/Tests/Dnn/Models/*/*.ChatProtocol.cpp` hold each protocol to
(`Specifications/Deployment/ModelHandle.md` P1). Needs `transformers` and `jinja2`, no PyTorch, and the checkpoint's
template in the HuggingFace cache.

## ContextProfile

`ContextProfile list` names the configurations; `ContextProfile run <configuration>` profiles one on the card
it runs on and writes `<configuration>.json` and a Markdown rendering beside it. Phase 1 of
`Specifications/Tools/ContextProfile.md`: fit at each band (the planner, nothing allocated), loss by band (G2's
protocol on PG-19), and recall at depth (records planted in a conversation of tool results, each asked
for from the end of it). `--bands`, `--arms`, `--books` and `--conversations` narrow a run; with no
`--bands` it profiles 16K, 32K, 64K, 128K and the planner's own choice, every one that fits. CUDA-only.

## Drafting

`Drafting verify-cost` times what checking K drafted tokens costs Gemma 4 12B at Q4_0, against one decode, at
each `--depths` (default 8192 and 65536), for K from 1 to `--max-draft`. The decode is the replayed step a model
runs; the verify is the prefill path from the same rewound position, with the head on the last row and on every
row. `Drafting drafter-parity` runs Google's draft model from the 12B's state after a PG-19 prompt and dumps each
step's inputs, both caches and its logits; `Converters/Gemma/hf_gemma_drafter_reference.py --dump <dir>` runs
HuggingFace's drafter on the same inputs and gates the two. Stage 1 of `Specifications/Dnn/Models/Gemma/Gemma4Mtp.md`, section 5.1.
CUDA-only.

Four more are for Qwen 4 35B-A3B's own draft head (`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md`, decision 7).
`mila-qwen4-draft-recorder` generates replies and writes the last layer's streams, every layer's routings and the
tokens, a row a token. `qwen4_draft_acceptance.py`, run in Evaluation's virtual environment, runs the head over those
records and reports how many of K drafts the reply accepts; given `--pass-ms`, `--draft-ms` and `--undo-ms` it turns
that into tokens a second for each number of drafts and each probability to stop at. `mila-qwen4-verify-cost` times
`decodeTokens` over several tokens along a record, called and replayed, checks its logits against decodes, and times
the rewind that drops a rejected token and one expert bank with its experts shared and not. `mila-qwen4-draft-rate`
times whole replies through `Qwen4Model::generate`, with `--head` and without, and reports the tokens each round kept;
`--partings` says how far apart the model scores two runs' greedy replies where they first differ.
CUDA-only.

## Evaluation

Paired benchmark evaluations: one engine against another on the same token ids, compared by document.
`run_arm.py hf|mila|llamacpp --output <run>` runs lm-eval tasks (IFEval, GSM8K, RULER with `--per-band`) on
HuggingFace transformers, MIS or `llama-server`; `run_bfcl.py` runs BFCL against a server, with `reference_server.py`
as its transformers arm. `compare_arms.py <run>/hf <run>/mila` pairs the two by document and reports the score
difference with its interval, the answers each arm alone got right, and how often the replies match exactly. Its
first use is Mila BF16 against transformers on Llama 3.2 3B, which is the noise floor a quantized build is read
against. `run_inspect.py` runs a benchmark registered on the Hugging Face Hub (MMLU-Pro) through inspect-ai, to the
benchmark's own `eval.yaml`, and `eval_results.py` writes the mila arm's score as the model repo's
`.eval_results/<task>.yaml`, which the Hub shows on the model page and in the benchmark's leaderboard.
`run_hermes_tasks.py` runs Hermes Agent, Codex or Claude Code through MIS on a fixed set of real-world tasks, each with its own check.
`run_long_job.py` has one of them do a job of hours, in one conversation or a step at a time from a plan it writes.
`Evaluation/README.md` covers setup and the reading of a report; `Specifications/Tools/ModelEval.md` is the design.

## Publishing

`publish_model.py <package-dir> --repo <owner>/<name> [--dry-run]` validates before it uploads and
verifies after, and is safe to re-run — anything already correct on the Hub is skipped. It takes a
package directory built by `ExportArtifact --package`, and nothing else.

`Publishing/README.md` is the process end to end: convert, quantize, card, package, install, publish.

## Tokenize

`tokenize <train|encode|decode|help> [options]`, over char and BPE tokenizers. `tokenize help`
prints the full option set.
