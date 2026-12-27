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

`in progress` · `gemma` · `mila-src` · `apps`

The 12B is **encoder-free** (`Gemma4UnifiedForConditionalGeneration`): no vision tower and no audio
encoder. An image is resized and cut into 48-pixel patches, at most 280 soft tokens, each through a
small embedder (about 50M parameters) into the decoder; an audio clip is 40 ms frames of raw 16 kHz
samples, each through one projection. `convert_weights.py` skips both. The image tokens of one picture
attend each other in both directions; that mask, the largest piece, is built (`+35`, `Gemma4Modality.md` 5.4):
Gemma's two flash prefill kernels take per-row key bounds, and every other prefill path refuses an image run.
Work left, in section 7's order: the image embedder (about 50M parameters), soft-token placement, a prompt that
carries media, prefill chunks that never split an image's run, and prefix reuse keyed on the media rather than
its token ids; the resize, matched to torchvision's; audio, a 40 ms framing and one projection; Chat accepting an
image or a clip (`/image`, `/audio`, 2026-10-04), the inference server's content blocks in both protocols,
the binding; converter, manifest and footprint. In this release the applications pass media to the model
directly; reaching it through `Mila::Agents`, and selecting a modality in a deployment request, are v0.22.0's.

A deployment without a modality should not sample its markers. On 2026-09-28 the 12B sampled `<image|>` (258882)
mid-sentence in a text-only Chat session, losing the rest of a pun. The sampler now never draws any of Gemma 4's
seven markers (`GemmaModel::suppressedTokens`, `TokenSampling.md` 3.3); a deployment that selects a modality takes
its own markers out of that list.

Gate: embedder parity against HuggingFace, then token for token on an image prompt and on an audio
prompt; Chat answers about an attached image and an attached clip.

`ROADMAP.md`, Gemma 4 Complete success criteria · `Specifications/Dnn/Models/Gemma/Gemma4Modality.md`

#### The 26B-A4B's vision tower is dropped when it loads

`open` · `gemma` · `mila-src`

The 26B-A4B checkpoint carries a vision tower -- 27 layers, 1,152 wide, about 411 million parameters,
about 820 MB at BF16 and 410 at FP8 -- and the loader skips its 355 tensors (`Gemma4MoE.md`). The image
path the 12B's work builds (soft-token placement, templates, the application surface) carries over; the
tower is the new piece. On the 16 GB card its bytes are about 39K tokens of the 26B's context, so it is
selected by a deployment rather than always built, and the memory levers are what make it worth
selecting. First to drain if the date presses. Gate: tower parity against HuggingFace, then an image
prompt token-for-token, at a context the plan states.

`ROADMAP.md`, Gemma 4 Complete success criteria · `Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 4

#### Gemma caches each global layer's keys and values separately, though its checkpoint makes them equal

`open` · `gemma` · `mila-src` · `measured`

On Gemma 4's global layers K = RoPE(k_norm(x)) and V = v_norm(x) from one projection, and the cache holds
both. Storing one tensor and rotating the keys inside the attention kernels -- from the same angle
function, `Rope.Angle.cuh` -- returns about half the global cache. Both deciding measurements passed on
2026-10-01: one stored tensor serves both, and rotating 64 pairs on read costs 0.69 of today's two-tensor
read at 64K (`RopeInAttention.md`). The context profile then gave it its reason (2026-10-04): the
26B-A4B is reliable to 96K on recall and loses the middle of a conversation at 128K, while it fits 64K
today -- so the bytes buy the 96K it is good for, or its vision tower at a useful context, rather than
128K. Applies to the 12B's global layers as well. The kernels' shape is open.

Gate: G2's books and recall at depth equal to storing both; the 26B-A4B plans its measured reliable
depth on the 16 GB card.

`ROADMAP.md`, Gemma 4 Complete success criteria · `Specifications/Dnn/Components/Attention/GQA/RopeInAttention.md`

#### A Gemma reply longer than about 1,024 tokens costs the next turn a full prefill

`in progress` · `gemma` · `mila-src` · `measured`

Gemma's sliding layers keep a ring of `window + prefill_chunk - 1` rows (2,047 at chunk 1024,
`SlidingWindowKvCache.md` D2). Writing more than about 1,024 tokens past a position overwrites the window
its continuation attends to, so a rewind to it is refused -- correctly -- and the caller prefills from 0:
`GemmaModel` reuses a prefix only when the rewind is accepted. Thinking-off replies never reach it;
reasoning replies run to thousands of tokens (ContextProfile's thinking runs, 2026-10-04), and a full
prefill is about 100 s at 128K on the 12B. The window is the architecture's; the finite rewind horizon is
the ring's, a memory optimization. Work: what Qwen does for its recurrent state -- `savePosition` copies
the sliding layers' last window, and a rewind to the saved position puts it back -- bounded by the window,
not the context. Size by arithmetic from the packages' config, the ring being 2 bytes a value whatever the global
cache's format: 320 KB a position on the 12B (40 sliding layers x 8 heads x 256 x K and V), 335 MB a window; 200 KB and
210 MB on the 26B-A4B. Design as discussed (2026-12-03), not yet a spec: the copy is in pinned host memory on
CUDA, counted by the planner on the Mac; it is taken only when a write is about to overwrite the oldest row the
return needs, so a turn that stays within the ring's spare rows costs nothing; it holds the window plus a margin, since
with thinking off the next prompt parts a few tokens before the saved point (the empty thought the history drops); a
restore writes the rows back to their ring slots, the global layers needing nothing. The position to protect is where
the turn's rendered history ends (`RoundPrompt::rendered_tokens`), which the agent knows and the model cannot always
tell (a framing changed mid-turn); a hint in `GenerateParams` reopens `PromptCaching.md` 3's "no hint", still to decide. The Mac's reading rate is the hardware's, not Mila's: 0.99 of llama.cpp's on the 12B from empty and 0.91 after
4,096 (`Notebooks/MetalRates.md` 7), so not reading again is the only lever there. Built as the first use of a
session's saved state (*The Desktop Agent*, "A model reads a conversation again whenever it turns from one
conversation to another"; `Apps/Assistant/AssistantMasterSession.md` 8.2), which copies the ring whole. Built: `savePosition`
copies every ring whole at each prompt's end, and a rewind to that point, or as far before it as a ring rewinds,
puts them back; `GemmaModel` returns to the previous prompt's end when the rewind its history allows is refused. Left:
a turn of several rounds saves at its last round's prompt, so a next prompt that parts from the history earlier in
the turn still reads again -- the rendered-history hint above, still to decide; and the gate's measurement.

Measured in Mila Assistant on the Mac (2026-12-02, 12B Q4_0, chunk 1024, the Hello World project): the first message after
a turn that wrote about 1,300 tokens in 21 rounds waited 60 s for its first token, its whole prompt of about 6,300 read
again; the two after it, after short replies, 3.0 s and 2.5 s. Within a turn every round after the project was made reused
all but what it added.

Gate: a turn after a reply of any length resumes without a full prefill, measured on the 12B at 128K;
the reply identical to the one the same reuse gives after a short reply.

`ROADMAP.md`, Gemma 4 Complete success criteria

#### Announce the Gemma 4 26B-A4B mixture of experts

`in progress` · `gemma` · `distribution`

Landed in `Lib/Src` during rc.1 — the router and expert bank, wired into `GemmaModel` with FP4 and Q4_0
expert banks and a streaming converter, gated against HuggingFace at BF16, FP4 and Q4_0. It appears in no README
capability row, no CLAUDE.md target and no release note, because no published package uses it, so no end user
can install it.

Held out of v0.20.0. A package alone would have published it below every other model Mila
ships; its kernels now run at llama.cpp's rates or above (`ModelFamilyParity.md` §8.2, G5b), and it waits on the
rest of `Gemma.md` §10.7's bar: quality
across the planner's range, by the method `ModelFamilyParity.md` §9 item 18 settles; decode replay gated
equal to the called path on a routed network; active parameter bytes in the plan and in Chat's display;
the model run through Chat, the inference server and the Python binding, tool calls included -- the server with
Codex and Hermes (`+79`, `+80`) and Chat (`+82`) have run it live; the binding is not checked. Then the
package, its card and the capability row. A first publish, so it is not held for the 12B's.

`Specifications/Dnn/Models/ModelFamilyParity.md` §8.2, G6

#### Gemma 4 12B at 4 bits predicts worse the longer the context, and Mila cannot run the weights Google trained to prevent it

`in progress` · `gemma` · `quantization` · `mila-src` · `measured`

Measured on one PG-19 book inside a model turn: Mila's FP4 package costs +0.19 nats per token over BF16
in the first 8K, rising to +0.69 by 32K and still rising through 262144. Google's quantization-aware
weights rounded to Q4_0 (32-element groups, FP16 scale) cost +0.03 through 32K, and Google's own Q4_0
GGUF in llama.cpp agrees within 0.007. The same weights in Mila's FP4 cost +0.24, so the benefit holds
only in the format they were trained for. The measurement's question is answered by per-token loss
against BF16, not the KL divergence first planned; the gap is large enough that KL would not change it.

Work: a `PerGroupInt4<32>` symmetric weight policy -- OperationTraits rows, decode matvec and prefill
GEMM, footprint at 4.5 bits per weight -- selected through `LanguageModelConfig` and exposed in Chat's
quantization modes and the binding. The prefill quantizes its activations to INT8 with one scale per 32
values and multiplies on the INT8 tensor cores, since a BF16 prefill cannot keep pace with llama.cpp
(`Quantization.md`, Q4_0 decision 4); the long-context curve gates that rounding. Mila's FP4 prefill
rounds activations to FP8 with one scale per token, which the QAT weights never trained for. The source is
Google's BF16 checkpoint `google/gemma-4-12B-it-qat-q4_0-unquantized`, read by the existing Gemma converter
and rounded by the Q4_0 reference rule -- the rule Google's own GGUF was made with, bit for bit -- in the
same code that serves `ExportArtifact` and quantize-on-load. The tied
embedding goes to six bits per 32 from BF16 (`Quantization.md` Part II, "The tied table"). Delivered as a Mila package, not rounded at install: Google's only complete
source is 22 GiB, and its 6.5 GiB GGUF lacks the image and audio weights (`ModelFamilyParity.md` §9, item 14).
Ships as a model of its own, `gemma-4-12B-it-q4_0`, which supersedes the FP4 package rather than republishing
it (`ModelDistribution.md`, *A model replaced by another*).

Gate: every Q4_0 tensor bit-identical to `google/gemma-4-12B-it-qat-q4_0-gguf`; then G2 re-run in Mila on the
Q4_0 build, cost over BF16 by band, on a second book as well as 30312.

`Specifications/Dnn/Models/ModelFamilyParity.md` §9, item 14 · `Specifications/Dnn/Quantization/Quantization.md`, "Q4_0"

#### Gemma's quality has not been gated across the 262144 tokens the planner may choose

`in progress` · `gemma`

Gemma 4 12B's weights declare 262144 (`Gemma.md` §2), and every application plans against the weights
(Chat since its family ceilings were deleted, the binding and the inference server since `0.21.0-dev+7`), so on a
card with room the planner opens it at 262144, as the binding does on the RTX 5060 Ti.

Loss by context length on the RTX 5060 Ti, from 8K to 262144, over at least two PG-19 test books long
enough to fill the whole window (`ModelFamilyParity.md` 8.2, G2, which holds the protocol and the gate).
Measured on the published FP4 package, the loss rises from 16K; the gate's run is on the Q4_0 package
(the entry above). The gate is three tests: the whole book predicts no worse than the sliding window alone
at every length, the cost over BF16 stays within 0.05 nats per token to 32K, and Mila agrees with
llama.cpp on Google's GGUF to 262144. The result decides `ModelHandle.md` 10.3: if all three hold, the
weights' 262144 stands; if not, the ceiling comes down to the last band where they hold, in the library, not
in an application.

#### Gemma 4 packages do not carry Google's drafters, so no load can use them

`open` · `gemma` · `distribution` · `mila-src`

The speculative loop is built and measured for both models (`Gemma4Mtp.md` 4.7, 4.8): draft, verify as one
multi-row decode, accept, rewind, greedy and sampled, replayed. With the drafter's head at the six-bit table format
the 12B decodes 1.59 / 2.02 / 2.15x faster greedy on prose / code / chat and 1.45 / 1.88 / 1.96x sampled, the
26B-A4B 1.20 / 1.28 / 1.36x and 1.11 / 1.27 / 1.29x, each at its best K (RTX 5060 Ti). The six-bit head keeps
acceptance within 0.02 of BF16's and makes a draft step a third cheaper, so it is the format a package carries
(`Gemma4Mtp.md` decision 2), about 0.53 GB rather than 0.85. Greedy output parts from plain greedy only at
near-ties; the RTX 4070 parts earlier than that, under Model fixes and parity.

What is not done: decided 2026-10-06, every Gemma 4 package carries its own drafter, so one install gets
both, and none does yet. The load's half is built (`Deployment.md` 2.1): a package's drafter is used unasked wherever the
planned context and prefill chunk stay as they are, and Chat, the server and the binding each turn it off. It runs on
Qwen 4's package and has run on no Gemma package.

Gate: each Gemma 4 package exported on this tree carries its drafter as a manifest role; a load decodes with it
token-for-token as without it, at the measured speedup, wherever the planned context fits with it resident;
`PlanEqualsBuild` holds with it; and Chat's setting turns it off.

`ROADMAP.md`, Gemma 4 Complete success criteria · `Specifications/Dnn/Models/Gemma/Gemma4Mtp.md` 4.7

### Qwen 4, a General-Purpose Model

#### Qwen 4 35B-A3B's rates beside llama.cpp and Strata are from before its replies were made faster

`open` · `qwen` · `moe` · `perf`

On the RTX 5060 Ti with an 8-bit KV cache and Q8_0 dense layers, its default, Mila read a long prompt about 2.5 times as fast as
llama.cpp and wrote 72 tokens a second and 81 with its draft head, against 68 and 75, leading at every length to 250,000 tokens
(section 8). The draft head's rounds have since been cut, to 109 from 82 timed through the library (decision 7), and Strata was last
timed before that comparison.

What is left: llama.cpp and Strata on the same test again; the rate with a full cache (6.1); then the card's waits that are left.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` sections 6 and 8

#### Qwen 4 35B-A3B is known to run on Linux in Chat alone, not in Mila Assistant or the inference server

`open` · `qwen` · `apps`

The model's own tests pass in WSL, and Chat held a conversation of three turns with file tools there (2026-12-23, RTX 5060 Ti). No run of
Mila Assistant's session or of the inference server with this model on Linux is recorded; the coding runs through the server do not say which
system it ran on. Memory is where Linux differs: the package that plans 262,144 tokens on the RTX 4070 under Windows plans 114,688 in WSL,
held to host memory. Mila Assistant's window is not run on Linux in this project, so its session is what is tested, over stdio. Admitted
2026-12-26.

Gate: in WSL, on the 16 GB card, `mila-session` and `mila-server` each open the installed package by name at their defaults, hold a
conversation of several turns and complete a tool call; and the window on Linux is still said to be unverified.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` section 8

### Llama 3 Measured

#### Nobody can say whether a published model scores like its original on standard benchmarks

`open` · `models` · `measured`

What a card says about quality today is fidelity alone — perplexity ratios and KL against a reference build --
which a reader cannot act on. `Tools/Evaluation` runs a model on public benchmarks (IFEval, GSM8K, BFCL, RULER,
MMLU-Pro) on Mila, HuggingFace and llama.cpp from the same token ids, and compares them document by document
(`ModelEval.md`). It ran on CUDA for the first time at `+55`, as a 20-document smoke run.

Work, in `ModelEval.md`'s order: Phase 1, Mila BF16 against HuggingFace BF16 on Llama 3.2 3B, which sets the
noise floor; Phase 2, each quantized build of that model against the same reference; then every published model
of every family (Phase 6), which serves the Gemma 4 criteria as well as Llama's, then the agentic models for
agentic work (Phase 8). Every model but the
Llama 3B has BF16 weights larger than the 16 GB card, so where their reference runs is decision 1, owed before
their arms run. The card's table and its sentence follow section 8.

Gate: Phase 1's — every paired interval contains zero and every task's median divergence is past the first
sentence; then each published build's scores beside the original's, its flips read against that floor.

Two harness limits found on the way. The tools assumed greedy decoding and short replies: `run_bfcl.py` now sends no
sampling knob and asks for 32,768 tokens (greedy is `--greedy`), but `reference_server.py`, BFCL's `hf` arm, refuses
any temperature above 0 and defaults a reply to 256 tokens -- right for Phase 1's engine parity, unable to measure a
model at its recommended setting -- and lm-eval's served arm sends each task's own greedy `gen_kwargs`; results
recorded before 2026-10-18 with thinking off are under `Data/Evaluation/qwen38-*-thinking-off*`. And Llama 3's
template writes today's date into every prompt, so `compare_arms.py` refuses a pair whose arms start either side of
midnight; Phase 1 takes about 2.7 hours an arm, and the template takes a `date_string` when one is given.

`Specifications/Tools/ModelEval.md` · `Lib/Tools/Evaluation/README.md` · `reference_server.py:138` ·
`run_arm.py` `lm_eval_arguments`

#### Nobody knows how deep into a conversation each model still finds a fact, obeys its instructions and calls a tool correctly

`in progress` · `models` · `agents` · `gemma` · `llama` · `qwen` · `gate`

The quality evidence Mila has is perplexity by context band (`ModelFamilyParity.md` 3.4, 8.2 G2) and
two single-family instruction-retention tests (`Llama.InstructionRetention.Cuda.cpp`,
`Gemma.InstructionRetention.Cuda.cpp`). None of it says where an agent fails, and no family is measured
across the contexts its planner can choose. Admitted 2026-10-03 for every family in the parity matrix;
the design is `ContextProfile.md`, a tool under `Lib/Tools/ContextProfile`.

In scope: Phase 1 (fit, loss by band, recall at depth) and Phase 2 (instruction retention, tool-call
fidelity), for every model the release publishes -- Llama 3.2 3B and 3.1 8B, Gemma 4 12B and 26B-A4B
in Q4_0, Qwen 4 35B-A3B -- at every band each fits on the 16 GB card, against section 9's decisions and
thresholds, from 16K (section 3). Added 2026-10-04: thinking as a configuration
axis, profiled off and on (section 4.3), and a recovery arm beside Phase 2's -- whether an agent with the
tool declared ends up right -- since recall alone measures one unaided lookup.

Every question is asked from the end of one conversation, which the pricing shows is the difference
between about 3 hours for all six models and about 73 (`ContextProfile.md` section 9). Three library
changes make that possible, agreed the same day, all three in `+33`: Llama's transformer
rewinds and continues a prefill as Gemma's does, and `LlamaModel` reuses a matching prefix; Qwen returns
to a saved position (`savePosition`), and `QwenModel` resumes each turn from the end of the previous
prompt; and `sequenceLogLikelihoodFrom` scores after a cached prefix on all three families. Building them
exposed a flash prefill defect -- a masked key's zero probability multiplied unwritten cache rows, NaN on
fresh memory -- fixed in the same change. The recall arm's answer score forces the value through decode
steps rather than differencing two of those scores (`ContextProfile.md` 4.3).

Llama's tool-call arm can ask its question now that Llama's grammar is in `Lib/Src` and the scratch packages
declare their version (`+94`). Turn cost and the llama.cpp column (Phases 3 and
4) are not required by the criterion. Storing Gemma's global keys once (K = V, `RopeInAttention.md`)
waited on the 26B-A4B's profile, to return for discussion only if its reliable depth ran past the 80K that
fits today; the profile puts it at 96K and not 128K (`ContextProfile.md` section 8), so it returns, framed
as reaching 96K rather than 128K.

Gate: section 8's Phase 1 gate before any profile is recorded, then one profile per model, and the
reliable depth each reports is the one compaction reads.

Llama 3.1 8B loses a system instruction by 65536 in BF16 and FP8 cache alike, and HuggingFace on the BF16 weights
loses it the same way (`Quantization.md` Part III, decision 6's behavioral arm), while its planner may choose up to
131072. It is the model's, so its profile is where a Llama user is told it.

`ROADMAP.md`, each family's success criteria · `Specifications/Tools/ContextProfile.md`

### Applications Ship

#### The inference server's README says `pip install mila-llm-server`, and no such package is published

`in progress` · `apps` · `ci` · `distribution`

RELEASING publishes the `mila-llm` wheels and nothing else: no step builds or uploads MIS, and it reaches users only
from a checkout or inside the runtime image (`Docker/build-mis.sh`). Its version already derives from `Version.txt`,
so what is missing is the release path itself:

- MIS requires the runtime release it was built with, not `mila-llm>=0.20.0b2` — it now calls `version()` and
  `cuda_devices()`, which an older runtime lacks.
- One `py3-none-any` file from `python -m build`, rehearsed on TestPyPI at release step 1 and uploaded beside the
  wheels at step 8, with a row in RELEASING's onboarding table.
- A clean-room check: `pip install mila-llm-server` from the index into an empty environment, then `mila-server`
  starts and refuses cleanly with no model installed.

Gate: the clean-room install passes from TestPyPI on the release-step-1 snapshot.

`Apps/Server/pyproject.toml` · `RELEASING.md` *Publishing the wheels*

#### Mila Assistant may carry Rust code inside MXC's library without that code's licences

`in progress` · `apps` · `distribution`

The installer carries each third-party licence text in the session's `Licences/<name>/` on Windows and on the Mac,
Electron's and Chromium's beside the app, and every package build fails without them; *About Mila Assistant* lists
each and opens it. What is not known is which crates `mxc_ffi.dll` compiles in (`mxc-sdk`, `serde`, `serde_json`,
`serde_ignored` and what they pull in on Windows x64), since MXC's release carries no notice for them, so their texts
are not carried. Answered by `cargo tree` on the build of Mila's own that `ContainedPrograms.md` 4.10 ships: neither
the PC nor WSL has a Rust toolchain, and a lock file read by hand lists every target's crates. Before any build reaches
a tester, since handing one out is distributing it. No success criterion names it; admitted 2026-11-17.

`NOTICE.md` · `Apps/Assistant/Session/CMakeLists.txt` (`mila_session_licence`) · `Specifications/Agents/ContainedPrograms.md` 4.10

#### What a model can do is inferred from its family name, not read from its manifest

`in progress` · `distribution` · `apps` · `mila-src`

A switch on the family answered "does this model have a reasoning channel" and "how much context
can it address" (Chat's family table, now deleted), so two models of one family could not differ and a new
reasoning model of another family read as having no channel. `instruct` is already declared in the
record and proves the pattern, and the manifest tolerates unknown fields, so adding fields is
additive.

Decided 2026-10-12, `ModelDistribution.md` *Capabilities and modalities*: the manifest declares
capabilities (`instruct`, `thinking`, `tools` from the checkpoint, and `agentic`, Mila's measured verdict) and
modalities (text, image, video,
audio -- only those Mila supports); MTP is reported where the package carries a drafter Mila supports; each can be
turned off. Read through the installed-model path (Internal fixes, below). The context the model addresses comes
from its weights, not the manifest. **Stays in Chat:** `streaming_capable`, a fact about the display rather than
the weights, and the context a fixed-context session opens at, Chat's own setting. Gate: a manifest omitting every new field
still loads; every published model republished with them.

Also the root of Codex's "Model metadata not found" warning against `/v1/models` — all three
validated flows pass regardless, so that is a symptom of this gap rather than separate work.

Found 2026-10-18 serving Qwen3.8-27B-fp4 from an install that predates the fields: `/v1/models` says
`supports_reasoning: false` and `capabilities.tools: false` for a model that reasons by default and calls tools,
because an absent field reads as false rather than unknown. Until every model is republished, each older install
reports the wrong answer. `Apps/Server/src/mila_llm_server/protocols/openai/models.py:32`

#### The website does not tell a user how to run Chat, the inference server or the model store

`open` · `docs` · `apps`

Someone who wants a local model behind Claude Code, Codex or Hermes Agent, or a chat in their terminal, finds
nothing written for them: the server appears only in two blog posts, which go stale, and Chat only as one line of the
build instructions. Admitted 2026-10-18; the shape proposed the same day:

- An Applications section in the site's navigation, with a page per application: Chat (built from source or run from
  the image), the inference server (`pip install`), and `mila-store` (installing a model is step one for both).
- The server's page covers each harness it is tested with -- install, start the server, the harness's own settings,
  the models it is tested with and their limits. The harness instructions stay in one file,
  `Apps/Server/docs/harnesses.md`, mounted into the site rather than copied.
- A Get started tab for a user who wants a local model behind a coding agent, pointing at the server's page.
- End-user prose throughout (`CLAUDE.md` *End-User Prose*), written after the harness baselines so every tested
  version and limit it states is measured.

`Web/hugo.toml` (navigation), `Web/layouts/index.html` (Get started tabs), `Apps/Server/docs/harnesses.md`

#### The inference server answers a request for any model name with the model it has loaded

`open` · `apps`

Nothing compares a request's `model` with the model loaded, so a harness configured for one model is served by
another without a word. It is how a stale Hermes setting went unnoticed for three months (found 2026-10-18):
requests naming `gemma-4-12b-it` were answered by Qwen 3.8 27B FP4 and the Gemma 4 26B-A4B, and the harness guide
recorded both as passing. Not checked: what OpenAI and Anthropic return for an unknown model (OpenAI documents
`model_not_found`), and whether every harness sends a name the server could match.

`Apps/Server/src/mila_llm_server/`

#### The inference server joins the text parts of one message with nothing between them

`open` · `apps`

Claude Code 2.1.300's `system` field is three text blocks, and the first (`x-anthropic-billing-header: ...;`) is
joined straight onto the second ("You are a Claude agent..."); Codex 0.162.1 sends its skills and permissions text
as two parts of one `developer` message, joined the same way (found 2026-10-15 capturing the harnesses). Not
checked: how Anthropic and OpenAI join a message's parts, or whether the billing line reaches Anthropic's models.

`Apps/Server/src/mila_llm_server/conversation.py` `text_of`

#### Claude Code's first requests to the inference server are refused, and one refusal ends its run

`open` · `apps`

Two settings Claude Code 2.1.337 sends are refused, each with a 400. **Effort:** for a model it does not recognise it sends
`output_config.effort`, the server answers that it "is not a setting this model's template has", and the run ends with no round
(2026-12-05, Gemma 4 26B-A4B). Its documentation (code.claude.com, *LLM gateway protocol*) says it goes on without effort when the
400 says "Extra inputs are not permitted" naming `output_config.effort`, says the model does not support the effort parameter, or
begins "Unexpected value(s)" naming `effort-2025-11-24`. The refusal is by design, since reasoning modes are the template's; only its
words change. **Thinking display:** it sends `thinking.display: "updates"`, the server accepts only `summarized` and `omitted` and
refuses it twice a session, and the client then drops the setting and works (2026-12-24). Anthropic documents `updates` as text in
progress-update blocks and an empty string in reasoning blocks; no model here writes progress updates, so it is met as `omitted`.
Admitted 2026-12-26, out of `Untriaged.md`.

Gate: Claude Code, with none of its environment switches set, completes a tool flow against the server, and the server's log holds
no 400 for either setting.

`Apps/Server/src/mila_llm_server/protocols/anthropic/messages.py`

#### The inference server's guide does not say that Qwen 4 works with Codex, Claude Code and Hermes Agent

`open` · `apps` · `docs` · `qwen`

*Tested With* has a column for Qwen 3.8 27B, which this release does not offer, and none for Qwen 4 35B-A3B, which passed the coding tests with
all three (2026-12-23, `Qwen4-MoE.md` section 8). The advice on context and thinking is written round Qwen 3.8 too, and Claude Code is
listed at 2.1.300, where 2.1.337 sends settings the server refuses (the first item on Claude Code above). Work: each harness at its current
version run with every model the release offers that calls tools, on the server as it will ship, and the guide rewritten from those runs,
Llama included, with what does not work said. It is the text the website's page for the server is made from. Admitted 2026-12-26.

Gate: every model offered that calls tools has a column, every cell comes from a run on the release's server, and Qwen 3.8 is not
recommended anywhere in the guide.

`Apps/Server/docs/harnesses.md` *Tested With*, *Context Window*, *Thinking*

### The Desktop Agent

#### Nothing keeps a tool inside the folder it was given, or off local addresses

`in progress` · `agents` · `gate`

`ToolCalling.md` section 3.4: the grant a tool opens files and makes connections through. On Windows one file has
many names: `..`, links, junctions, mount points, short 8.3 names, case, alternate data streams, device names, the
`\\?\` and `\\.\` forms, network paths. The grant compares the opened file's final path with the granted folder's,
and refuses the non-path forms before opening; it refuses private, loopback, link-local and unspecified addresses
on the address actually connected to, and on every redirect. Gate: a test per route and per address kind, by name,
by literal address and through a redirect, each refused, beside the same access inside the folder or to a public
address allowed. Gates every item below that runs a tool. Built on Windows (`ToolGrant`, `Lib/Tests/Agents/ToolGrant.*.cpp`);
what is left is the pair for short 8.3 names and the pair for mount points, which need a volume that makes short
names and an administrator to create one.

`Specifications/Agents/ToolCalling.md` section 3.4

#### A model has no tools to read or edit files or to read a web page

`in progress` · `apps`

Tools written through grants, which Mila::Agents provides (Mila ships none): reading a file or a range of its lines,
listing a folder, finding files by name, searching text, writing a file and editing one exact passage, in the
folder the person chose and its `.mila` folder; and fetching a web page as readable text, size-capped, from public
addresses. Reads allowed by default, writes and fetches asked. The file tools exist (`Agents.FileTools`, the
`files` prompt, Build & Code's folder), and so does reading a web page (`Agents.WebPageReader`, Research &
Analyze), each through its call's grant; what is left is the rules -- every call is still asked, reads included --
and the `.mila` folder.

`Specifications/Agents/ToolCalling.md` section 5

#### Mila Assistant runs only against a mock

`in progress` · `apps`

`MilaAssistant.md` phases 3 and 4: the session process that speaks section 4 over stdio on a real model, then the
window starting it in place of the mock, with tool calls through `Mila::Agents`. Gate: a script driving the session
process runs the equivalents of scenarios 1 to 8 and 11 on a real model; the window runs the theme's task on
every published model that calls tools. The session process is built (`mila-session`) and its gate passes
on Llama, Gemma and Qwen, with a real install and removal. The window starts it in place of the mock and runs
scenarios 1 to 11 on Llama, Gemma and a real install; tool calls through `Mila::Agents` and the theme's task remain.

`Specifications/Apps/Assistant/MilaAssistant.md` sections 6.1, 8

#### Tool calling has never been driven through an app's task on Llama

`open` · `llama` · `apps`

Gemma 4 is validated through both applications across plain-chat, single-tool and tool-result-resume flows. Llama 3.1 8B and
3.2 3B have been given one question about the weather, through the agent, the server and Chat (2026-10-25), and did it badly:
calls promised and not made, calls in a shape the template does not define, a result called made up. The counts are in
`Issues/Vnext.md`, *What Llama's models do when they are offered a tool*. Neither is recorded finishing a task of several calls. Moved from `Vnext.md`, where moving it out had
narrowed the Models criterion and `README.md`'s Llama section; the theme's criterion now restates it.

#### Nothing Mila changes in a project's files can be undone, and a project has no folder of its own

`open` · `apps`

Admitted on 2026-11-28. A project holds a list of folders, and a file Mila writes or
a command changes is recorded only as the call that wrote it, with no way back to what was there before. The design
makes a project one root folder and records every change in it as a version that is restored whole or file by file,
from the project's page or by asking Mila, kept in the root's own `.mila` and never in the person's `.git`. The session records
a version round each change Mila or its command makes, the person's own changes first, and keeps `.mila` from commands.
Left: what the person does in the explorer as versions of its own; `read_history` and `restore_version`; and *History* on
the project's page.

Four points a first look at real folders has to settle (2026-12-26, none seen in use): a project that is a large folder is copied whole
into `.mila/History` before Mila's first change, up to half the drive's free space, the reply waiting with nothing said; `Data/Records`,
written by Mila's connectors, is recorded as the person's change; an outer project's commands can reach the `.mila` of a project whose folder
lies inside it; and deleting a project leaves its `.mila` in the folder, where `AssistantProjects.md` says the history goes with it.

`Specifications/Apps/Assistant/AssistantProjects.md` sections 2, 3, phases 1 and 2

#### A person cannot see a project's files in the window, or place the views where they want them

`in progress` · `apps`

Admitted on 2026-11-28. The sidebar lists only the
files Mila wrote, and the window has one fixed sidebar. The design gives the window two dock sites, left and right,
that the sidebar and a Project Explorer move between, the explorer showing the root's whole tree under ignore rules,
watched while shown by each platform's own mechanism, and the person's own changes in it recorded in the history.

`Specifications/Apps/Assistant/AssistantProjects.md` sections 4, 5, phases 3 and 4

#### A person cannot see what Mila has to work with on their computer

`open` · `apps` · `distribution`

Tentative, admitted on 2026-11-26, and the first of this theme to drain. Settings shows each device, each model
that runs there and what it is measured to do, and what the network offers, read from the planner and the model
metadata, never from a device's or a model's name. The session knows one model today; the planner already prices
what fits on each device. Windows, macOS and Linux, the Mac's memory as one pool.

`Specifications/Direction/MilaVision.md` section 9.1, step 2

#### A second model on a computer with room for one does no work

`open` · `apps` · `perf`

Tentative, admitted on 2026-11-26, and the first of this theme to drain. Where the machine has room -- a
second card, or a larger memory budget on a Mac -- a second model stays resident beside the agent and does Mila
Assistant's background work: titles, summaries, compaction and project notes, today done by the agent's own model.
Measured for what it does and for what it costs the agent beside it; the 16 GB card alone never depends on it.

`Specifications/Direction/MilaVision.md` section 9.1, step 3

#### A person cannot ask a frontier model for help from Mila

`open` · `apps` · `agents`

Tentative, admitted on 2026-11-26, and the first of this theme to drain. A tool the harness offers, off by
default: the local model writes the question, and the person sees exactly what would be sent and approves each send;
the key is in the credential store, the spend is shown, and the reply is content from outside. Proposed by the person,
or by the app when the local model is stuck, never on the model's own judgement.

`Specifications/Direction/MilaVision.md` section 9.1, step 4

#### A project shows only its summary, and Mila cannot build the person a view of what the project is about

`in progress` · `apps`

Admitted on 2026-12-11. Mila writes each project an app from a kit of its own
parts, shown in a frame that reaches nothing but the window, checked before it replaces the one shown, each version
in the journal and the project's history; the project's data read through data tools that compute, never the model.
Windows first with Gemma 4 26B-A4B, Gemma 4 12B measured for computers under 16 GB; then macOS and Linux.

`Specifications/Apps/Assistant/AssistantProjectApps.md` section 12.2, steps 1 to 5

#### A person cannot change what a project's app shows by talking to Mila

`open` · `apps`

Admitted on 2026-12-11. The conversation beside the app is its input: Mila answers from what the person is
looking at, drives what the app shows through one fixed tool so opening a project costs no prefill, and rewrites the
app only when it must; a few fixed controls where a touch is quicker, the ones that act through the gate.

`Specifications/Apps/Assistant/AssistantProjectApps.md` sections 4.7, 12.3 and 12.6

#### Mila cannot take data from another program's tool server

`open` · `agents` · `apps` · `mila-src`

Admitted on 2026-12-11. There is no MCP client: `ToolCalling.md` section 6 left
it for later. The client goes in `Mila::Agents`, a server's tools joining the gate with everything it says untrusted,
and a connector Mila did not write runs in the command's container, on each platform that has one.

`Specifications/Apps/Assistant/AssistantProjectApps.md` sections 6, 12.4

#### A watch plugged into the computer brings nothing into a project

`open` · `apps`

Admitted on 2026-12-11, with running as the example. How the watch appears (a disk or an MTP device) and
each platform's notice of a device arriving are measured first, on Windows, macOS and Linux; then a connector reads
its activities into the project that reads them, while Mila is open.

`Specifications/Apps/Assistant/AssistantProjectApps.md` sections 6, 12.5

#### A model reads a conversation again whenever it turns from one conversation to another

`in progress` · `agents` · `models` · `mila-src` · `apps`

Admitted on 2026-12-14. A model holds one cache, and an agent one session, so a
program running two conversations over one model -- Mila Assistant's chat and a worker -- reads each again from where
the two part, the system prompt; on the Mac that is a minute after a long reply. Work: each family saves a session's
whole state -- every layer's cache rows, Gemma's sliding ring, Qwen's recurrent state, a drafter's -- and restores it by
copy into the same allocations, so decode replay stays valid; pinned host memory on CUDA, pageable memory on the Mac,
disk only if the measurements call for it; and `Mila::Agents` runs several sessions over one model, one first. Gate: on Gemma, Llama and Qwen,
on CUDA and Metal, a session restored after another ran continues with nothing it held read again, its tokens identical
to the run never parked, with the save and restore times measured against the prefill they replace. Gemma's ring item above is
its first use.

`Specifications/Apps/Assistant/AssistantMasterSession.md` sections 8 and 10, phase 1

#### A person talks to Mila in many chats, and moving between them is theirs to manage

`in progress` · `apps`

Admitted on 2026-12-14: Mila Assistant becomes one master chat, the person's single point of communication,
with full autonomy. What it is looking at -- the Workspace or one project -- is told to it, its conversation never
switching; a project named in the input is a chip the input recognises. Its stretches are the person's chats, each with
one context, a project or the Workspace, and listed under that context's *Chats*, each named by Mila on the first
message and ended by the person, the app's end, a quiet gap, a full context or a message written in another context.
A project's chats update the project when they end.
Today's chats are not kept. Replaces the held chat, `chat_on_hold` and a chat's home of `AssistantWorkspaceNodes.md`
5.3. On Windows, macOS and Linux.

`Specifications/Apps/Assistant/AssistantMasterSession.md` sections 2 to 5, 7 and 10, phase 2

#### Mila cannot hand a piece of project work to a worker and go on talking

`open` · `apps` · `agents`

Admitted on 2026-12-14. Mila decides when a worker takes a piece of work in one project: a task
(`AgentTasks.md`) with a brief, waited on in the turn or left running, its changes in that project's session, its calls
that need the person asked in the chat, parked while its chat is open, and told to the person when it finishes -- by
the chat, or the digest of the next one. The person's message comes first: a worker yields at its next step.
Quitting with a worker running warns, with *Quit anyway*. On Windows, macOS and Linux.

`Specifications/Apps/Assistant/AssistantMasterSession.md` sections 4.3, 5, 8.3 and 10, phase 3

#### On a Mac Mila Assistant cannot run a command in a chat's folder

`open` · `agents` · `apps` · `mila-src`

`run_command` runs on a Mac in a chat's folder, held to it, and reaches public internet addresses through Mila's proxy when
its call asks and the person allows it (`ContainedPrograms.md` section 11). What is left: Python's downloader refuses some sites' certificates (`MxcConformance.md` 7.3); the
grant's own tests of what it hands its container run on Windows only (`ToolGrant.Programs.cpp`); and the screen, the
clipboard and AppleScript are not measured. Stands on the grant's file checks, tested on the Mac (*Mila on Apple
Silicon*). Admitted 2026-11-17 (`ContainedPrograms.md` decision 12); moved here from *Mila on Apple Silicon*
by the decision that the Mac version has full parity with Windows in this release (2026-11-27).

`Specifications/Agents/ContainedPrograms.md` section 11

#### On Linux Mila Assistant cannot run a command

`open` · `agents` · `apps` · `mila-src`

The grant's file checks are built on Linux and tested in WSL (`ToolCalling.md` 3.4), and `run_command` has no container
there. Work: the Linux candidate of `Agents.MxcProgramContainer` over MXC's bubblewrap
backend, whose accepts and refusals match Windows' (`Notebooks/MxcConformance.md`); and the environment, shell and
program folders for Linux. Tested in WSL; the window there is unverified. Moved from `Issues/Vnext.md` by the
decision that running commands is a feature of all three platforms (`ContainedPrograms.md` decision 16, 2026-11-26).

`Specifications/Agents/ContainedPrograms.md` section 8, phase 4; decision 16

#### Mila Assistant cannot be installed from the Microsoft Store

`open` · `apps` · `distribution`

Admitted 2026-11-27, reversing the decision of 2026-11-05 that a Store submission is not this release's; moved
from `Issues/Future.md`, a deliberate growth of scope. Partner Center registration is made, publisher "Todd J. Thomson",
and the product reserved as Store ID 9NFZ80TLMS5W. **Windows:** an MSIX package, which the Store signs and updates:
electron-builder 26.15.3's `appx` target (`build:windows:store`), the package identity Partner Center gave in
`package.json`. A packaged app's new folders under `AppData` are redirected to a private per-package location, and
the Mila folder, `%LOCALAPPDATA%\Mila` (`Distribution.MilaFolder`), is shared with `mila-store` and `mila-chat`, so
the package turns redirection off: `icons/AppxManifest.xml`, electron-builder's template with
`desktop6:FileSystemWriteVirtualization` disabled, and the restricted capability `unvirtualizedResources`, whose use
the Store submission must justify. Built 2026-11-27 (about 650 MB) with the installed Windows SDK's `makeappx`
(`packaging/build-store.mjs`), since the one in electron-builder's downloaded kit does not start, by the
`mila-app-store` CMake target, which stages the session afresh as `mila-app` does; the tiles in
`icons/appx/` are cut from `icon.png`. Still to do: the minimum Windows version, set to 1903 for that element where
the container may need a later one; and, installed from the package signed with a test certificate, a model
installed into the shared store and a contained command run, since MXC builds each run's profile from the
`LOCALAPPDATA` it is given. Installed that way the session starts, the onboarding begins, and the app writes the
shared `%LOCALAPPDATA%\Mila`, nothing redirected (2026-11-27). Every build carries the command container since
2026-11-28 (`Lib/Deps/mxc`), and the package refuses to build without it. **Mac:** not the Mac App Store,
but the signed download (*Mila on Apple Silicon*): decided 2026-12-02 (`MilaAssistant.md` section 9, item 4). **Linux:** the matching
channel, such as Flathub, is not decided. Each listing needs a privacy policy, an age rating, the GPU requirement
stated, and the generative-AI rules of each Store read before submitting.

`Specifications/Apps/Assistant/MilaAssistant.md` section 9, item 4

#### A model that falls into a loop thinks or calls the same thing until its context is full, and nothing gets it out

`in progress` · `agents` · `apps` · `mila-src`

Admitted 2026-12-05, a deliberate growth of scope: Gemma 4 26B-A4B stuck in 3 of 50 replays of a simple
project request, once thinking the same lines and twice writing the same file hundreds of times, so the criterion that
Mila Assistant runs every model that calls tools through a task fails a share of the time. Work, on Windows, macOS and
Linux: phase 0, both detectors as scripts over the recorded conversations with a length rule, compaction and the
nucleus checked beside them; phase 1, the repeated-lines watch, closing the thought, Mila Assistant's limits keyed on
effort with a thinking budget per round, and a limit reached asking the person instead of ending the reply
(`ToolCalling.md` 4); phase 2, the held close in the CUDA and Metal samplers and the repeated-call run. The inference
server's guard (phase 3) follows the release.

`Specifications/Agents/RepetitionGuard.md` sections 9 and 11

#### What Mila remembers of a person and their work is kept on disk as plain text

`open` · `apps`

Admitted 2026-12-06, since whether the model's persistent memory is encrypted matters: the
person record, chats, round records and project notes are plain JSON in the workspace, readable from any copy of it.
Sealed at rest with a key in each platform's credential store, through the one layer that owns the workspace's files,
on Windows, macOS and Linux. Built in one change with the move of that memory into the Workspace's and each project's
`.mila` (2026-12-06: a project is a container), since both rewrite every memory file once.

`Specifications/Apps/Assistant/AssistantStoreProtection.md`, `Specifications/Apps/Assistant/AssistantProjects.md` 10.1

#### Mila's file tools write inside a folder's `.git`

`open` · `agents` · `mila-src`

Nothing refuses a write under `.git`. On 2026-11-28 Gemma 4 26B-A4B wrote `.git/COMMIT_EDITMSG` with `write_file` and ran `git commit
--amend`, again and again. A repository's own files are git's to change: a write there can break the repository or rewrite its history
unseen. `GrantFolder::off_limits`, which already keeps `.mila` from the file tools and from commands, is the likely means, with one
difference to settle: git run as a command has to write there still. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: on Windows, macOS and Linux a file tool is refused a write under `.git` by any name that leads there, a `.git` that is a file
included, and git run as a command still commits.

`Lib/Src/Agents` (`FileTools`, `ToolGrant`)

#### A tool call once ran in Mila Assistant's window without the person being asked

`open` · `apps` · `agents`

Seen once, 2026-10-24, in the first scripted window run (Llama 3.2 3B FP4, `get_weather`): the call ran and its result was stored while the
script clicked nothing; a later call in a new conversation did ask. Five later runs each asked, and the first run's files were
overwritten, so what the page received is not known. The code that asked then, `approveToolCall`, has been replaced by `askAboutCall`,
and nobody has looked for the fault since. Admitted 2026-12-26, out of `Untriaged.md`.

Work: the paths by which a call that must be asked about can run without an answer, read and tested in today's code.

Gate: a test per path by which a call is answered without the person, each showing the rule that allowed it; and a scripted window run
of the same two turns, repeated, in which every call that must be asked about is asked.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` (`askAboutCall`)

#### What a person agrees to in Mila Assistant leaves out the terms of what it carries

`open` · `apps` · `distribution`

A person accepts Mila's `License.md`, which grants rights to Mila's own code and says nothing of the libraries beside it. NVIDIA's CUDA
EULA (v13.5, 1.1.2 item 5) asks that "the terms under which you distribute your application must be consistent with the terms of this
Agreement". Visual Studio's *Distributable Code* terms of 2013 and 2015 asked that end users agree to terms that protect that code at
least as much; the 2026 text has not been read. The installer carries NVIDIA's EULA in `Licences/`. Two more of the same kind:

- **A model's licence** is a name on the first-run card with no way to read its text, since `models.list` carries the manifest's licence
  name alone. Whether *Install* says the person accepts it is not decided.
- **Tavily's terms** have not been read for whether a saved conversation may keep search results, as it does today.

Not decided: whether the accepted terms name the third-party terms the app carries, which is a question for counsel. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: the terms shown before first use are the ones decided for everything the installer carries, a model's licence can be read before it is
installed, and what a conversation keeps of a search is what Tavily's terms allow.

`Apps/Assistant/Session/Src/Settings/Assistant.MilaLicense.ixx` · `NOTICE.md` *What Mila Assistant carries* · `Specifications/Apps/Assistant/AssistantOnboarding.md` 4.1

#### Mila Assistant cannot work through a long job while the person is away

`in progress` · `apps` · `agents`

Admitted 2026-12-26, a deliberate growth of scope. A project's plan is saved in the project, and nothing
works through it: its steps have no check and leave no notes, and a run with nobody there stops at its first command unless commands were
allowed for that chat. Work, in order: Mila works through the plan by itself, checking each step; the person interrupts, pauses or stops
it; and it picks up after being cut off. Contained commands run unasked first (`AssistantInterface.md` 5.6), which waits on the project's
history. Beside the item on workers above, which does not name a plan of several tasks. On Windows, macOS and Linux.

`Specifications/Apps/Assistant/AssistantMasterSession.md` 4.4 · `Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx`

#### Mila can start a second project for work asked for inside one

`open` · `apps`

In the project "Shed", asked to make a plan and write its first file, Mila made a project "Shed Planning" without asking, in one of three
sessions that began with the same words (2026-12-26, Gemma 4 12B Q4_0), and the plan and the file went there. `make_project` is allowed by
rule and is not held back while a project is in focus, so only the prompt keeps the work where the person is. Likely fix: with a project in
focus the call is refused unless the person agreed to a new project, as another plan is refused while one has steps left. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: with a project in focus, no project is made that the person did not agree to, shown by a test of the refusal.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.ChatTools.cpp` (`focusRefusal`)

#### A file changed just as the Project Explorer opens can be missed on Windows

`open` · `apps`

The watcher asks Windows for changes from its own thread, after its constructor has returned, so a file made at once comes before the first
request and is never said: the person sees it missing from the tree until its folder is read again.
`ProjectExplorerTest.AChangeInAnOpenFolderIsSaidWhileTheRootIsWatched` fails every time with its folder on a ReFS drive and passes on NTFS;
with 200 ms between the two it passes, 5 runs of 5 (2026-12-26). Likely fix: the constructor waits until the first request is made. macOS's
and Linux's watchers are not checked for the same. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: the test passes on NTFS and on ReFS, and a change made as soon as the watcher returns is said on all three platforms.

`Apps/Assistant/Session/Src/Explorer/Assistant.FolderWatcher.Windows.ixx`

### A Developer Can Start

#### A conversation that fills its context stops, and nothing carries it forward

`in progress` · `agents` · `apps`

Chat ends a reply at the context limit ("finish: context_limit") and nothing shortens the history, so a long tool
session cannot continue. Two levels, both mechanism in `Mila::Agents`: reasoning from earlier turns cleared under pressure
and never each turn -- kept within a turn, which is the opposite of the failure in "Gemma loses its own reasoning between tool
calls in a turn" -- and text compaction, the history summarized into a fresh context with instructions kept verbatim
(`Compaction.md`). What remains is the depth: it triggers at the configuration's reliable depth, which ContextProfile
measures, so it needs that tool's retention and tool-call arms and its first profiles; Qwen prefills from zero after a compaction, resuming only from the end of a prompt it saved
(`savePosition`, `+33`). What is kept verbatim is a list a program can add to, not the system prompt alone, and
compaction runs between rounds as well as between responses, since one response can fill the context
(`AgentTasks.md` 7). Compaction in the cache itself (deleting spans in place) is research, outside this item
(`.internal/Ideas/AgentStreams.md`).

`Lib/Src/Agents/Agent.ixx` · `Specifications/Agents/Compaction.md` · `Specifications/Tools/ContextProfile.md` · `Specifications/Agents/AgentTasks.md`

#### A program that skips Mila's initialization is told its GPU reports no memory

`open` · `agents` · `api` · `mila-src`

`Mila::initialize` (`Mila.ixx:443`) sets the log sink and the random seed, which have defaults, and discovers the
devices by constructing `DeviceRegistrar`, which nothing else does. A program that skips it fails silently
everywhere but `DeviceRegistry::getDevice`: `getDeviceCount` is `noexcept` and returns 0, and `DeviceReading::take`
swallows why it could not read the device, so the planner refuses with `DeviceDoesNotReportMemory`. From Python,
`mila.GemmaModel.from_store( name, "auto", 1 )` without `mila.initialize()` says the device "does not report its
free memory" and advises passing a number, on both cards; with `initialize` first the same call opens at 262144.
Found by `Tools/ContextProfile` (2026-10-03) and through the binding (`Mila_py.Wrappers.cpp:447`).

Discovery is a ceremony because of an import cycle: `CudaDevice` imports `DeviceRegistry` to register into it, so
the registry cannot import the registrar. The shape discussed: the registry runs discovery once, on first
request, through a function the registrar module installs, leaving `initialize` as configuration only. Stale Doxygen
still names the retired operation registry as part of it (`Gelu.ixx:58`, `Residual.ixx:8`).

Gate: the ten-line program and the Python QuickStart run with no initialization call, and a device that cannot be
read is refused naming why.

`Lib/Src/Mila.ixx` · `Lib/Src/Dnn/Compute/Registry/DeviceRegistry.ixx`

#### A Python program cannot create an agent, or give one a Python function as a tool

`open` · `binding` · `api` · `agents`

The binding projects per-family sessions and nothing of `Mila::Agents`. `mila.Agent` projects the agent's contract and
its plan, and a Python function can be registered as a tool, which runs under the same gate as a C++ one. The binding stays
consumer-blind and gains no component-level surface. The per-family sessions stay beside it, because the inference
server runs on them; removing them is v0.22.0's (`Vnext.md`). The grant holds folders on Windows alone, so a Linux wheel
says so where it refuses. What the agents API adds to the wheel's size has not been measured. Gate: a program that
installs `mila-llm` alone creates an agent, runs a Python tool under its permissions and reads the plan.

`Lib/Bindings/` · `CMakePresets.json` · `Specifications/Direction/Direction.md` decision 2

#### Neither QuickStart shows a program putting a model to work

`open` · `docs` · `binding`

`Samples/QuickStart/Cpp` loads a typed model and `Samples/QuickStart/Python` opens a per-family
session; neither creates an object, calls a tool or shows what was decided about the deployment. Both
are published surfaces the website's Get Started tabs link to.

The C++ one becomes a `FetchContent` project that creates an agent, calls a tool and prints the plan;
the Python one moves to `mila.Agent`. Each keeps a path that builds a network from components
(`Direction.md` §7). Gate: both run from a clean machine with only the documented prerequisites.

One risk to the C++ one, not yet reproduced: where CMake's feature table lacks `cxx_std_23` (Clang 21.x), the
exported `Mila` target falls back to advertising `cxx_std_20` (`Lib/CMakeLists.txt:71-75`), and a consumer
compiles Mila's module units under it, though they use C++23 library facilities (`std::ranges::fold_left`,
`Tensor.ixx:806`). A `FetchContent` consumer receives the same interface features, so the QuickStart is checked
on that compiler before it is declared clean.

`Lib/Samples/QuickStart/`

#### Every public surface describes Mila as a reference implementation first

`open` · `docs`

`README.md`, the website under `Web/` and `getting-started.md` lead with the v0.20 message, and
several use "adaptor". They move to the trait — a library for developers to harness intelligence — in
this release and not before, which means written against what the tag actually ships
(`Direction.md` §5.7; `.internal/Marketing/Positioning.md` is superseded by it).

The landing page's four claims -- Explicit, Validated, Fast, and the type is the configuration -- each gain a
link to a page that explains the claim fully. Each claim's one line still stands without the click, and each
link names its topic, not "Read more" alone. Explicit and the type is the configuration go to their sections of
the Design page (`Web/content/docs.md`), expanded: the decode recording explained as a cache of the explicit
calls, with its off switch (`DecodeGraph.md`), and the typed configuration of components told apart from a load
mapping a package's declared format to its type -- the section says today that the converter always writes BF16
and quantization happens on load, which published packages no longer do. Validated gets a page of its own:
what is checked, against what, at which precision and length, for every model the release publishes -- replacing a
"token-for-token" claim that is wider than what the parity tests check. Fast's page belongs to the llama.cpp
entry below. `hugo.toml`'s comment that the claims carry no links is replaced with the reason these do. Written
late in the cycle, on the numbers the tag ships. The blog post `mis-with-claude-code-and-codex.md` (2026-05-14)
announces under "What's Coming: Tool Calling" a pybind11 `ToolCallParser` and a `MILA_TOOL_CALLING_ENABLED` flag that
were never built; the same pass gives it a dated note pointing at the tool calling that shipped. Gate: no public surface describes Mila as a reference
implementation first, or uses "adaptor", and every landing-page claim links to a page that states exactly what
backs it.

The site's own paths move with this item, because the site publishes by hand from `dev` and its readers see `master`
until the tag: the link to `Lib/Samples/QuickStart/Cpp` in `Web/layouts/index.html` and the source paths in
`Web/content/blog/`.

#### Mila's website, README and marketing do not yet say what Mila is

`open` · `docs`

Raised 2026-10-19: the message is published to the Mila website within the next two releases. It is the whole
positioning message, written for the end user, now consistent and achievable by 0.22, and the website, README and
other marketing need to catch up. The message as refined: a C++ library for compiling modern transformer architecture recipes; only a few
models represent the best of local AI -- Gemma 4 and Qwen 4 -- and Mila serves those few deeply rather
than many thinly; each published model carries a small set of measured builds; agentic use is quality-first on a 16
GB card with 64K context as the floor, pushed up along a measured quality curve; developers building on Mila can
choose their own build; the 0.22 harness serves a model, a card and a workload with the best build the measurements
support. Copy claims only what the release it ships in can do, follows the end-user prose rules and the site's
marketing voice. The same day: each model card carries the quality measurements and the reasoning for the
final model recipe -- the measurements answer "is it any good", the recipe and what it holds on 16 GB "will it run",
the reasoning under its own heading below the first screen; `.internal/Marketing/Positioning.md` is revised first,
the other marketing docs from it.

`Web/` · `README.md` · model cards

### Upgrades Keep Your Models

#### Nobody can say which models Mila offers next, which it will drop, or when

`open` · `distribution` · `models` · `docs`

A model that another replaces has a rule (`ModelDistribution.md`, *A model replaced by another*), and nothing says when
a model earns or loses its place, so each one added keeps its share of the parity, tuning and measuring work for good.
Work: go through every model offered or in the tree -- Llama 3.2 3B, Llama 3.1 8B, Gemma 4 12B and 26B-A4B, Qwen 3.8 27B,
Qwen 4 35B-A3B, GPT-2 -- and write down who each is for, on which card and host memory, what else serves them, and
whether it stays, is superseded and by what, or goes, and at which release; the rule a new model is admitted by; and what
a person with a dropped model on disk is told.

Decided 2026-12-26: Qwen 3.8 27B is dropped from 0.21, whether or not a successor is out. `fp4-cb3` is not published, and the
work on Qwen 3.8 alone ends. Qwen 4 27B, the dense model, is hoped for as its replacement: its publisher has named it and it is not on
HuggingFace (2026-12-26). 0.21 is to include it if it comes in time, and `Vnext.md`'s entry on it then moves here. The FP4 package v0.20 published still loads (*Upgrades Keep Your Models*). Owed for it at the tag: the README,
`getting-started.md`, the website, the server's harness guide and the binding's README stop offering it, and Mila Assistant's
setup no longer suggests it. Decided the same day: Qwen 4 35B-A3B has one build on the hub, `q4_0-q8_0`. Not decided: whether
every model has one.

Gate: the plan is in `ModelDistribution.md`, and `ROADMAP.md`, this file and the model cards agree with it.

`Specifications/Distribution/ModelDistribution.md` · `Specifications/Dnn/Models/ModelFamilyParity.md` section 2

#### A model installed under v0.20 stops loading when Mila is upgraded

`open` · `distribution` · `gemma` · `quantization` · `mila-src`

v0.20 published `gemma-4-12b-it-fp4` with its feed-forward tensors outside `ffn` and its tied
embedding and head in FP8. This tree reads neither: the block names its feed-forward `.ffn`
(`Gemma.Block.ixx:867`), and the planner refuses the FP8 table (`GemmaModel.ixx:595`). Both stay
readable through v0.21 (`ModelDistribution.md` *Compatibility*): the names as an alias at load, the FP8
table as its own decode path again -- row gather, decode matvec and batched head. Not a conversion to
six-bit codes at load, which quantizes twice.

The published Llama packages are not untouched either: `Llama-3.2-3B-Instruct-fp4`, installed fresh from
the hub on 2026-10-13, is refused because its manifest records no position scaling ("packaged by an earlier
version of Mila, which did not record how the model's positions are scaled"). v0.20 read it, so it stays
readable through v0.21 under the same rule.

Gate: every model `mila-llm` published at v0.20 loads on this tree as installed, and answers a factual
prompt in a piped Chat session -- the 12B by the two readers above, the Llama packages likewise, and Qwen
by confirming that nothing it carries changed.

#### Models a person installed with v0.20 are not found after an upgrade, because the store has moved

`open` · `distribution` · `apps` · `mila-src`

At `0.21.0-dev+163` the store moved from `%LOCALAPPDATA%\Mila` (and `~/.cache/mila`) to the Mila folder's `Store`, and Chat's `chat.json` from
the top of `%APPDATA%\Mila` (and `~/.config/mila`) to its `Chat`. Nothing moves a v0.20 install's models or settings, so an upgrade shows
an empty store and downloads again what is on the disk. Proposed, not decided: the library moves an old store into `Store` on first use, and
Chat does the same for `chat.json`. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: on Windows and Linux, a store and a `chat.json` written by v0.20 are found by v0.21 at its first start, no model is downloaded again, and
a move cut off part way loses nothing.

`Lib/Src/Distribution/Store/ModelStore.ixx` (`resolveStoreRoot`) · `Apps/Chat/Src/Settings/Chat.SettingsResolution.ixx` (`resolveConfigRoot`)

#### A Mila one release behind the newest build of a model cannot install it

`open` · `distribution` · `mila-src`

A pull refuses when the manifest on `main` needs a newer Mila (`requireCompatibleMilaVersion`,
`ModelManifest.ixx:267`), even when an earlier commit in the same repository holds a build this Mila
reads. Two halves. `Lib/Tools/Publishing/publish_model.py` tags the commit it replaces
`mila-<major>.<minor>`, after that commit's own minimum, before uploading a package that raises it. The
pull lists the repository's tags on that refusal and installs the highest one its version satisfies;
`IModelHub` has no query for a repository's tags today (`ModelHub.ixx:93` lists models only).

Gate: against a hub whose `main` needs 9.0 and that carries a `mila-0.21` tag, a pull installs the
tagged commit and records it; with no tag it refuses as it does now. The 12B no longer exercises it: its
Q4_0 build is a new model, and marking the FP4 package superseded leaves its minimum alone.

#### A user with the Gemma 4 12B FP4 package is never told that a better 12B replaces it

`open` · `distribution` · `gemma` · `apps` · `mila-src`

Nothing in a manifest, the store or Chat can say a model has been replaced. The Gemma 4 12B in Q4_0 of
Google's quantization-aware weights is a different model from the FP4 package v0.20 published, and the
better one by a wide margin at length (`ModelFamilyParity.md` §9, item 14), so it is published as its own
repository and the FP4 one is superseded (`ModelDistribution.md`, *A model replaced by another*). Work: a `superseded_by` hub coordinate on the manifest and the store record, read and written
like `base_model`; `mila-store list`, `describe` and a `pull` of the model name the successor, and so does
Chat where it shows the model; `publish_model.py` commits the field alone to the replaced repository, and its
card's first line names the successor. A superseded model still installs and loads.

Gate: a manifest carrying `superseded_by` is read by this tree and by v0.20.0's reader alike, its minimum
unchanged; `list`, `describe`, `pull` and Chat name the successor for it and say nothing for a model without
it; `mila-llm/gemma-4-12b-it-fp4` carries the field and the card line once `gemma-4-12B-it-q4_0` is published.

`Lib/Src/Distribution/Packaging/ModelManifest.ixx:330` · `Lib/Src/Distribution/Store/ModelStore.ixx:1253` ·
`Lib/Store/Store.ixx:346` · `Apps/Chat/Src/Models/Chat.ModelCatalog.ixx:796` ·
`Lib/Tools/Publishing/publish_model.py`

### Performance Next to llama.cpp

#### The website cannot show how Mila performs next to llama.cpp on the models people run

`in progress` · `perf` · `models` · `docs`

The page is evidence of quality: performance as good as llama.cpp's, measured the same way, is what shows Mila is
professional work. The site's Fast claim is a 4070 measurement against llama.cpp under LM Studio at Q4_K_M, from
before this release's kernels. The measurements that replace it come from the comparison script
(`Lib/Profiling/Benchmarks/benchmark_comparison.py`), which runs Llama 3.1 8B and Gemma 4 12B today; the
Llama 3.2 3B row needs its Q4_0 GGUF, and Qwen 4 a row of its own.

Missing: a KV column -- the script always runs llama.cpp with an FP16 cache, so an FP8-cache cell cannot be matched with
`-ctk q8_0 -ctv q8_0`.

One script in the repository drives both engines and writes the data the site shows. The target, fixed 2026-09-29:

- **Rows:** every model published at the tag -- Llama 3.2 3B, Llama 3.1 8B, Gemma 4 12B, the Gemma 4
  26B-A4B, and Qwen 4 35B-A3B.
- **Prefill:** 512, 2K, 8K and 32K tokens, and the longest context both engines fit.
- **Generation:** 128 tokens (llama-bench's `tg128`) with an empty context, at 8K and 32K, and at the longest.
- **The longest cell** is the largest multiple of 8K that both engines load on the card with that cell's KV
  format: Mila's figure from its own planner, llama.cpp's from whether it loads. It is not the model's own maximum,
  which no 16 GB card holds for most of these models.
- **The page:** per model, a table of every cell and two graphs, prefill tokens a second against prompt length and
  generation tokens a second against context depth, both engines on each. The site renders them from the data file
  the script writes, so a rerun is the page's update and no number is copied by hand.

Each cell is averaged over at least three runs on the 16 GB reference card (RTX 5060 Ti). llama.cpp runs
`llama-bench` with flash attention, every layer on the GPU and an FP16 KV cache. Where both run the same weights
in the same format (Gemma 4 12B and Llama 3.1 8B in Q4_0) the cell is a head-to-head; otherwise each engine runs
the format a user would pick for that model on that card, named in the table. Every cell is shown as measured, ahead or behind; a cell where
Mila is behind is never dropped from the page, and closing it is not a condition of the release (
2026-09-29: faster is the aim, not the criterion). The page is what the landing page's performance claim links to,
with the card, the method and the command that reruns it; its public copy is written in the website's voice once
the numbers exist, says only what the cells show, and is measured once on the CUDA toolkit the tag ships.

The comparison is as fair as the script can make it, because a win that comes from the setup is not a win. Every
cell holds these, and the page states them:

- **Like against like.** The same weights where both engines load them; any tensor stored differently -- Gemma's
  output head is six bits per 32 in Mila and Q6_K in Google's GGUF -- is named in the cell. The KV cache matches too: where Mila
  runs FP8 KV, llama.cpp runs its 8-bit cache (`-ctk q8_0 -ctv q8_0`) in the same cell; BF16 against FP16 otherwise.
- **llama.cpp at its best.** Its batch and micro-batch sizes (`-b`, `-ub`) are swept per cell and its fastest
  setting kept and recorded; Mila runs the plan it chooses for itself, with nothing a user could not set.
- **The same conditions.** One card, one driver, both builds' versions and CUDA runtimes recorded; each engine sized
  to the test; a warm-up and at least three runs in both, mean and spread shown; nothing else running on the machine.
- **The same work timed.** What each engine's timer includes is stated; where one counts work the other does not --
  Mila's generation includes on-device sampling and the token's readback -- it is measured and either removed or
  shown.

Gate: the script reruns every cell unattended and enforces the rules above, the site's tables and graphs render
every cell from the script's data, and the landing page's performance claim links to that page and claims nothing
the cells do not show.

### Mila on Apple Silicon

#### A Mac runs Llama and Gemma 4 12B with its drafter, and their gates on it are not all settled

`in progress` · `architecture` · `quantization` · `mila-src` · `measured`

Phase 4 of the Metal backend passed on Llama 3.2 3B in FP16 and BF16 (`Specifications/Archived/Dnn/Compute/Devices/Metal/MetalFirstModel.md`),
and its decode attention was rebuilt to 0.83 of llama.cpp after 4096 tokens (`Archived/Dnn/Compute/Devices/Metal/MetalDecodeAttention.md`).
Phase 5 has FP8 and FP4 Linear, quantize at load and the FP8 KV cache on Metal, and Llama 3.2 3B and 3.1 8B run them
with every greedy token HuggingFace's or CUDA's (`Notebooks/MetalQuantizedWeights.md`); how the model gate judges them
is decided: HuggingFace FP32 on the format's decoded weights. Q4_0, six bits, GeGLU, the sliding-window ring and the
mixture of experts' router and bank have Metal operations, each checked against a double-precision reference
(`Notebooks/MetalGemma.md`), and Gemma 4 12B in Q4_0 passes its HuggingFace gate in FP16 and BF16 with every greedy token
HuggingFace's (2.2 there). Gemma 4 12B decodes with Google's drafter on Metal, its greedy output that of decoding
without it (`Dnn/Compute/Devices/Metal/MetalBackend.md` section 4.6). The Gemma 26B-A4B, Qwen 4 and decode replay on a Mac are the
items below. What remains here: Llama's FP8 and FP4 tests on the decided gate, which still fail on the old one
(`Notebooks/MetalQuantizedWeights.md` 2.3), and the drafter against HuggingFace and sampled. The planner chooses a context at 99% of a
Mac's working set, where the model runs and macOS swaps the rest of the Mac out (`MetalFirstModel.md` section 5).
`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 9.

#### The Gemma 4 26B-A4B has never run on a Mac

`open` · `gemma` · `moe` · `architecture` · `mila-src` · `measured`

Metal has the mixture of experts' router and Q4_0 bank operations, each checked against a double-precision reference
(`Notebooks/MetalGemma.md`), but the 26B-A4B has not loaded on Metal. Work: the whole model on Metal in Q4_0, with the
FP8 global cache, its gate against HuggingFace FP32, and its rates beside llama.cpp's; the bank's grouped prefill, as
CUDA's `CudaMoeOp` has (backend parity, `MetalBackend.md` decisions); and the FP8 cache widened inside attention's
tile, as CUDA does, where Metal widens it in a separate pass (`gqa_expand_fp8_rows` in `MetalGqaOp.ixx`), against `Quantization.md` KV decision 2. Arithmetic, not measured: its
Q4_0 weights are 13.5 GiB against the M1 Pro's 11.84 GiB working set, so it is tested on a Mac of 24 to 32 GB or more.
Moved from `Issues/Vnext.md` by the decision of 2026-11-27, with the grouped prefill. No such
Mac is available to the project today.

`Specifications/Notebooks/Gemma4MoE.md`; `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 9, Phase 6

#### Nobody has run Qwen 4 35B-A3B whole on a Mac

`open` · `qwen` · `moe` · `architecture` · `mila-src`

Every operation it needs is built on Metal and passes on the tiny reference, which the M1 Pro holds; the 35B needs more memory than that
Mac has. Work: the whole model on a Mac with the memory for it, its logits, its rates and its longest context. Its published draft
head is stored packed since 2026-12-26, the form Metal loads, and has not been loaded there at this size.

`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md` section 8, phase C; `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md`

#### A Mac encodes every kernel of every token again, because Metal does not replay a decode step

`open` · `architecture` · `perf` · `mila-src`

CUDA records a decode step once and replays it every token (`DecodeGraph.md`); on Metal `createDecodeRecording()`
returns null (`Dnn/Compute/Devices/Metal/MetalBackend.md` 4.4), so every network calls each step whole. Each family still turns replay on
whatever the device (`setDecodeReplay( true )` in `LlamaModel.ixx`, `GemmaModel.ixx`, `QwenModel.ixx`), so the first
decode of every Metal load warns "replay of the decode step is off for this network -- it could not be recorded",
words that mean a real failure on CUDA. Work: a recording on Metal, with indirect command buffers (Apple3 and later)
the candidate, its output that of running the step whole, and the self-check on the third decode step as on CUDA;
whether a device says it records, or the network tells a null recording from a failed one, is decided with it. Moved
from `Issues/Vnext.md` by the decision of 2026-11-27.

`Specifications/Dnn/Compute/DecodeGraph.md`; `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 4.4

#### Mila Assistant for the Mac is neither signed nor notarized, so a person who downloads it cannot open it

`in progress` · `apps` · `distribution`

Chat and Mila Assistant build and run on a Mac, and the window packages for one (`Apps/Assistant/Window/package.json`,
`build:mac`, an arm64 app signed ad hoc, which Gatekeeper refuses once it has been downloaded). A Mac app a person downloads is
signed and notarized under the project's Apple developer account, as a Developer ID disk image (`build:mac:signed`,
`Specifications/Apps/Assistant/MilaAssistant.md` section 9, item 4); the build is written and has not yet run with the certificate. The staged session stands alone:
it carries LLVM's C++ runtime inside itself and reaches the network through macOS's own transports, with no libcurl
(`Specifications/Networking/HttpClient.md` section 9; `otool -L`, 2026-11-14). It reads web pages through the grant's network,
and the files of a folder the person gives it through the grant's file checks, both tested on the Mac. Not labelled experimental where it is offered.
Not looked at: whether GitHub's macOS
runners reach Metal for CI.

#### Nothing tells a person how to build Mila on a Mac

`open` · `docs` · `build`

The success criterion has Chat and `mila-store` built on a Mac "with the documented toolchain", and `getting-started.md` and the README name
only Windows and Linux. What a build needs is known and written where only a developer looks: Homebrew's Clang and libc++, Xcode with its
Metal Toolchain (`xcodebuild -downloadComponent metaltoolchain`), macOS 27, and the `macos-clang-release` preset. Work: the prerequisites, the
build and the first run of Chat for a Mac in `getting-started.md`, the compiler table's row, the README's platforms, and which models a 16 GB Mac
holds. Not labelled experimental. Admitted 2026-12-26.

Gate: on a Mac with none of the toolchain installed, the written steps alone build Chat and `mila-store`, install a model and get an answer
from it.

`getting-started.md` sections 1, 3 and 6 · `CMakePresets.json` (`macos-clang-base`) · `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 9

#### Mila for Python does not build on a Mac

`open` · `binding` · `build` · `distribution`

`Lib/Bindings/Python/CMakeLists.txt` stops a configure without CUDA, and the binding names the CUDA device in three
files (`Mila_py.Runtime.cpp`, `Mila_py.Deployment.cpp`, `Wrappers/Mila_py.Wrappers.cpp`). No wheel is built for
Apple silicon, and none is published. Not labelled experimental on PyPI's page or in the README.

#### Nobody can see how Mila performs on a Mac next to llama.cpp

`in progress` · `perf` · `docs` · `measured`

Measured on Llama 3.2 3B, Llama 3.1 8B and Gemma 4 12B against llama.cpp b12138 and MLX on the same Mac
(`Notebooks/MetalRates.md`), by `Lib/Tools/MetalModelTiming`, `llama-bench` and `mlx_lm benchmark` at the same shapes;
before that on Llama 3.2 3B alone (`Archived/Dnn/Compute/Devices/Metal/MetalFirstModel.md` section 5). The rates of that notebook's section 2
predate its section 4's decode changes. Not yet: a script in the tree that reruns all three, and a page that shows
them. Absent: no published surface shows a Mac number.

#### Every Metal kernel launch finds its buffers by address, and a kernel Mila lacks is refused at load, where a CUDA launch is resolved when it is compiled

`in progress` · `architecture` · `perf` · `mila-src`

The operation is chosen at compile time on both backends (`OperationTraits.Metal.ixx`); the launch below it is not. An
operation now resolves every kernel it may dispatch when it is constructed and holds the pipelines
(`MetalBackend.md` 4.3), so no `forward` formats a name or takes the library's lock. What is left:
`MetalExecutionContext::dispatch` still turns every bound address back into a buffer and offset
(`MetalDevice::locate`, a `std::map::upper_bound` under a shared mutex), inside an autorelease pool of its own, and
decode replay is off on Metal, so that runs again every token. A kernel's name is still a string formatted from
template arguments, so a missing instance is refused when a model loads, not when Mila compiles. TensorOps' stateless
functions still look their kernel up by name at each call. Considered for the rest: names fixed at compile time from
each op's template arguments, a Metal tensor carrying its buffer and offset, and one pool a pass. A Metal System Trace
of Gemma 4 12B's decode shows the GPU busy about 97% of each token and about 2 ms idle between its command buffers,
which bounds the host's share. `Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` section 4.

### Model fixes and parity

A model's own defects, and gaps between the families, the user admitted to this release with no ROADMAP criterion
behind them.

#### Accents, curly quotes and dashes reach Llama, Qwen and GPT-2 in pieces the models were not trained on

`open` · `tokenizer` · `gpt` · `llama` · `qwen` · `mila-src`

Mila tokenizes much text outside ASCII differently from HuggingFace. `\p{L}` and `\p{N}`
(`BpePreTokenizationMode.ixx:33`, `:57`) compile in no standard `std::regex`, so
`BpeTokenizer.ixx:344` throws and falls back to an ASCII scanner — in every build, the published
Linux container included. The tokenizer fixtures were English-only, so no parity test caught it: the
agentic-text tests (`BpeTokenizerLlama32` and `BpeTokenizerQwen`, `Encode_AgenticText_*`) are held to
HuggingFace on ASCII alone for this reason, and gain a non-ASCII part with the fix.

Measured 2026-10-20 on `Tools/Quantization/corpus/calibration_qwen38_code.txt` cut into 1,191 pieces of
about 2,000 characters: every ASCII piece matches HuggingFace's ids for both families, and of the 368
pieces holding any non-ASCII text 247 differ for Llama (token count off by 4,797 of 199,137) and 243 for
Qwen (5,814 of 188,280). Qwen also has no NFC normalization stage (`Qwen3.8.md`), which may account for
some of what remains once the pattern is exact; measure after, not before.

The fix is PCRE2, RE2, or a hand-written Unicode scanner, which makes this a vendored-dependency
decision as much as a tokenizer one — the same ground the curl pin sits on.

Qwen 3.8 takes the same path (2026-10-03). It surfaced in ContextProfile's loss arm: of the five PG-19
books the 2.82-bit build scored at 74752, the one that is UTF-8 -- 26183, curly quotes throughout,
13,532 non-ASCII bytes -- is the one whose loss rises with context and fails gate 1 in every band
(2.86 to 2.99 nats a token), where the four ASCII books fall with context and pass.

Qwen 4 reads the same vocabulary by the same path, so a person's accents, curly quotes and dashes reach it in pieces it
was not trained on; its first real chat logged the warning (2026-12-21). What that costs its answers is not measured.

#### The Gemma 4 26B-A4B leaves Claude Code about 7,000 tokens of working room on a 16 GB card

`open` · `gemma` · `perf` · `measured`

Claude Code 2.1.300's first request renders to about 20,400 tokens, and the 26B-A4B loads on the RTX 5060 Ti at
27,648 -- under half of the 64K set as the minimum context for an agentic workflow (`Qwen3.8.md` section 5), on
one of the two models Mila calls agentic. Not measured: the 12B's room, or whether the 26B-A4B's context is held back
for a full prefill chunk as Qwen's was.

`Apps/Server/docs/harnesses.md` *Tested With*

#### The Python binding and Mila's context measurements cut a Gemma tool result down to one field, where Google's template gives the model the whole text

`open` · `gemma` · `apps` · `mila-src`

The template renders a result given as text under `value:`, whole; `formatToolResponse` parses a JSON envelope and
keeps one output field (added for Codex's envelope, whose chunk id the model echoed). `GemmaChatProtocol` renders it
as the template does, and the inference server and Chat (since `+82`) render through it, so the distillation, for
the one client whose envelope needs it, belongs in the server's wire work; not checked whether the server does it
since it switched. The binding's wrappers (`Mila_py.Wrappers.cpp:147`, `:179`) and `Tools/ContextProfile`
(`ContextProfile.ixx:863`) still distil.

In the same template, a calling turn's text renders after its results and the turn closes with `<turn|>`; because
the last thing rendered was a result, the next reply opens with only `<|channel>thought\n` (or nothing, with
thinking off) and no `<|turn>model`. So a resume whose assistant turn carries both text and calls -- Codex and
Claude Code send that shape -- shows the model its own text again after the results and starts the reply outside
any turn (found 2026-10-20 in a Codex session on the 26B-A4B, thinking on). Mila's port matches the template, and
llama.cpp rendered Gemma prompts byte-identically on 2026-10-19. Not checked: whether Google's own serving renders
it this way, and whether moving the text before the call, or dropping it, changes Gemma's agentic results.

`Lib/Src/Dnn/Models/Gemma/Gemma.Protocol.ixx` `formatToolResponse`

#### Gemma 4 12B's greedy reply changes early with its drafter on the RTX 4070

`open` · `gemma` · `mila-src`

Pinned by UUID, the same build at `+68` (a change that touches no model code) passes on the 5060 Ti and fails on the
4070: drafted and plain greedy tokens part within the first 256, where the test's comment says the reply first parts
at token 402, measured 2026-10-05. Not checked: on which card that was measured, and the token at which they part on
the 4070.

`Lib/Tests/Dnn/Models/Gemma/Gemma.DraftModel.Cuda.cpp:367` `Gemma4_12B_GreedyGenerationIsUnchanged`

#### Gemma 4 12B in BF16 strays ten times further from HuggingFace at two positions near its sliding window, on CUDA and on a Mac

`open` · `gemma` · `measured`

Q4_0 at BF16, a 993-token prefill of a PG-19 book, then 63 decodes teacher-forced across the local layers' window of
1024. Rows 19 and 57 (positions 1011 and 1049) are about 3e-1 relative L2 from HuggingFace FP32 on the package's decoded
weights, every other row at most 3.4e-2, and HuggingFace's own BF16 run's worst is 2.5e-2; no argmax changes on CUDA.
CUDA on the 5060 Ti shows it at `0.21.0-dev+123`. On the M1 Pro, a Metal kernel change that alters only the order of
float sums moves it: row 19 is 1.87e-2 before it and 2.66e-1 with RMSNorm across a 256-thread threadgroup per row.
FP16 on Metal stays near 2e-3. So these look like positions where BF16 magnifies
any change of rounding order, and CUDA's rows the same effect rather than a CUDA defect. Not shown: what makes those
positions sensitive; the activation ranges there have not been read. The Metal BF16 test failed until `+130`'s one-row
Q4_0 kernel changed the order of the sums again: worst 2.14e-2 against the bar of 2.54e-2 (2026-11-09).

`Lib/Tests/Dnn/Models/Gemma/GemmaModel.HuggingFaceReference.Metal.cpp` `AcrossTheWindowEdge`,
`GemmaModel.HuggingFaceReference.Cuda.cpp` `Q4_0_AcrossTheWindowEdge`

#### Qwen 4 writes a yes or no argument as `True`, and the call is refused

`open` · `qwen` · `agents` · `mila-src`

Seen 2026-12-22 in Mila Assistant: `make_project` was called twice with a boolean written `True`, which is read as JSON, where only `true` is
a boolean, and so refused as a string. The app's descriptions said "True when" and now say "true when". Qwen's own template writes `true`, so
the capital form is likely the model echoing the description. To decide: whether the reader takes `True` and `False` for a parameter the
schema makes a boolean; it sees no schema today. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: a call whose boolean is written `True` runs with the value it means, and a parameter that is text keeps the word `True` as text.

`Lib/Src/Dnn/Models/Qwen/Qwen.Protocol.ixx` (`typedParameterValue`)

### Internal fixes

Defects in the library the user admitted to this release with no ROADMAP criterion behind them.

#### A load can take more of the card than its plan priced

`open` · `models` · `mila-src` · `measured`

Measured 2026-10-03 on the RTX 5060 Ti (`ProfileModel --model qwen --quantization fp4`): from the post-initialization
baseline, Qwen 3.8 27B FP4 consumed 14,962 MiB at context 8192 against a footprint of 14,920; at 16384 the plan left a
26 MiB margin and the card read zero free after the load -- the condition the planner's exactness exists to prevent.
Not attributed. That model is dropped from the release, and whether another shows the gap is not measured.

Two device allocations are known to sit outside every price. `CudaExecutionContext` allocates the decode position
(`setDecodePosition`, one `int`) on its first decode step and the prefill key bounds (`key_bounds_`, `:456`) on first
use, each by its own `cudaMalloc`, outside `reserveScratch` and outside every `getMemoryStats` a plan reads; a small
allocation can cost a whole granule. Work: measure Qwen 4 35B-A3B and Gemma 4 12B the same way, attribute any gap, and bring
each allocation a load or a decode step makes under the plan's price.

Gate: free memory after a load and the first decode steps is at least the margin the plan states, on Qwen 4
35B-A3B and on Gemma 4 12B; `PlanEqualsBuild` covers the context's own allocations.

`Specifications/Dnn/Models/ModelFamilyParity.md` 8.3, Q4

#### The FP8 batched path rounds every weight before it scales

`open` · `quantization` · `llama` · `mila-src`

`dequantize_fp8_to_bf16_kernel` (`CudaFp8Prefill.cu:79-82`) stores `fp8 * scale` as BF16, so every staged weight is
rounded before the GEMM, where the decode matvec multiplies exact FP8 values and applies the per-channel scale once,
in FP32. An E4M3 value is exact in BF16, so the error comes only from folding the scale in early; measured against
exact logits (`ModelFamilyParity.md` 8.2, G1 result), the staged path's extra error is this rounding alone,
reproduced to four digits by a model of it. Every per-channel FP8 Linear at more than one row takes the path: since
`0.21.0-dev+31` Gemma's head no longer does, and the Linears of Llama's FP8 packages still do.

Decided 2026-09-26: scale after the dot product, as its own change. Gate: a Linear-level test against exact
FP64, and `Gemma.LogLikelihood.Cuda.cpp`'s window bound set back from 2e-3 to 1e-3.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Fp8Prefill/CudaFp8Prefill.cu:79`

#### A model under a Windows path with characters outside the ANSI code page cannot be opened

`open` · `distribution` · `build` · `mila-src`

`WeightsReader`, `SafeTensors` and `LocalDirectoryHub` open with `std::fopen( filepath.string().c_str(), ... )`. On Windows
`path::string()` converts to the ANSI code page, so a path it cannot represent fails to open, and the store lives
under `%LOCALAPPDATA%`: a user whose profile name has such characters cannot load any model. Found 2026-09-29
clearing the `fopen` deprecation warning; not reproduced. The fix opens by `path::c_str()` (wide on Windows) without
an `#ifdef` in a module. `SafeTensors` and `TokenSequenceLoader` can take `<fstream>`, which also removes the
library's only C4996 and unblocks the warnings ratchet (`Vnext.md`); `WeightsReader` keeps positioned reads beside
its mapping, since faulting a large model through the mapped view throttles below disk bandwidth.

Gate: a model installed under a store path with characters outside the code page loads.

`Lib/Src/Dnn/Serialization/WeightsReader.ixx:193` · `Lib/Src/Dnn/Serialization/SafeTensors.ixx:188`

#### The published binaries and images are built on CUDA 13.3, and v0.21.0 is to ship on 13.5

`in progress` · `build` · `ci` · `distribution`

*Decided 2026-11-17:* v0.21.0 moves to CUDA 13.5 before it releases. Which 13.5 patch, and when, is not decided;
the sites below then move from 13.4 to it as one move, and the gate's 13.4.3 reads as that patch. Until then:

The declared toolkit is 13.4.3 in the tree; what remains is building and verifying on it. Docker Hub has
carried `nvidia/cuda:13.4.3-{base,runtime,devel}-ubuntu{22,24,26}.04` since 2026-10-17 (read on Docker Hub
2026-10-20), and the local toolkit is 13.4.3 (nvcc 13.4.92). The move was decided for 13.4.1 on 2026-09-24
-- the minor is where behaviour and the driver floor move, so it should surface early in the cycle --
and each later patch replaced the one before it rather than adding a second move.

The sites (RELEASING.md, toolkit paragraph): the base images in `Docker/Dockerfile.wheel`,
`Docker/Dockerfile.runtime`, `Docker/Dockerfile` and `build-pipeline.yml` name the patch; `$cudaVersion` in
`Publishing/pypi/build-wheel-windows.ps1` names the `v13.4` directory, so the Windows wheel takes whatever 13.4
patch is installed there. The docs name the minor, except `getting-started.md`'s WSL installer URL and
filename, which carry the patch. `RELEASING.md` records what the `0.20.0b3` wheels were built on and stays.

Consequences to carry into the work. Wheel users see nothing — the `nvidia-*` dependencies and
minor version compatibility, and this is now checked rather than assumed: a 13.3-built wheel loads
and generates correctly against the `>=13.0` floor those dependencies declare, on Windows
empirically and on Linux by symbol (`RELEASING.md`, *What the declared toolkit is not*). Moving the
build to 13.4 does not disturb that, but re-check the floor if the cuBLASLt surface grows. Image
users' driver floor rises: the base image's `NVIDIA_REQUIRE_CUDA`
becomes `cuda>=13.4`, and the container toolkit refuses a GeForce driver below it; the driver a 13.x
toolkit needs under minor version compatibility is 580 or later on every patch. `x64-validate`,
`x64-wheel`, `claude-gate` and `x64-claude-validate` are still configured against v13.3 while
`CUDA_PATH` names v13.4 — reconfigure them deliberately. Published tok/s figures and the cuBLASLt
findings in the specs are 13.3 measurements; re-measure them once, just before the release, on the
13.4.3 that ships. CI's first run starts with a cold ccache.

Admitted 2026-10-10: the Docker Hub images move to 13.4 for v0.21.0, and with them every site above, as one move.

Gate: every image `publish-image.sh` pushes is built `FROM` `nvidia/cuda:13.4.3-*` and passes `verify-image.sh`; the
wheels are built on 13.4.3 and pass the clean room; no document declares a toolkit other than 13.4 except
`RELEASING.md`'s records of what earlier wheels were built on.

`RELEASING.md`, the toolkit paragraph · `Docker/Dockerfile.runtime:21`

#### Releasing Mila is still a day of manual steps, and the release script stops before anything is published

`open` · `ci` · `build` · `distribution`

`Publishing/release/release.py` (`+2`) builds and verifies a release locally from a `git archive` export — the
Windows and Linux wheels, their install tests, both images and their checks, nine stages unattended in about an
hour — and `prepare` / `finish` set the version, merge `dev` into `master` and tag, all in the local repository.
What it does not do is everything a publish is (`RELEASING.md`, steps 1 and 8 to 11), and what has changed since:

- The server's wheel, a fifth file since `+56`, and the CUDA 13.4.3 base images are not in its stages.
- No Linux clang build and full suite from the export (ReleaseAutomation.md ring 2), so a patch tag builds nothing.
- Publishing: the TestPyPI upload and the wait for the index before the clean room is dispatched, the PyPI
  upload, the Docker Hub push behind a real approval rather than a piped prompt, the Hub overview through its
  API, the tag push, the GitHub Release and Discussion at step 11, and the site's publish dispatch.
- The release still validates a `.devN` snapshot at step 1 and ships a different build at step 8; staging the
  exact files, verifying them, then promoting them closes that.

`ReleaseAutomation.md` is still marked Draft, with its section 8 decisions open. Admitted 2026-10-10, to
be finished in this release.

Gate: v0.21.0 is released by the script, from one command, with the maintainer's approvals the only manual steps.

`Publishing/release/release.py` · `Specifications/Publishing/ReleaseAutomation.md` · `RELEASING.md`

#### The deployment types repeat their namespace in their names

`open` · `api` · `mila-src` · `breaking`

`Mila::Deployment::DeploymentPlan`, `DeploymentPlans`, `DeploymentRequest`, `DeploymentRefusal` and
`DeploymentRefusedError` kept the names `Deployment.md` 12.7 recorded when the planner moved to the top-level
namespace at `0.21.0-dev+6`. The namespace lets them drop the prefix, as `Mila::Dnn::Conversation` did for `Turn` and
`ToolCall`, and v0.21 is the release that first publishes them, so renaming before the tag costs no user a
migration. `DeviceReading` is not part of this: its replacement name waits on `Deployment.md` 12.5 (`Vnext.md`).

Gate: the types, the binding's projection and `Deployment.md` use the short names.

`Lib/Src/Deployment/`

#### The same installed model loads through one app and is refused through another, because each app decides for itself how to load it

`in progress` · `api` · `distribution` · `apps` · `binding` · `mila-src`

The library installs and stores models, but nothing in it loads one by its store name. Chat
(`Chat.ModelCatalog.ixx:130-260`), the binding (`Mila_py.Wrappers.cpp:296-381`, two parsers) and the inference
server (`model_worker.py:66`) each map a record's `architecture` to a family and its `variant` to a weight format,
and the copies disagree: Chat loads `cb2-3` and `q4_0` where the binding's shared parser refuses both and its Qwen
parser refuses `q4_0`. All of them key on `variant`, which the record calls descriptive, rather than
`weight_quantization`. The quantize-on-load rules exist only in Chat, and so does "will it fit": a context ladder
of Chat's own beside the planner, which it has been seen to disagree with. Root causes: `Deployment.md` 12.6 (the
request's weight format defaults to the package's own) was decided and never built, so every caller must restate
what the weights already are; and 12.4 left the family switch to every caller.

Decided 2026-10-12: settled now, in `Mila::Deployment` -- an installed model is looked up and planned by
name through the library (`Deployment.md` 8.1), each app loading it through its family's own type, and an FP32
package is refused, since FP32 is GPT-2's precision and no instruct model has one. Absorbs `Vnext.md`'s "the model list prices against total memory" (12.5).

Gate: no app or the binding parses `architecture` or `variant`; a model loads or is refused identically through
Chat, the binding and the inference server; `/model list` and `mila-store` report the planner's answer; a request
naming no weight format loads every published variant.

`Specifications/Deployment/Deployment.md` 8.1 · `Apps/Chat/Src/Models/Chat.ModelCatalog.ixx`

#### Chat and the inference server live under a directory named for what they are not, and Mila's commands follow three naming styles

`in progress` · `apps` · `build` · `breaking`

`Mila/Adaptors/` held Chat and the inference server, which are applications. The commands a user types are
`mila-chat`, `mila-server`, `mila` and `ExportArtifact`. Decided 2026-10-11 (`MilaCommandLineReview.md` 4.1):

- `Mila/Adaptors/Chat` to `Apps/Chat`, `Mila/Adaptors/Inference/Server` to `Apps/Server`, with the CMake
  option, the wheel and image paths, `CLAUDE.md`, and the area tag in `Tags.md` (now `apps`) following.
- The store tool leaves `Lib/Tools/Cli` for `Lib/Store` and is renamed `mila-store`: the website's Get
  Started, Chat's shell hints, the image's link and `install` verb, and the image checks.
- Every command a user types is lowercase with hyphens and the `mila-` prefix, the same on every platform.
  `ExportArtifact` keeps its name and place: it does not ship in v0.21.0 (notebook section 4.2).

Gate: a clean configure of every preset, the full suite, the runtime image's checks, and no tracked file naming
`Mila/Adaptors/` or the `mila` command except where it records the move.

`Specifications/Notebooks/MilaCommandLineReview.md` 4.1 and 6 · `Apps/Chat/` · `Apps/Server/` · `Lib/Store/`

#### Clang can no longer compile Chat, because every Mila module repeats the standard library's text

`in progress` · `build` · `mila-src` · `api` · `ci`

The runtime image build of 2026-10-12 (`0.21.0-dev+61`, Clang 21.1.8) stops at `mila-chat`'s `main.cpp`: "ran out of
source locations". Clang addresses everything a translation unit reads in a 32-bit space, and `main.cpp` used 99%
of it, 2.13 GB of that loaded from module files, because every module's global module fragment includes the
standard headers again (libstdc++'s `version.h` entered 7,820 times). `Chat.ixx` compiled just under. Every module
added moves the next importer closer, so no image, and no Linux build of the apps, can be made until it is fixed.

The fix is `import std;` in the library: measured on a 60-module probe with CUDA headers in a quarter of them,
the space one importer loads falls from 609 MB to 113 MB, and the remainder is mostly CUDA headers, about 6 MB
per module that includes them (`import-std-probe`, 2026-10-12). It also clears GitHub #30's two
failures on MSVC, which Microsoft has fixed in a release not yet out. Settled by the probe: modules that keep
CUDA headers in their global module fragment still work, though on MSVC an importer keeps its `#include`s before
`import Mila;`; and CMake's `import std` support is still experimental through 4.4.4, so a library using it forces
every FetchContent consumer to set the gate itself. Decided 2026-10-12: Mila builds its own `std` and
`std.compat` modules from the source the toolchain ships, found through the manifest each one publishes, until
CMake's support is no longer experimental; a consumer that sets no gate built and ran on MSVC with CMake 4.0.1 and
4.3.1 and on Clang with 4.2.3, and gets `import std;` through Mila. Clang's floor becomes a standard library that ships a `std`
module (libstdc++ 15, libc++ 17).

Clang's floor also becomes 22 (decided 2026-10-12). Clang 21 rejects libstdc++'s `shared_ptr` friends with
"cannot befriend target of using declaration" in a module that instantiates one while a textual libstdc++ header and
the `std` module are both reachable (LLVM #156604, #138558), which every module holding a `Tensor` member meets; the
fix landed after 21 branched, and 22.1.2 builds `mila-chat`. Measured on Clang 22 with every module
converted: `mila-chat`'s `main.cpp` uses 0.475 GB of the 2.15 GB space, from over it, which Clang 22 alone leaves
unchanged. Every module interface imports `std` now; left are the test and sample translation units, which keep
their includes before `import Mila;`, and the gate's own checks.

Checked 2026-10-13: `QuickStart/Cpp` builds through FetchContent with no `import std` setting and without its
`<sstream>` workaround on MSVC (and runs) and on Clang 22; the published sample keeps the workaround while it pins
`v0.20.0`, and loses it when the release moves the tag. A consumer that also turns on CMake's own `import std` builds
and runs on both compilers: each target compiles against its own `std`. GitHub #30's workarounds in the binding and
the NgramEmbedding test are deleted. Both images build on Clang 22 and generate on a model this tree reads; their
scripted checks fail only on the published packages, which this tree refuses ("A model installed under v0.20 stops
loading when Mila is upgraded"), and pass once that lands. The Linux wheel stays on Ubuntu 24.04 with gcc-15's
libstdc++ from the Ubuntu toolchain PPA (decided 2026-10-13), measures `manylinux_2_38` as before, and gains a
cp314 wheel for Ubuntu 26.04's Python, which runs end to end there. Mila uses `import std;` alone, with the
standard library's C names qualified.

Work, each step leaving the tree building on MSVC and Clang:

1. The `std` module target in the tree, as the probe built it.
2. The plumbing in the tree and one converted module; a WSL Clang build of `mila-chat` reports its source
   location use (`-Xclang -print-stats`), and that number is the measure for every step after.
3. The modules in batches, by directory, the heaviest importers first, until `mila-chat` and the images build.
4. The rest of the modules, Chat, `mila-store`, the binding, the tests and the samples, then GitHub #30's
   workarounds deleted where the conversion removes their cause.

Gate: both images build and pass their checks; every target builds on MSVC and Clang with the full suite
passing; `QuickStart/Cpp` builds through FetchContent with no `import std` setting of its own; `CLAUDE.md`,
`getting-started.md` and the images state the new Clang floor.

`Lib/CMakeLists.txt` · GitHub #30

#### A 64-bit sampling seed keeps only its low 32 bits

`open` · `mila-src`

`reseed( std::uint64_t )` casts to `std::mt19937::result_type` and `mt19937::seed` keeps 32 bits, so seeds 2^32
apart -- and OpenAI's -1 and 4294967295 -- give the same stream while the API says each is a different seed. A
`std::seed_seq` of both halves would keep all 64.

`Lib/Src/Dnn/Samplers/TokenSampler.ixx` `reseed`

#### A greedy reply through the inference server can depend on the request before it

`open` · `mila-src` · `binding` · `apps`

Reusing a cached prompt prefix rounds a prompt differently from a whole prefill (Llama 3.2 3B BF16 departs at the
tenth sampled token), so since 2026-10-18 a seeded call prefills whole. An unseeded greedy request still reuses, so
at a near-tie its reply depends on what the server ran before -- the case an engine comparison at greedy through the
server is in. Not checked: how often greedy flips on real prompts, and whether greedy calls should also prefill
whole.

`Lib/Bindings/Python/Wrappers/Mila_py.Wrappers.cpp` (reuse off only with a seed) · `Specifications/Dnn/Core/Generation/PromptCaching.md` section 5

#### Library doc comments still describe the retired operation registry and the removed operation bases

`open` · `docs` · `mila-src`

`Mila.ixx:108` records the runtime `OperationRegistry` as retired, and no `UnaryOperation`, `BinaryOperation` or
`PairedOperation` class exists, but the Doxygen of Residual, Softmax, Lpe, SoftmaxCrossEntropy, Gelu and others still
says they obtain a backend from the registry or derive from those bases; a grep counts 28 mentions of the bases.
This is the bounded part of `Vnext.md`'s "Public Doxygen still describes a world that was refactored away".

`Connections/Residual.ixx:8` · `Normalization/Softmax.ixx:44` · `Encodings/Lpe/Lpe.ixx:53` ·
`Losses/SoftmaxCrossEntropy.ixx:11`

#### Code retired under the old keep-it-in-the-tree rule still sits in the tree

`open` · `mila-src` · `build`

Retired code is deleted and git history is the archive. Wholly retired files, out of the build:
`Gqa.Decode.Bf16.cu`, `Gqa.Flash.Wmma.cu`, `Gqa.Flash.Bf16.cu`, `CudaRopeOp.Cache.ixx`, `MLP.Dispatch.ixx`,
Chat's `Chat.GemmaToolCallParser.ixx` and `Chat.QwenProtocol.ixx`, and the tests `CudaRopeOp.Calculated.Cuda.cpp` and `Gemma.DelegatedFeedForward.Cuda.cpp`, with
their commented-out entries in `Lib/CMakeLists.txt:276` and `Lib/Tests/CMakeLists.txt:253`. Retired functions
inside live modules: `Tools/Quantization/pack_qwen.py:162` and `artifact.py:181`. Specs that cite a retired file as a
reference are reread when it goes.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Attention/GQA/Kernels/`

#### A consumer build on Clang warns that a random-fill operation uses a cudaMalloc local to another translation unit

`open` · `mila-src` · `build`

Building QuickStart inside the devel image with Clang 22 (2026-10-13) gives four
`-Wreference-tu-local-entity-in-other-tu` warnings, from `fill_uniform` and `fill_normal` instantiating
`cudaMalloc<float>`, the CUDA runtime header's template, which the module's global fragment declares. Not checked:
whether Clang 21 warned too, and whether it is only a warning or a real ODR hazard.

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Random.ixx:266`

#### CI never compiles the CUDA build, so Clang portability defects in the code users run go unseen

`open` · `ci` · `build`

The CPU-only job compiles a different module graph -- the CUDA modules are absent -- so a missing `#include` that
MSVC resolves transitively in CUDA-side or model code reaches Linux only when someone builds the GPU configuration
there. nvcc and Clang compile CUDA code on a runner with no GPU, so a job that configures `MILA_ENABLE_CUDA=ON` and
builds without running catches that class in the code users get. It needs the CUDA toolkit on the runner; the dev
image already carries it (`Docker/Dockerfile`).

`.github/workflows/build-pipeline.yml:198`

#### Three Gemma 4 26B-A4B tests fail instead of skipping when its BF16 weights are a partial file

`open` · `gemma`

Found 2026-10-20 in the full suite: `Fp4Load_...`, `Q4_0Load_...` and `GemmaMixtureOfExpertsParityCudaTests.
LayerStream_MatchesHuggingFaceReference` fail in milliseconds with "Failed to read rank of 'tf_layer_24...'".
`Data/Models/Gemma/gemma4_26b_a4b_it_qat_bf16.bin` is 32,734 bytes, written 2026-10-19 22:44 by a 26B conversion
that crashed (0xC0000005 in 5 s, empty log, `gemma26b-gates\convert-26b.log`) while the Gemma BF16
checkpoints were being restored; the 12B's re-conversion succeeded. The tests decide to run on the file existing,
so a partial file turns a skip into a failure. Not known: why the converter crashed (the HF cache holds the 49 GB
QAT checkpoint). Admitted 2026-10-20, out of `Untriaged.md`.

Work: the 26B's BF16 weights reconverted; the three tests skip, naming the reason, when the file is not a complete
weights file; the Gemma converter writes beside its destination and renames on success, so a converter that dies
leaves no file; and `ShardedCheckpoint` (`Converters/common.py`) reads each tensor at its offset, since `safe_open` could not map
Google's 49.9 GB shard (os error 1455, 11 GB of commit free), where plain reads worked.

Gate: the full suite passes with the 26B's BF16 weights absent, partial and complete, and a conversion killed part
way leaves no file at its destination.

`Lib/Tests/Dnn/Models/Gemma/GemmaModel.MixtureOfExperts.Load.Cuda.cpp:76` · `Lib/Tools/Converters/Gemma/`

#### The inference server logs a client's dropped connection on Windows as an error with a traceback

`open` · `apps`

Found 2026-10-19 in the Codex session against Qwen 3.8 `fp4-cb3`: between two requests asyncio logged `ERROR
Exception in callback _ProactorBasePipeTransport._call_connection_lost()` with a `ConnectionResetError` [WinError
10054] traceback, and the next request was served normally; Codex's five turns all completed. It is the Windows
proactor loop reporting a peer that reset an idle keep-alive connection. Not checked: whether uvicorn's own loop
setting or a handler for that one exception removes it, and whether it appears on Linux. Admitted 2026-10-20,
out of `Untriaged.md`.

Gate: a client that resets an idle keep-alive connection leaves no error and no traceback in the server's log, and
an exception in a request still logs one.

`Apps/Server/src/mila_llm_server/app.py` (event loop)

#### Zeroing part of a tensor on CUDA writes past the part, and can run past its memory

`open` · `mila-src`

The byte count is `getStorageSize()`, the whole buffer's, while the destination starts at the view's offset, so a view at offset k zeroes k
elements past the buffer's end. Found by reading, when the same line failed a test on Metal; not run on CUDA. Whether any caller zeroes a
view, and whether `Tensor::getStorageSize`'s other callers make the same mistake, has not been looked at. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: a test zeroes a view in the middle of a tensor on CUDA and finds every element outside it unchanged; each other caller of
`getStorageSize` is read for views.

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Zero.ixx:69`

#### Destroying a token loader can hang the program for good

`open` · `training` · `mila-src`

A full suite stopped at `Reset_Functionality` for two and a half hours on 2026-11-04. `~TokenSequenceLoader` sets `stop_` and notifies without
holding the mutex, so it can fall between the producer's check of `stop_` and its untimed wait: the notify is lost and `join` never returns. The
cause is read from the code, not reproduced; 123 repeats alone passed. Likely fix: `stop_` set under the lock. Beside it, a test sets
`max_queue_size`, which the loader no longer reads and Clang warns about; the field goes, or the test does. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: `stop_` is written under the mutex the producer waits with, and the loader's tests pass a thousand repeats.

`Lib/Src/Data/Loaders/TokenSequenceLoader.ixx` · `Lib/Tests/Data/Loaders/TokenSequenceLoader.cpp`

#### The commit check passes when `Version.txt` is empty

`open` · `ci`

"The release version is written consistently" passed on 2026-12-23 after a script had emptied the file, since the check compares the published
sites with each other and reads `Version.txt` only under `--expect`. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: the check refuses a `Version.txt` that is empty or is not a version.

`Publishing/hooks/commit_checks.py` · `Publishing/release/version_sites.py` (`command_check`)

#### Two Mila programs can take the same card, and the second is given whatever memory is left

`open` · `architecture` · `apps` · `mila-src`

Nothing records which program is using a device, so a second one gets a shorter context, or a refusal about memory that does not name the cause,
and the two slow each other. Decided in `Deployment.md` 12.12: a card has one owner, first come first served, and a second program is refused at
once with the owner named. That section lists its open points, among them how a claim ends when a program crashes, on Windows, macOS and Linux.
It is the claim step 1 of 3.7 opens a model with. Admitted 2026-12-26, out of `Untriaged.md`.

Gate: `Deployment.md` 3.7, H5, on each platform, and a program killed while it owns a card leaves the card free.

`Specifications/Deployment/Deployment.md` 3.7, 12.12 · `Lib/Src/Deployment/ModelHandle.ixx`
