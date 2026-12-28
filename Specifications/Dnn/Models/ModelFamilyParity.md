# Model Family Parity

What each supported model family can do in Mila, measured against the others and against what the base
model can do upstream. The matrix is the definition of a finished family: every gap is closed, or recorded
as not applicable with the architectural reason.

Written 2026-09-25 at `0.21.0-dev+7`, from a survey of the code at that commit. The rules in section 1
were decided 2026-09-25. **This is a pass over the existing families, not a ROADMAP theme**.
It runs family by family, Gemma 4 first. Sections 3 to 6 were brought to `0.21.0-dev+227` on 2026-12-27, with Qwen 4's column. Starting a family turns its gaps into
`BACKLOG.md` entries under that family's existing theme -- after checking `Vnext.md`, `Future.md` and
`Untriaged.md` for entries that already cover them -- and the family is finished when those entries are
gone. A cell here changes in the commit that closes it.

Section 8, the implementation plan, was added 2026-09-26 at `0.21.0-dev+8`, from a review of the Gemma chassis
and its mixture-of-experts path; its code anchors were checked at that commit. The 26B-A4B's cells (3.6, section 4),
its stages (8.2, G5 to G6) and section 9 items 6, 9, 18 and 19 were revised 2026-09-29 at `0.21.0-dev+20`, when the
model's bar was set at parity with every other published model and its format at Q4_0.

---

## 1. The Rules

**Families share capabilities.** The families were built one after another -- Llama 3.2 and 3.1 first,
then Gemma 4 12B, then Qwen 3.8 27B with two quantization policies, then the Gemma 4 mixture of experts --
and each stage added capabilities, and in places removed them, without carrying them back to the families
already built. The order a family was built in is never a reason for it to lack a capability. A difference
is legitimate only when the architecture rules it out, and then the reason is written in section 5.

**The reference card is 16 GB.** Development until 2026-08 ran on a 12 GB RTX 4070, and some upstream
capabilities were left out or deferred to fit it. The 16 GB RTX 5060 Ti is now the card Mila is designed
for: **a capability the base model has upstream is in scope unless it cannot fit 16 GB at the published
precision**, and "it did not fit 12 GB" no longer justifies leaving it out. 12 GB remains a supported card
for the models that fit it -- it is a tier, not the ceiling. A mixture of experts is planned for the machine it is on: whole
where that is best, part of its experts in host memory where it is not (`Gemma/Gemma4Experts.md`).

**Capabilities are shared; depth of optimization follows the card**. Every family keeps
the capabilities above, but how far each model is tuned -- its kernels' efficiency, its long-context
investigations, its further profiles -- follows the card class it is for. On the 16 GB card that is Gemma 4,
whose models fit with room to spend on context, a vision tower and a draft model; a 27B fits there with
none, and Qwen 3.8's tuning is not done: the model is dropped from 0.21 (2026-12-26, `Qwen3.8.md`). A capability one family has and another lacks is still a gap; a kernel one family has
tuned and another has not is not.

**Every automatic value is a validated value.** Since `Deployment.md` Phase 3 the planner may choose any
context length up to a model's trained maximum. A context the planner can choose is a context whose quality
has been measured; where it has not, the family is not finished.

---

## 2. The Models In Scope

| Model | Family | Published packages | Card it needs |
|---|---|---|---|
| Llama 3.2 1B Instruct | Llama | none -- converts and runs, unpublished (`Future.md`, "Publish `Llama-3.2-1B-Instruct-fp4` as the evaluation model") | 8 GB (about 1 GB of FP4 weights) |
| Llama 3.2 3B Instruct | Llama | `Llama-3.2-3B-Instruct-fp4` | 12 GB |
| Llama 3.1 8B Instruct | Llama | `Llama-3.1-8B-Instruct-fp4` | 12 GB |
| Gemma 4 12B | Gemma | `gemma-4-12b-it-fp4`, from v0.20; `gemma-4-12b-it-q4_0` replaces it, in the local hub | 12 GB |
| Gemma 4 26B-A4B | Gemma (mixture of experts) | none yet -- `gemma-4-26b-a4b-it-q4_0`, in the local hub | 16 GB |
| Qwen 3.8 27B | Qwen | `Qwen3.8-27B-fp4`; `Qwen3.8-27B-cb2-3` fitted, unpublished | FP4: 16 GB, short of 32K. cb2-3: 12-16 GB (8.3). Dropped from 0.21, 2026-12-26 |
| Qwen 4 35B-A3B | Qwen 4 (mixture of experts) | none yet -- `qwen4-35b-a3b-q4_0-q8_0`, in the local hub | 16 GB, with about 11 GB of pinned host memory (`Dnn/Models/Qwen4/Qwen4-MoE.md`) |

---

## 3. Parity Inside Mila

**Y** has it, **--** missing, **n/a** ruled out by the architecture (section 5). *Qwen 3.8* is deprecated (2026-12-27): its column is
kept for the model already published, and a gap in it is not work. The table is CUDA's; what Metal lacks is
`../Compute/Devices/Metal/MetalBackend.md`'s.

### 3.1 Generation

| Capability | Llama | Gemma | Qwen 3.8 | Qwen 4 | Anchor |
|---|---|---|---|---|---|
| Sampling on the device: top-k, top-p, seedable | Y | Y | Y | Y | the shared `TokenSampler`; Llama since 8.4 L5 |
| Sampling overlapped with the next forward | Y | Y | Y | Y | every family's loop enqueues the next decode before reading the token back |
| Prompt-prefix reuse | Y | Y | n/a | n/a | Llama and Gemma go back to any position; Qwen 3.8 and Qwen 4 return to the position saved at the end of a prompt (`savePosition`), which is what an agent's rounds need (section 5) |
| Drafted decoding | n/a | Y | -- | Y | Gemma by Google's drafter, which no installed package carries yet (`BACKLOG.md`); Qwen 4 by its own draft head, on wherever the plan stays as it is (`../../Deployment/Deployment.md` 2.1). Llama 3.x publishes neither |
| A conversation's state saved and restored | Y | Y | Y | Y | `SavedState.Cuda.cpp`, and Qwen 4's in `Qwen4Model.Parity.Cuda.cpp` (`../../Apps/Assistant/AssistantMasterSession.md` 8.2) |
| Correct at the trained context length | partial | Y | Y | partial | Llama's quality across the planner's range is L3; Qwen 4 is measured to 229,376, and nothing above 262,144 of its 1,048,576 |
| Flash-attention prefill | Y | Y | Y | Y | every BF16 build of every family, with no context threshold (8.4, L4) |

### 3.2 Weights and memory

| Capability | Llama | Gemma | Qwen 3.8 | Qwen 4 | Anchor |
|---|---|---|---|---|---|
| Quantize-on-load | Y | Y | partial | partial | `QuantizationDispatch.ixx`; `QwenModel` refuses a uniform FP8 body and Q4_0; `Qwen4Model` takes BF16 to Q4_0 experts, with Q8_0 dense layers or without, and refuses FP8 and FP4 |
| Embedding table and output head quantized with the body | -- | Y | Y | partial | Llama's are always BF16: about 1.4 GiB on 3.1 8B. Qwen 4's head is quantized with its Q8_0 dense layers |
| A tied checkpoint's embedding and head held once | -- | Y | n/a | n/a | Llama 3.2 1B and 3B tie them upstream (3.1 8B does not); the converter copies the table into `lm_head.weight` and the transformer loads both, a second BF16 copy of 0.73 GiB on the 3B and 0.49 GiB on the 1B, in the package and on the device. Gemma shares one table. Neither Qwen ties |
| Sub-4-bit codebook weights | -- | -- | Y | -- | the fitting and packing tools and the dispatch are Qwen 3.8's own. No new work: a model runs in the format it was trained for, or Q4_0 |
| Experts split between the card and host memory | n/a | -- (26B-A4B) | n/a | Y | Qwen 4 the first; Gemma 4 26B-A4B whole where that is best and split where it is not (`Gemma/Gemma4Experts.md`), BACKLOG |
| FP8 KV cache, on the caller's request | Y | Y | Y | Y | `dispatchKvCacheCompression`; Gemma's global layers only, its sliding ring stays BF16 (`../Quantization/Quantization.md` KV decision 6). `chooseDeployment` picks it where it is worth it |
| Sequence log-likelihood at the network layer, for the quality harness | Y | Y | Y | -- | `sequenceLogLikelihood` and `sequenceLogLikelihoodFrom` on each family's transformer, reached through `Tools/Measurement/LogLikelihoodHarness.h`. Qwen 4's config has the window and its transformer no implementation, so an in-library perplexity gate cannot measure it |
| Deployment planning, exact footprint | Y | Y | Y | Y | `Deployment.md` Phases 1 to 4 |
| Per-block activations pooled across layers | Y | Y | Y | Y | one block workspace installed on every block |

### 3.3 Grammar

| Capability | Llama | Gemma | Qwen 3.8 | Qwen 4 | Anchor |
|---|---|---|---|---|---|
| Chat template and tool grammar in `Lib/Src`, one renderer | Y | Y | Y | Y | each family's `ChatProtocol`; Chat reads every family's replies through `Conversation::ReplyReader` (`ModelHandle.md` 3.4) |
| Grammar projected to Python | Y | Y | Y | Y | `ChatProtocolHandle::forInstalledModel`, for whichever family the model is (`Mila_py.ChatProtocol.cpp`) |
| Reasoning channel | n/a | Y | Y | Y | |
| Tool calling in Chat and MIS | Y | Y | Y | Y | |

### 3.4 Validation

| Capability | Llama | Gemma | Qwen 3.8 | Qwen 4 | Anchor |
|---|---|---|---|---|---|
| Agreement with HuggingFace | Y | Y | Y | partial | `GemmaModel.Parity.Cuda.cpp`, `QwenModel.Parity.Cuda.cpp`; Llama's `Llama.HuggingFaceReference.Cuda.cpp` (tiny model, in the suite) and `Llama.LogLikelihood.Cuda.cpp` (the real 3.2 1B, opt-in). Qwen 4: the tiny model's token in the suite, and the 35B streamed a layer at a time at FP32 and BF16 with its top token (`Qwen4Model.Parity.Cuda.cpp`), since no card holds it whole |
| Tokenizer ids equal HuggingFace's on agentic text, in the suite | Y | Y | Y | Y | `BpeTokenizer.Gemma.cpp`, `.Llama32.cpp`, `.Qwen.cpp`, each with every added token matched whole and with text outside ASCII. Qwen 3.8 does not compose accents first (NFC; 8.2). Qwen 4 is held to the ids of the `tiktoken.model` it publishes |
| Throughput measured | Y | Y | Y | Y | `Lib/Profiling/ProfileModel`; against llama.cpp by `../../Profiling/PerformanceComparison.md` and each family's spec |
| Quality measured across the planner's range | -- | partial | partial | partial | Gemma 4 12B has passed the first of G2's three tests to 262,144; the 26B-A4B has none (3.6). Qwen 4: agent tasks at its defaults and recall to 229,376, no cost over BF16. Llama as 3.1's context row |
| Agentic quality profiled across the planner's range: recall at depth, instruction retention, tool-call fidelity, reliable depth | -- | partial | partial | partial | `../../Tools/ContextProfile.md`; what is left per model is `BACKLOG.md`'s |

### 3.5 Applications

Not a model property -- streaming is the display's (`ModelHandle.md` 3.2) -- but held to the same rule: every family's reply
streams in Chat, in Mila Assistant and through the inference server.

### 3.6 Gemma 4 26B-A4B Against The 12B

The two share `GemmaTransformer` and `GemmaModel`, so every row above that the transformer decides holds for
both, and scoring (3.2) lands in both at once. The 26B-A4B is held to the 12B in every respect; the cells where it differs:

| Capability | 12B | 26B-A4B | Anchor |
|---|---|---|---|
| Runs its producer's quantization-aware weights in the trained format | Y | Y | Q4_0 for both (`Gemma.md` §10.4, from Google's GGUF). The 26B's expert bank runs `PerGroupInt4<32>` since `+24` (8.2 G5): at context 8192 on the RTX 5060 Ti, quantized on load from the QAT checkpoint, it plans 1024 rows, footprint exact, and its greedy tokens match HuggingFace |
| Fits the 16 GB card at context 8192, at the 12B's prefill chunk | Y | Y | plans 1024 rows at 8192 once the routed buffers are pooled (8.2 G5, `+24`; measured 2026-09-30, `PerGroupFp4<64>`, footprint exact; Q4_0 is the same bytes). Before it, 256 rows |
| Prefill as a GEMM | Y | Y | at Q4_0, the grouped INT8 prefill (8.2 G5b, `MixtureOfExperts.md` §6); an FP4 bank keeps the Phase 6 kernel |
| Throughput measured, and in the llama.cpp comparison | Y | Y | row `gemma-4-26b-a4b-q4_0`, head to head (8.2 G5b, 2026-09-30): prefill 5,604 / 6,080 / 5,550 tokens a second at 512 / 2K / 8K against llama.cpp's 3,685 / 4,334 / 4,124, generation 129 / 115 against 128 / 113; both 32K cells refused, the deployment 170 MB over the card's free memory |
| Token-for-token agreement with HuggingFace, in the suite | Y | partial | eight greedy tokens at FP4 and at Q4_0 (`GemmaModel.MixtureOfExperts.Load.Cuda.cpp`), which a routing error does not change, and a layer-streamed BF16 hidden-state gate, which it does -- both on Google's quantization-aware checkpoint since 2026-09-30, the non-quantization-aware one retired; the BF16 model fits neither card, so no whole-model BF16 run exists |
| Quality measured across the planner's range | see 3.4 | -- | never measured; the 12B's cost over BF16 has no whole-model reference here (section 9, item 18) |
| Decode replay gated equal to the called path | Y | -- | replay is on for every `GemmaModel` load, the 26B included; `DecodeReplay.Cuda.cpp` covers a dense Gemma and no routed one. Qwen 4's routed network has the gate (`Qwen4.Transformer.Cuda.cpp`) |
| Active parameter bytes shown to the user | n/a | -- | `MemoryStats` carries them and `GemmaModel`'s footprint reports them; neither the plan nor Chat's display does (`MixtureOfExperts.md` §8) |
| Reached through Chat, the inference server and the Python binding | Y | partial | Chat and the inference server run it from the local hub's package; the binding with tool calls is not recorded |

---

## 4. Upstream Capabilities Mila Does Not Yet Have

What the base model can do in its reference implementation, against Mila. Under section 1's hardware rule
each row is in scope unless it cannot fit 16 GB; the last column says whether that has been priced.

| Model | Upstream capability | In Mila | Fits 16 GB | Tracked |
|---|---|---|---|---|
| Gemma 4 12B | Image and audio input, encoder-free: patches and waveforms projected into the decoder, no vision tower | -- the converter skips `embed_vision` and `embed_audio` | not priced; about 52M parameters, 105 MB at BF16 (derived) | Images: BACKLOG, Gemma 4 Complete. Audio: `Vnext.md`, for v0.22.0. `Gemma4Modality.md` |
| Gemma 4 12B, 26B-A4B | Multi-token prediction: a dedicated draft model for speculative decoding | Y, built and measured for both, and in both packages | yes, about 0.53 GB with its head at six bits | `Gemma4Mtp.md` 4.7 |
| Gemma 4 12B | 262144-token context | Y; one of G2's three quality tests passed to 262144 | yes, at Q4_0 | BACKLOG, "Gemma's quality has not been gated across the 262144 tokens" |
| Gemma 4 12B | Quantization-aware 4-bit checkpoint (int4, group 32) | Y, `PerGroupInt4<32>` since `0.21.0-dev+12`; ships as its own package, `gemma-4-12b-it-q4_0` (G6) | yes | `Quantization.md`, Q4_0 |
| Gemma 4 26B-A4B | Vision tower (27 layers, width 1152, about 573M parameters) | -- the converter skips `model.vision_tower.*` | 1.15 GB at BF16, more than the whole context; about 142 MB passing through a layer at a time (derived) | BACKLOG, Gemma 4 Complete; `Gemma/Gemma4Modality.md` 4 |
| Gemma 4 26B-A4B | Mixture of experts | Y, in `Lib/Src`, unpublished | yes, at 8192 and the 12B's chunk, since the routed buffers were pooled (3.6) | BACKLOG, "Announce the Gemma 4 26B-A4B mixture of experts" |
| Gemma 4 26B-A4B | Quantization-aware 4-bit checkpoint (Q4_0, instruct only) | Y, `PerGroupInt4<32>` in the bank since `0.21.0-dev+24`; unpublished | yes, the same bytes as `PerGroupFp4<64>` | `Gemma4MoE.md` Phase 9; 8.2, G5 |
| Qwen 4 35B-A3B | Vision tower (27 layers, width 1152, about 447M parameters) and three-part positions (mrope) | -- the converter skips `model.visual.*` | about 893 MB at BF16, or 61 MB passing through a block at a time, and the picture's working memory (derived) | BACKLOG, Qwen 4; `Qwen4-MoE.md` 2.1 |
| Qwen 3.8 27B | Vision tower, and a multi-token prediction head of one layer | -- both skipped by the converters | not priced | not work: the model is deprecated |
| Qwen 3.8 27B | 262144-token context, 1M by YaRN | the planner allows 262144; quality measured to 16K on wikitext, and the 2.82-bit build's context profile to 74752 | only with KV-cache compression, and not at FP4 | `Vnext.md`, "Qwen's wikitext perplexity gate has only been run to 16K"; BACKLOG KV compression entry; `ContextProfile.md` section 8 |
| Qwen 3.8 | Smaller dense members | -- | yes | `Vnext.md`, "The smaller dense Qwen members were never built" |
| Qwen 4 35B-A3B | Multi-token prediction head, one layer | Y, drafting on CUDA and Metal | yes | `Qwen4-MoE.md` 9, decision 7 |
| Qwen 4 35B-A3B | 1,048,576-token context | the planner allows what fits; nothing above 262,144 tested | 262,144 with Q4_0 experts split and the FP8 cache | `Qwen4-MoE.md` 8 |
| Llama 3.1 / 3.2 | 128K context by Llama 3 RoPE scaling | Y since 8.4 L2; quality past 10240 unmeasured (L3) | 8B: only with KV compression | 8.4 |
| Llama 3.1 | Built-in tools (the `ipython` role, `<|python_tag|>` ... `<|eom_id|>`) | custom JSON tools only (`Llama.ChatProtocol.ixx`, which refuses them) | yes | nowhere |

"Nowhere" is a finding: a capability the base model has that no Mila record names.

---

## 5. Differences The Architecture Decides

The only legitimate entries of **n/a** above, each with its reason:

- **Qwen 3.8 and Qwen 4: no return to any prefix.** Three layers in four carry a recurrent state, a lossy summary of every
  position, which cannot be rolled back to one chosen later. They return to a position they saved.
- **Llama: no drafted decoding.** Meta publishes no draft model and no prediction head for Llama 3.x.
- **Llama: no reasoning channel.** Llama 3.x was not trained with one.
- **Gemma: sliding-window attention and its bounded KV ring.** A property of the architecture; the other
  families' attention is full.
- **Gemma 4 26B-A4B: a mixture of experts.** A model, not a capability the others lack.

A proposed n/a is argued here before the matrix may say it.

---

## 6. What The Survey Shows

*Of the survey at `+7`, what is left:*

- **Llama's tables** are the one capability of 3.1 to 3.3 its two sisters have and it does not: BF16 always, and held twice
  where the checkpoint ties them.
- **Quality validation stops short of what the planner chooses** in every family (3.4). It is the gap a user meets first.
- **Qwen 4 cannot be scored in the library** (3.2), so what its formats cost over BF16 is not measured in Mila at any length. That was
  recorded nowhere until its column was written.
- **One upstream capability is recorded nowhere** (section 4): Llama's built-in tools.

## 7. Keeping It True

- The matrix changes in the same commit as the work that changes a cell.
- **A new capability gets a row with every family's cell filled** -- Y, --, or n/a argued in section 5 --
  in the commit that adds it to the first family. That is the step whose absence produced this document.
- **A new family gets a column with every row filled** before it is announced.
- An upstream capability the base model gains, or one found missing, gets a section 4 row whether or not
  work is planned.

---

## 8. Implementation Plan

The order each family's pass runs in, what each stage depends on, and the gate that ends it. Status is not
kept here: it lives in `BACKLOG.md`, and a stage names the entries it closes by their headings. Section 9
holds the decisions a stage waits on.

### 8.1 Two Constraints Every Pass Obeys

**A published package moves once per family per release.** Several stages change what a package holds --
tensor names, the tables' format, weights the converter used to skip -- and each republish costs a re-export,
a card update and every user's re-fetch. A family's package-changing work is collected and republished
together, at the end of its pass. The rename has a cost in the meantime: once the tree renames a tensor, the
tree refuses the package that carries the old name, so between the rename and the republish a `dev` build
loads only a locally re-exported package (about two minutes with `ExportArtifact`).

**Shared work is written once, in the family that needs it first.** Gemma's log-likelihood is the second
implementation of the window loop and the first with a softcap, so it lifts the host reduction into a helper
the third family calls, rather than making a third copy.

**Every pass audits the family's public API for calls that exist only for internal use.** A test, a
diagnostic, a profiling run or a measurement is not a reason for a `Lib/Src` public member. For each public
member of the family's model, network and config types, and for each setting they add to the shared
deployment request, name the end user who calls it and what goes wrong for them without it. Where the only
callers are tests or tools, the member moves to the consumer: a harness in `Lib/Tests/` or `Tools/` that builds
the network itself. Or it is deleted, when a general mechanism such as `LanguageModel::observe` already
serves it. The same audit checks names: a name must say what it produces in the domain's own term, so that a
reader who knows the domain can tell what it returns without opening its documentation. What the audit finds
is removed in the pass, not recorded for later.

**Every module a stage touches exports one type** (CLAUDE.md, *C++ Module Conventions*). A type other
modules must name is exported from its own file; a type only its own file uses is not exported at all. A
touched file that predates the rule (`Vnext.md`, "Forty-six module files export more than one type") is
brought under it in the same stage, so the backlog of old files drains as the passes reach them. For each
extra type in a touched file, first ask whether other modules need to name it. A type that stops needing to
be exported is often the better fix than a new file.

### 8.2 Gemma 4

Eight stages. G1 to G3 need no architecture change and can start at once; G4 is the one structural change;
G5, G5b and G6 finish the 26B-A4B; G7 is modality, sized by its own two open questions.

**G1 -- Sequence log-likelihood, in the quality harness.** *Closes:* "Gemma cannot score a text, so its
quality cannot be measured". With it go "The Gemma parity script compares two different precisions" and "A
parity script tells the reader to diff against a debug flag that no longer exists", which are the same
validation tooling.

The log-likelihood a model assigns to a given text is a measurement, and no user surface calls it. Apps,
Bindings, Samples and Tools hold no reference to either `scoreTokens` or `withLanguageModelHeadPositions`. So
Gemma gains it where the measurement lives, and Qwen's public copy is taken back in the same stage (8.1's
audit):

- **Off the public surface.** The head width leaves `LanguageModelConfig`, `Deployment::Request` and
  `Deployment::Plan`, and `QwenModel::scoreTokens` is deleted. No model class gains a replacement.
- **At the network layer, renamed.** `LanguageModelNetwork::scoreTokens` becomes `sequenceLogLikelihood`,
  after the type it returns. The head width becomes `withLogLikelihoodWindow` on `QwenConfig` and
  `GemmaConfig`: the positions the output head evaluates per pass during a log-likelihood run. Generation
  never sets it, so at its default of 1 every existing graph and footprint is unchanged.
- **Gemma's implementation.** `GemmaTransformer::sequenceLogLikelihood` runs Qwen's window loop
  (`Qwen.ixx:280`), with the head and final norm built at the window in `onBuilding` and `getRequiredMemory`
  (`Gemma.ixx:552`, `:365`). The dense and routed models share it. The final-logit softcap, which Gemma
  otherwise applies at the sampler, is applied to each row before the log-softmax. The host reduction
  (`accumulateWindowLogProbability`, `Qwen.ixx:892`) moves out of `QwenTransformer` into a shared function
  taking the softcap, 0 meaning none.
- **The harness builds the network itself.** It reads the weights header, builds the network at the
  context under measurement and calls `loadParameters`, as the tiny-model tests already construct
  `GemmaTransformer` directly. It chooses its context explicitly and needs no planner. Because no
  `GemmaModel` is involved, the model's prompt-prefix history cannot go stale behind a log-likelihood run.
  That trap exists only if the method sits on the model.
- **Two touched modules export more than one type, and are split here.** `LanguageModelNetwork.ixx`
  exports `SequenceLogLikelihood` beside the network (`:37`, `:79`); the struct moves to its own
  `SequenceLogLikelihood.ixx`, which also takes the shared host reduction. `LanguageModelConfig.ixx`
  exports `WeightQuantization`, `KvCacheCompression` and `LanguageModelConfig` (`:91`, `:234`, `:251`).
  Both enums are used across the library, not only by that class, so they are two new files whichever way
  the open ruling in `Vnext.md` goes, each carrying its free functions.
- **Cost of the wider window, measured rather than assumed.** At a window above 1, the FP8 tied head leaves
  the decode matvec for the staged prefill path, whose BF16 staging is striped at 256 MiB against a
  1.875 GiB table. The harness's footprint has to show what that reserves.
- *Gate, written before the run:*
  - The tiny routed checkpoint's HuggingFace capture gains HuggingFace's per-position log-likelihood, and
    Mila's total at FP32 matches it within 1e-4. This is the only gate that sees a missing softcap: the
    softcap is monotonic, so argmax is blind to it, and two widths would agree on the same wrong number.
  - Window 1 and window 64 on the 12B at FP4 agree within a relative perplexity difference of 2e-3 (set at
    1e-3; see section 9, item 13).
  - Each position's argmax equals the token greedy generation chose, on the tiny FP32 model; on the 12B the
    agreement is reported, not asserted (section 9, item 13).
  - Footprint agreement stays exact at window 64, and every footprint is unchanged at window 1.
  - Qwen's `DISABLED_QualityGateAcrossContextLengths` reproduces its recorded numbers, bit for bit.
  - *The gate can fail:* with the softcap dropped, the HuggingFace gate must fail.
- *Result, 2026-09-26* (`x64-claude-verify` Release, RTX 5060 Ti pinned by UUID unless stated):
  - HuggingFace gate: Mila's total is within 3.1e-7 to 4.9e-7 of HuggingFace's -72.0917 at windows 1, 3 and 8,
    against 1e-4. Without the softcap it misses by 4.0e-3, so the gate can fail. Argmax against greedy, footprint
    at a widened window and the clamp all pass. The tiny capture's weights regenerated byte-identical.
  - Qwen: `DISABLED_CorpusPerplexity` through the harness reads 2.0167110553096492 nats per token, the baseline
    recorded before the change to all 17 digits, at the same chunk (1024) and positions (16,240).
  - Full suite unpinned, both cards visible: 2015 pass, 0 fail, 4 skipped (three need the 16 GB card and see the
    4070 as device 0; the long-standing Swiglu BF16 backward). ChatRichTextTests 33 pass; Chat answers the
    tools-weather prompt through a real Gemma tool call.
  - **12B, both gates fail as written.** Window 1 against 64 over 16,195 wikitext positions: 7.4960777 against
    7.4950178 nats, a relative perplexity difference of 1.06e-3 against the 1e-3 bound (Qwen measured 2.7e-4).
    Argmax equals the greedy token at 31 of 32 positions; the one miss is 0.75 logits apart. Both are decisions
    for section 9, item 13, and both were then diagnosed (`Gemma.LogLikelihood.Cuda.cpp`, DISABLED diagnostics
    A to D, and `Tools/Converters/Gemma/gemma_4_BF16/head_paths_reference.py`):
  - **The window gap is two roundings in the head, and one is avoidable.** Against logits computed exactly in
    FP64 from `temb.wte` over 64 positions, window 1 (the decode matvec) is identical to the exact logits rounded
    once to BF16 -- mean |error| 0.015564 both -- which is the best a head that writes BF16 logits can do.
    Window 64 (the staged GEMM) is 0.017216, and a model of its one extra step -- each `fp8 * scale` rounded
    to BF16 before the GEMM -- reproduces it to four digits (0.017215). Relative to exact perplexity, window
    1 is -6.4e-4 and window 64 is +4.9e-4: opposite signs, so they differ by ~1.1e-3, the corpus measurement.
    The BF16 logits alone cost ~6e-4, because Gemma's raw logits reach magnitudes where one BF16 step is 0.25
    to 0.5.
  - **The argmax miss is the model's sensitivity to last-bit differences, not a defect in the log-likelihood.**
    A prefill is deterministic -- the same tokens give bit-identical rows, whatever ran before -- but the row at
    a position depends on how many rows the prefill had, and decode is different arithmetic again. On FP4
    weights the first difference is layer 5's global attention (7e-4 relative) and grows to 7.1e-2 by the last
    layer; on FP8 weights, whose prefill keeps BF16 activations, it starts at layer 0's `o_proj` (1.5e-4, the
    BF16 GEMM's row-count-dependent algorithm). HuggingFace at BF16 shows the effect too: the row at position 8
    moves by a mean 0.13 to 0.15 logits between a 9- and a 29-token prefill (eager and sdpa).
  - **Averaged over 63 positions** (a 64-token prefix against the same positions inside 128, relative L2 at layer
    47; `hf_fp8_layer_comparison.py`, diagnostic E), with HuggingFace given the weights Mila's prefill multiplies
    by: Mila FP8 2.1e-2, HuggingFace on those FP8 weights 2.0e-2, on Mila's FP4 weights 2.6e-2, on BF16 2.0e-2 --
    and **Mila FP4 7.0e-2**. The single-position figures read earlier (6.6e-2 for FP8) were noise, and the
    conclusion drawn from them -- that FP8 activations do not amplify -- was wrong. The extra sensitivity is
    Mila's FP4 prefill arithmetic, the W4A8 path, which quantizes activations to FP8 per token and re-expresses
    the FP4 weights in FP8 under one scale per tensor; not the FP4 weights, and not the model.
  - **Parity on identical weights**, the same measurement against HuggingFace rather than against itself: Mila FP8
    is within 5.6e-3 (layer 0) to 2.4e-2 (layer 47) -- the size of HuggingFace's own row-count dependence, a third
    of what FP8 quantization does to HuggingFace. Mila FP4 is 3.5e-2 at layer 0 and 0.44 at layer 47, more than
    FP4 quantization itself moves HuggingFace (0.37).
  - **Mila implements W4A8 exactly; W4A8 is what differs.** Layer 0's four FP4 projections, recomputed in FP64
    from the package's own FP4 bytes and Mila's captured inputs: Mila's output is within 2.5e-5 to 1.1e-4 of
    exact W4A8 as `Fp8ActivationPrefill.md` specifies it, and exact W4A8 is 2.0e-2 to 3.6e-2 from exact W4A16,
    the arithmetic decode uses. Two percent per projection, four projections a layer, 48 layers, is the FP4
    build's sensitivity, its distance from HuggingFace, and most of its prefill-against-decode gap.
  - **Perplexity, the same four segments (4,092 positions), mean nats:** HuggingFace BF16 6.388; FP8 weights:
    HuggingFace 6.523, Mila 6.507. FP4 weights with BF16 activations (HuggingFace) 7.580; W4A8 emulated in
    HuggingFace 7.336; Mila FP4 7.253. The FP8 arms agree. W4A8 scores *better* than W4A16 on the same weights:
    on raw wikitext this instruction-tuned model is confidently wrong, so rounding that flattens its
    distributions raises the probability of the tokens that occur. Raw wikitext therefore cannot judge a
    precision change on this model -- a direct input to section 9, item 10.
  - Consequence for G2: a perplexity measures prefill arithmetic at a given segment length and prefill chunk,
    and the protocol fixes both, as it fixes the window.
  - **The 12B's perplexity on raw wikitext is about 1,800, and that is the model, not the measurement.**
    HuggingFace's own BF16 run on the same 256 token ids reads 2,182: Gemma 4 12B *it* is instruction-tuned, and
    raw wikitext is far from its training format. The tokenizers agree id for id. Every segment must start with
    `<bos>`, which the tokenizer does not add; without it the same run read 24,986. This bears on G2's corpus
    (section 9, item 10).

**G2 -- Quality across the planner's range.** *Closes:* "Gemma's quality above 131072 tokens has never been
measured". *Needs:* G1, and a long-document corpus whose licence is verified at its source (section 9).

- Loss by context length on the RTX 5060 Ti, 8K to 262144, first on the published FP4 package (the result
  below) and then, as the gate's run, on the Q4_0 package built from Google's QAT weights (section 9, item 14).
  The result decides `ModelHandle.md` 10.3 -- Chat's 131072 cap is deleted, or the ceiling comes down to the
  last band the gate passes. The card holds all of it: the planner chooses 262144 for the published FP4
  package on the RTX 5060 Ti (`GemmaModel.from_store`, `auto`, 2026-09-26).
- *Corpus* (section 9, item 10): the PG-19 test split, whose longest books fill one 262144-token window on
  their own. `Data/Datasets/PG19/README.md` records the source and how to fetch it.
- *The text goes inside a model turn.* Gemma 4 *it* predicts running text only in its own format. On the same
  32,000 characters of a PG-19 book (diagnostic H, `DISABLED_BookFormat`, RTX 4070): 9.26 nats per token as
  bare text after `<bos>`, 9.61 with Gutenberg's 70-column wraps joined into paragraphs, and **3.79** with the
  joined text as the model's reply to "Continue this book." (0.88 nats per character, against 2.23). A first
  G2 run on bare text read 9.2 to 10.7 nats per token and gained nothing from context through 131072, so it
  measured nothing and was stopped. This is also why raw wikitext reads about 1,800 (G1 result).
- *Protocol.* One network built at 262144, window 64, prefill chunk as the library's rule chooses it. Each
  book that fills the window -- at least two, taken in the test split's order -- is `<bos>`, a user turn "Continue this book.", the model
  primer with thinking off, then the book with its wraps joined -- 262144 tokens in all, scored at prefixes of
  8192, 16384, ... 262144. The prompt is scored alone and taken off, so every figure covers the book's tokens
  only. A book takes 45 minutes. Scoring is causal and every prefix is a whole number of prefill chunks, so the positions a shorter prefix scores come
  out the same in the longer one, and the prefix of 2L less the prefix of L is the book's log-likelihood over
  positions L to 2L given everything before them. The top band, 131072 to 262144, is the question itself.
  The cumulative perplexity at each prefix is `Qwen3.8.md` §8's measurement -- one segment of that length,
  its ratio against the shortest -- and is reported beside the bands. Window 64 takes the FP8 head's staged
  path, a bias of about 1e-3 in perplexity (G1), identical at every length, so it cancels in every ratio;
  window 1 would add about 20 minutes a book in the head alone.
- *Gate, written before the run (section 9, item 15).* The first gate -- the band 131072 to 262144 within 1.05
  times the band below -- failed on book 30312 (1.67) for a reason it was not written to catch: the FP4 loss
  rises from 16K, not past 131072. It is replaced by three tests, on at least two books, every band and every
  book reported; the ratio of each band to the one below stays in the report and decides nothing.
  1. *The whole book predicts no worse than the sliding window alone,* in every band from 8K to 262144. Each
     band is scored twice on the same target tokens: with the whole book before it, as the protocol does, and
     fresh -- `<bos>`, the same turn and primer, then only the 1024 tokens before the band (Gemma's sliding
     window) as unscored context. The first must not exceed the second. This asks whether the global layers
     use the long context or damage it, which is the published FP4 package's failure (diagnostic I: 4.1 to 4.8
     with the book before it, 3.7 to 3.8 fresh), and it needs no reference build at any length. It assumes
     BF16 itself gains from context past 32K, which is unmeasured; a band that fails for a reason other than
     quantization still marks where the model stops using its context, which is where the cap belongs.
  2. *Cost over BF16 at most 0.05 nats per token in every band to 32K,* against HuggingFace on the BF16
     checkpoint (`hf_long_context_loss.py`), the only lengths where BF16 runs on this machine. QAT at Q4_0
     measured +0.03 there in HuggingFace. The margin covers Mila's own offset against HuggingFace, 0.04 over
     the first 8K on FP4, where the prefill rounds activations to FP8; the Q4_0 prefill keeps them at BF16.
  3. *Mila agrees with llama.cpp on Google's GGUF at every band to 262144* (`llama_cpp_long_context_loss.py`):
     no band past 32K differs by more than the largest difference over 0 to 32K plus 0.02 nats per token. The
     Q4_0 weights are identical (8.2, G2 result), the tied table is not (FP8 against Q6_K), and llama.cpp runs
     8-bit activations, so the two need not agree exactly; a difference that grows with length is Mila's own
     long-context arithmetic, which nothing independent has checked past 32K.
  All three pass on every book to 262144 and Chat's cap is deleted; otherwise the ceiling is the last band
  where all three pass.
- The QAT measurement (now answered, and the build made: `Quantization.md`, "Q4_0") uses the same corpus. Its metric is not perplexity: G1 showed raw-text
  perplexity cannot rank precisions on this model, since extra rounding scored better. It was planned as the KL
  divergence of each 4-bit build's next-token distribution from BF16's; it was answered by the per-token loss
  over BF16 on the same tokens (+0.03 against +0.69), a gap no choice of metric reverses.
- *Result so far, 2026-09-26* (`x64-claude-verify` Release, published FP4 weights; G2 on the RTX 5060 Ti and the
  diagnostics on the RTX 4070, each pinned by UUID; `Gemma.LogLikelihood.Cuda.cpp`, diagnostics H to J):
  - **Loss rises with context, from about 16K, and keeps rising through 262144.** Mean nats per book token by band,
    window 64, chunk 1024:

    | Book | 0-8K | 8K-16K | 16K-32K | 32K-64K | 64K-128K | 128K-256K |
    |---|---|---|---|---|---|---|
    | 30312 | 3.787 | 3.816 | 4.111 | 4.448 | 4.790 | 5.306 |
    | 3608 | 3.794 | 3.670 | 3.650 | 3.834 | 4.178 | -- |

    Book 30312's top band is 1.67 times the perplexity of the band below it, against the 1.05 bound, but the rise is
    not a failure that starts past 131072: perplexity roughly doubles from 8K to 128K before the top band adds to
    it. Book 3608 is flat to 32K and then rises the same way. Book 30312 took 2,694 s. Book 3608's 262144 prefix ran
    out of device memory at 71 minutes -- the 5060 Ti then showed 15 GB held with only `devenv.exe` listed on it, so
    another process shared the card; 262144 fits with little room to spare. The third book did not run.
  - **The text does not get harder** (diagnostic I, `DISABLED_LossAlongTheBook`). Book 30312's 8K stretches starting
    at 0, 8K, 16K, 32K, 64K and 96K, each alone in a fresh turn, read 3.784, 3.678, 3.788, 3.738, 3.739 and 3.766.
    The same text read with the book before it reads 4.1 to 4.8. **The model predicts the book worse with 64K of it
    in context than with none**, which a model using its context correctly does not do.
  - **One long reply is not the cause** (diagnostic I). The book's first 64K as four 16K model turns, each after a
    user "Continue.", read 3.793, 4.032, 4.163 and 4.314 -- a little below the single turn's rise, and still rising.
  - **The prefill attention kernel is not the cause** (diagnostic J, `DISABLED_DecodeAgainstPrefillAlongTheBook`).
    The same 257 targets scored by decode, one token at a time, and by prefix differences, at window 1: after
    4096 tokens decode 3.883 and prefill 3.925; after 32768, 3.904 and 3.933. The two paths agree to the same small
    margin at both depths (the W4A8 prefill's known gap, G1), so whatever grows with length is something they share:
    the weights, the RoPE tables, the KV cache, or the model itself.
  - **HuggingFace rises the same way: the rise is not Mila's.** `hf_long_context_loss.py` (beside the G1 script)
    scores the first 32768 tokens of book 30312's turn in HuggingFace, on the FP4 weights rebuilt as Mila quantizes
    them, in 1024-token chunks through its KV cache; its prompt tokenizes id for id as Mila's. By 8K band:
    3.830, 3.812, 4.024, 4.173 -- 4.099 over 16K-32K, where Mila reads 4.111, and 3.812 against Mila's 3.816 over
    8K-16K. Mila's lower 3.787 over the first 8K is its W4A8 prefill against HuggingFace's W4A16, the direction G1
    measured. On the FP4 weights, Gemma 4 12B *it* predicts a book worse the more of it it has read, in both
    implementations.
  - **BF16 does not rise: the FP4 weights cost the long context.** The same HuggingFace run on the BF16 checkpoint,
    by 8K band: 3.641, 3.339, 3.433, 3.487. The model gains from context after the first 8K and stays below that
    level through 32K. FP4 minus BF16, band by band: +0.19, +0.47, +0.59, +0.69 nats per token -- the cost of the
    FP4 weights grows with context, to about twice BF16's perplexity over 24K-32K. One book, one 32K window. This
    is a finding about the published FP4 package, not about Chat's 131072 cap, and it bears on the QAT
    measurement: a quantization-aware checkpoint is exactly what might keep what FP4 loses here.
  - **The attention projections carry the loss.** The same run with FP4 on one sublayer and BF16 on the other,
    the tied table at FP8 in both, as cost over BF16 by band: attention alone +0.11, +0.33, +0.43, +0.47;
    feed-forward alone +0.08, +0.10, +0.11, +0.13. The feed-forward cost is the flat price of 4-bit weights; the
    attention cost grows with context, and the two add to within 0.1 of the whole FP4 build's. An FP4 build whose
    attention projections stay FP8 is the candidate this points at -- measured next, not assumed. The published
    sensitivity analysis of FP4 by component (Cim, Topcu and Kandemir, arXiv 2603.08747, on Qwen2.5) ranks the
    feed-forward projections most sensitive and attention "substantially less", with no context-length axis. Over
    the first 8K the two here are close (+0.08 and +0.11); the ranking inverts only with length. A sensitivity
    ranking measured at short context calls attention safe, which is wrong for the lengths agentic use runs at.
  - **Attention is more sensitive, not worse quantized.** Relative weight error by projection over every sixth
    layer, sliding and global: Mila's FP4 (128-element groups) 0.110 to 0.116 on q, k, v and o, and 0.110 to 0.112
    on gate, up and down; NVFP4 (16-element groups, E4M3 block scales) 0.094 to 0.095 everywhere; Q4_0 (32, the
    format Google's QAT targets) 0.088 to 0.096; FP8 per row 0.026. Gemma's weights carry no outlier structure that
    coarse groups trip over, so NVFP4 cuts the error by only about 15%. The same error costs attention more as the
    context grows. Whether NVFP4 moves the curve at all, and whether FP8 attention restores it, are both queued.
  - **Google's quantization-aware weights keep the long context at 4 bits.** `google/gemma-4-12B-it-qat-q4_0-unquantized`
    (Apache 2.0, BF16 weights trained for Q4_0), the same book, tokens and harness. As stored: 3.649,
    3.342, 3.458, 3.532 -- within 0.05 of the original BF16 in every band. Rounded to Q4_0 (32-element groups,
    FP16 scale; tied table at FP8 as in the package): 3.653, 3.324, 3.463, 3.518 -- within 0.03 of BF16 through
    32K, where Mila's FP4 of the original weights is 0.69 behind. The loss is not inherent to 4-bit weights; it is
    what rounding costs weights that were not trained to be rounded. This is most of the QAT
    question answered in advance of its KL measurement, and in QAT's favour. The QAT weights rounded to Mila's
    FP4 instead: 3.731, 3.484, 3.632, 3.729 -- +0.09 rising to +0.24 over BF16, a third of the original weights'
    +0.69 at 32K, and still rising with context. QAT fitted the weights to Q4_0's grid, evenly spaced integers in
    32-element groups; E2M1 levels in 128-element groups discard part of that fit.
  - **The QAT weights are not on the Q4_0 grid, and no E2M1 format can hold that grid.** Rounding the
    stored QAT weights to Q4_0 moves them by 0.051 relative (layers 0, 5, 23 and 47, every projection): the
    checkpoint holds the weights before rounding. Google's own GGUF is exactly that rounding -- see the next
    result. E2M1's magnitudes, {0, 0.5, 1, 1.5, 2, 3, 4, 6} times a scale, miss at least two of Q4_0's
    integer steps at any scale. What a converter can still do is choose each group's scale by squared error
    rather than by absmax: relative weight error 0.110 for Mila's FP4 today, 0.095 with best scales at 128, 0.079
    at 32, and 0.078 for NVFP4 with best E4M3 block scales (0.098 at absmax). Whether that moves the curve is
    queued: the QAT weights as NVFP4 with best scales.
  - **Google's Q4_0 GGUF is the reference Q4_0 rounding of Google's BF16 QAT checkpoint, bit for bit**
    (2026-09-27, header and values read from `gemma-4-12b-it-qat-q4_0.gguf` and
    `gemma-4-12B-it-qat-q4_0-unquantized`). Every code and every FP16 scale bit of all 328 Q4_0 tensors
    (10,899,947,520 codes, 340,623,360 scales) equals `quantize_row_q4_0_ref` applied to the BF16 weights, with
    no exception: d = the group's signed extreme over -8, code `min(15, trunc(fl(x * fl(1/d)) + 8.5))`, FP16
    scale. Dividing by d, or fusing the multiply-add, also reproduces every code on these weights -- they sit away
    from the rounding boundaries -- so the rule as written is kept (`Quantization.md`, Q4_0). The GGUF holds 328 Q4_0 tensors (every projection; no `attn_v` on the
    8 global layers, K=V), the tied embedding at **Q6_K** -- the file's own choice, not a trained format -- and
    338 FP32 tensors, whose norms and `layer_output_scale` (HF `layer_scalar`) equal the checkpoint's exactly, with
    no 1 added. No row is permuted: shapes are [out, in] with 32-element groups along the input, as in HF.
    `rope_freqs` is p-RoPE written out (64 of 256 pairs at 1, the rest 1e30). The GGUF carries no image or audio
    weights; the BF16 checkpoint carries both. So the BF16 checkpoint rounded by the reference rule gives the
    GGUF's weights exactly, with the embedding from BF16 rather than from Q6_K, and the GGUF is its bit-exact
    oracle.
  - **Mila's Q4_0 build equals the GGUF, bit for bit** (2026-09-27, `0.21.0-dev+11` tree plus the Q4_0 work). The
    BF16 QAT checkpoint through the existing converter (`gemma4_12b_it_qat_bf16.bin`, 578 tensors) and
    `ExportArtifact --quantization q4_0` (6.65 GiB: 5.08 GiB of codes, 0.63 GiB of FP16 scales, 0.94 GiB FP8
    embedding): all 328 Q4_0 tensors equal the GGUF in every code and every scale bit
    (`q4_0_package_gate.py`, 27 s). The gate was checked against a planted one-code and one-scale-bit change, which
    it reports by tensor and row range. The checkpoint names its vision stack `model.vision_embedder.`, which the
    original 12B checkpoint does not use.
  - **Gate 1 passes in Mila on the Q4_0 build, both books, every band to 262144** (2026-09-28,
    `DISABLED_QualityAcrossContextLengths_Q4_0`, RTX 5060 Ti, prefill activations INT8 per 32-element block --
    `Quantization.md`, Q4_0 decision 4 -- LF text, chunk 512, 45 minutes). Nats per book token, whole book / window
    only, bands 0-8K, 8-16K, 16-32K, 32-64K, 64-128K, 128-256K: book 30312 3.476/3.623, 3.261/3.589, 3.313/3.568,
    3.373/3.596, 3.295/3.544, 3.248/3.411; book 3608 3.433/3.561, 3.124/3.386, 2.858/3.182, 2.906/3.221, 2.967/3.289,
    2.995/3.179; pooled 3.455, 3.192, 3.085, 3.139, 3.131, 3.122. The whole book reads better than its window in every
    band, and the pooled curve is level from 16K to 262144, where the FP4 package's rose by 1.5 nats. Gates 2 (HF BF16
    to 32K) and 3 (llama.cpp to 262144) are still to run on this text.
  - **FP8 attention restores it.** The original weights with attention at FP8 per row and the feed-forward at FP4:
    3.683, 3.417, 3.513, 3.595 -- +0.04, +0.08, +0.08, +0.11 over BF16, against +0.19 rising to +0.69 for the
    all-FP4 build, and no worse than the feed-forward-alone arm. The cost is bytes: the attention projections are
    2.41 billion of the body's 10.90 billion weights, so the body grows from 5.39 GiB at 4.25 bits to 6.44 GiB,
    about 1.05 GiB more on the device.
  - **NVFP4 on the original weights barely moves the curve.** 3.898, 3.750, 3.965, 4.063 -- +0.26, +0.41, +0.53,
    +0.58 over BF16, against Mila's FP4 at +0.19, +0.47, +0.59, +0.69: worse over the first 8K, a little better
    beyond it. The emulation rounds each block's E4M3 scale to nearest, which on Gaussian test weights shrinks the
    largest element of 14% of blocks by more than 3%; a variant rounding the scale up, so that nothing clips, is
    queued to tell the format from the emulation.
  - **QAT weights as NVFP4 with best block scales: flatter, not better.** 3.811, 3.511, 3.612, 3.691 -- +0.17, +0.17,
    +0.18, +0.20 over BF16, against the same weights in Mila's FP4 at +0.09, +0.15, +0.20, +0.24. The cost barely
    grows with context, but it starts higher; both NVFP4 arms are worse than 128-element FP4 over the first 8K, which
    the weight error does not predict and is unexplained.
  - **The early-context penalty was the emulation's clipping; NVFP4 still does not fix the long context.** With each
    block scale rounded up to the next E4M3 value, so that no block's largest element exceeds 6 times its scale:
    3.787, 3.714, 3.977, 4.153 -- +0.15, +0.38, +0.54, +0.67 over BF16. Slightly better than Mila's FP4 early, the
    same by 32K. (The first attempt returned NaN: a scale a hair above 448 rounded up into E4M3's NaN code.)
  - **llama.cpp, as users run it.** `llama_cpp_long_context_loss.py` drives llama.cpp b11216's `llama.dll` through
    its C API: `llama-perplexity` cannot run this protocol (it tokenizes without parsing control tokens, scores only
    the second half of each window and overwrites each window's first token with `<bos>`). Same 17 prompt ids as
    Mila and HuggingFace; largest logit exactly 30, so the softcap is applied. LM Studio's
    `lmstudio-community/gemma-4-12B-it-Q4_K_M` (original weights, 6.87 GiB against Mila's 6.33 GiB FP4 package):
    3.789, 3.620, 3.729, 3.796 -- +0.15, +0.28, +0.30, +0.31 over HuggingFace's BF16. At about the same size, the
    format LM Studio users get by default keeps more than half of what Mila's FP4 loses at 32K. llama.cpp's own
    arithmetic (8-bit activations in its quantized GEMMs, FP16 KV cache) puts a small offset on any comparison
    across implementations.
  - **Google's QAT GGUF in llama.cpp matches BF16, and confirms the emulation.** `google/gemma-4-12B-it-qat-q4_0-gguf`:
    3.647, 3.321, 3.462, 3.511 -- +0.01, -0.02, +0.03, +0.02 over BF16, and within 0.007 of the HuggingFace
    emulation of QAT at Q4_0 in every band. Google's own file in llama.cpp's own kernels agrees with the
    emulation, so the emulated rows above stand, and the cross-implementation offset is negligible here. This is
    what a llama.cpp or LM Studio user of Gemma 4 QAT has today: BF16's long-context quality at 4.5 bits.
  - **The training wins, not the format.** The original weights rounded to Q4_0: 3.943, 3.798, 3.995, 4.134 --
    +0.30, +0.46, +0.56, +0.65 over BF16, the same rise as Mila's FP4 and worse over the first 8K. Q4_0 on the QAT
    weights costs +0.03. A Q4_0 policy in Mila pays only together with Google's QAT checkpoint; the checkpoint is
    what carries the long context.
  - **On QAT weights, FP8 attention adds nothing.** QAT weights with attention at FP8 and the feed-forward at Q4_0:
    3.641, 3.342, 3.462, 3.525 -- +0.00, +0.00, +0.03, +0.04 over BF16, the same as all-Q4_0 (+0.01, -0.02, +0.03,
    +0.03). The training already protects attention, so a QAT package is all Q4_0: one format, and none of the
    1.05 GiB that FP8 attention costs.
  - **Query and key carry most of the attention loss, not all of it.** The original weights at FP4 with q_proj and
    k_proj at FP8: 3.689, 3.502, 3.651, 3.751 -- +0.05, +0.16, +0.22, +0.26 over BF16, against +0.69 for all-FP4
    and +0.11 for all attention at FP8. Query and key (1.21 billion weights; +0.53 GiB at FP8) recover about 60% of
    the loss; value and output (1.20 billion; the other +0.52 GiB) hold most of the rest, and it still grows with
    context. On the global layers k_proj also makes V. arXiv 2607.08734 ("The Illusion of Equivalency") reports
    query and key as the most quantization-sensitive projections; this agrees, and adds that the effect scales
    with context.
  - **Query and key alone reproduce most of it.** FP4 on q_proj and k_proj only, everything else BF16 (tied table
    at FP8): 3.790, 3.613, 3.795, 3.864 -- +0.15, +0.27, +0.36, +0.38 over BF16, against +0.47 at 32K for FP4 on
    all of attention. Eleven percent of the body's weights produce about 80% of attention's long-context cost, and
    it grows with context the same way: rounding error in queries and keys perturbs every attention score, and the
    more keys there are, the more of them a perturbed score lets through.

**G3 -- One protocol.** *Closes:* "Chat renders Gemma's prompt itself", "Gemma loses its own reasoning between
tool calls in a turn", "A malformed Gemma tool call parses as a call with no arguments", and "`gemma_protocol.py`
is dead". Independent of every other stage.

- The template first: `Gemma::formatPrompt` gains thinking on, proven byte-identical to Chat's output on
  recorded fixtures before Chat calls it (the `+34` fold's recipe). The two behaviour fixes then land on the
  single template, each with a fixture that fails before it: `extractAnswer` strips prior turns' reasoning
  and keeps the current turn's; `parseArguments` refuses a partial parse and the call is returned as prose,
  as Qwen's bridge does.
- *Gate:* the Gemma protocol suite, MIS's suite, and the live Chat tool-call recipe
  (`--system-prompt tools-weather`).

**G4 -- The feed-forward sublayer becomes a type.** *Closed:* "Gemma's feed-forward is wired inline in its
block, and its tensor names change the day it becomes a component" -- **done 2026-09-30**, first change at
`0.21.0-dev+22`, second at `+23`. *Needed:* nothing; it had to land before G5 and before any Gemma package is
published or republished, since it renames tensors.

Before G4, `GemmaBlock` and `GemmaTransformer` carried two positional flags, `kDelegatedFeedForward` and
`kMixtureOfExperts`, where one without the other existed only to be rejected by a `static_assert` and the model
always set both equal. The footprint path re-implemented the dense/routed dispatch and re-spelled the
transformer type instead of going through `dispatchChassis`, and a routed FP8 request instantiated a whole
routed FP8 transformer only for `CudaMoeOp`'s constructor to refuse it at runtime. Two changes, each committed
before the next (section 9, item 7):

- **First change, no tensor renamed.** The flags become one template argument, `GemmaFeedForward { Dense,
  Routed }` (`Gemma.FeedForward.ixx`). `getDeploymentFootprint` routes through `dispatchChassis`, which asks
  `expertBankImplements` (`MixtureOfExperts.ixx`) before instantiating a routed network and refuses FP8 and
  Q4_0 with a named reason; the dispatcher's `kHasQ4_0` goes, since the predicate covers it. `GemmaBlock`'s
  `TWeightQuant` / `TKvPolicy` take their full names. The block workspace lists its slots once, in
  `GemmaBlockWorkspace::slots()`, which the allocation, the stored bytes and `requiredBytes( config, B, chunk,
  granularity )` all walk, so `GemmaBlockWorkspaceWidths` is gone and the file exports one type. The
  delegated-dense equivalence test is retired with the combination it compared.
- **Second change, the rename.** Each `GemmaFeedForward` value maps through `GemmaFeedForwardTraits` to
  `GemmaDenseFeedForward` or `GemmaRoutedFeedForward`, each a `CompositeComponent` named `ffn` owning its norms,
  children, build and footprint; the inline FFN goes (`Gemma4MoE.md` Phase 2b), with the names of section 9
  item 7. The traits and the two sublayer types are three files. The feed-forward slots stay in the block
  workspace's one table and each sublayer takes them through `installSharedWorkspace`, so the workspace became
  its own module (`Dnn.Components.GemmaBlockWorkspace`) rather than a partition of the block's. Every Gemma
  weights file and fixture was reconverted once: the 12B's BF16, QAT BF16, FP4 and Q4_0 files, the 26B's BF16
  and six-layer files, and the tiny routed fixture from its saved HuggingFace checkpoint.
  *Result, 2026-09-30:* the 12B's Q4_0 export still equals Google's GGUF in all 328 tensors, every code and
  scale bit; 12B token parity, the 26B layer-streamed BF16 gate and its FP4 greedy tokens unchanged; full suite
  2082 pass on the RTX 5060 Ti and 2078 on the RTX 4070, none failing.
- Separate transformer types for the routed model were considered and rejected: attention and the whole
  transformer are identical between the two, so every fix would land twice. Qwen splits its block types
  because its two token mixers coexist in one model; Gemma's dense and routed layers share the mixer.
- *Gate, both changes:* 12B token parity (`GemmaModel.Parity.Cuda.cpp`); footprint drift gates unchanged; the
  tiny routed wiring gate (`Gemma.MixtureOfExperts.Cuda.cpp`) including its forced-failure negative, re-run
  against the new type; the 26B layer-streamed BF16 gate and FP4 greedy tokens
  `818 5279 529 7001 563 5213 50429 84750`; full suite. The first change adds the routed FP8/Q4_0 refusal test.
  `Gemma4MoE.md` Phase 8 decision 4 and `Gemma.md` §7 are amended with the second.

**G5 -- The 26B-A4B on the reference card, in its trained format.** *Closes:* "The Gemma 4 26B-A4B reaches 8192
tokens on a 16 GB card only by prefilling 256 at a time, and cannot load the Q4_0 weights Google trained",
the 3.6 fit and trained-format cells. *Needs:* G4.

- Pool the routed buffers inside `GemmaRoutedFeedForward`: one gated scratch and pooled outputs across layers,
  as every other activation slot is pooled through the block workspace. The scratch stays FP32. The
  unpooled special case in `GemmaBlock::getRequiredMemory` (`Gemma.Block.ixx:495`) becomes local to the
  sublayer, then goes.
  *Result, 2026-09-30 (`+24`):* six routed-only slots join `GemmaBlockWorkspace::slots()` -- the router's norm
  output, logits, combine weights and INT32 indices, the bank's output and its FP32 gated scratch -- so the
  table now holds three tensor types, each slot bound to its member by `slot<>()`. The gated scratch moved from
  `CudaMoeOp` into `MixtureOfExperts`, which passes it to either operation's `forward`; `Router` and
  `MixtureOfExperts` take their slots through `installSharedOutputs`, as `GatedMLP` does; the unpooled special
  case is gone. At context 8192 on the RTX 5060 Ti, `PerGroupFp4<64>` plans 1024 rows (was 256), footprint
  exact, greedy tokens `818 5279 529 7001 563 5213 50429 84750` unchanged. A new test holds that no routed
  sublayer owns activation bytes after build, which predicted-equals-built cannot see.
  *Result, Q4_0 bank, 2026-09-30 (`+24`):* every item of `Gemma4MoE.md` Phase 9's gate passes, its forced failures
  included: the bank equals the codec and the BF16 bank bit for bit; the export from Google's unquantized QAT
  checkpoint equals `gemma-4-26B_q4_0-it.gguf` in all 265 Q4_0 tensors; at 8192 the Q4_0 model plans 1024 rows,
  footprint exact, and its greedy tokens are HuggingFace's. It needed one change outside the bank: `Linear`'s Q4_0
  prefill takes a 64-deep K tile for the dense branch's 2112-wide `fc_down`.
- The Q4_0 expert bank (`Gemma4MoE.md` Phase 9, `MixtureOfExperts.md` §7.7): `PerGroupInt4<32>` in the bank,
  the routed dispatch admitting `q4_0`, and the model exported from Google's unquantized QAT checkpoint. The
  kernels here are for correctness; their speed is G5b.
- *Gate:* at context 8192 the plan's prefill chunk matches the 12B's, at Q4_0 and `PerGroupFp4<64>`; Gate A
  exact; greedy tokens unchanged; Phase 9's gate, including every Q4_0 tensor equal in code and scale bits to
  Google's GGUF.

**G5b -- The 26B-A4B's kernels at parity.** *Closes:* "The Gemma 4 26B-A4B prefills over a hundred times slower
than llama.cpp on the same card", the 3.6 prefill and throughput cells. *Needs:* G5.

- Measured first, 2026-09-29, before G4 and G5 (`Gemma4MoE.md`, Rates Baseline): at `PerGroupFp4<64>` Mila
  prefills 23 tokens a second and generates 11, where llama.cpp on Google's GGUF prefills about 3,600 and
  generates 127. The two expert kernels are 91% of a decode step and all of a prefill. The expert floor is
  about 1.8 ms per token (0.80 GB of active expert bytes at 448 GB/s, `MixtureOfExperts.md` §8), but Mila's
  step outside the bank is already 7.8 ms against llama.cpp's whole 7.9, so the bank alone does not close it.
  Still to join: the rate harness (`GemmaModel.Rates.Cuda.cpp`).
  *Re-baselined at Q4_0, 2026-09-30:* 31 tokens a second prefilling and 12.55 generating, the bank still 91% of
  a decode step; llama.cpp's best batch is 1024, not its default, and an 8-bit cache is its slower setting.
- Then the kernels, all Mila's own (`MixtureOfExperts.md` §7.7): the grouped INT8 prefill, the Q4_0 gather
  decode, the router, and the dense and attention decode path measured against llama.cpp's. Admitted by the
  parity bar, not by the measurement (section 9, item 9).
  *Result, decode, 2026-09-30:* the gather decode and a warp-per-row router take generation from 12.55 to 128.8
  tokens a second against llama.cpp's 126 at depth 0, the step 7.75 ms against a floor near 5.6; the dense and
  attention matvecs, 2.45 ms, needed nothing. Gate items for decode pass (`Gemma4MoE.md`, "G5b decode result").
  *Result, prefill, 2026-09-30:* the grouped INT8 prefill, with the combine run through the dead gated buffer a
  quarter-chunk at a time rather than in 92 MB more (measured at 13% of a 2K prefill, and kept). The script's row,
  head to head: prefill 5,604 / 6,080 / 5,550 tokens a second at 512 / 2K / 8K against llama.cpp's 3,685 / 4,334
  / 4,124; generation 129 / 115 against 128 / 113 at depth 0 / 8K. Every gate item passes (`Gemma4MoE.md`, "G5b
  prefill result"). Both 32K cells are refused: the deployment is 170 MB over the card's free memory there, as the
  FP4 build was, and llama.cpp fits it -- captured, not triaged.
- *Gate:* grouped prefill equal to the Phase 6 kernel within the INT8 path's own tolerance, decode bit-identical
  between prefill-built and one-token banks as Phase 7 gated; token parity unchanged; the comparison row
  reproduced by the one script. Rates are reported, not gated: the comparison is a quality signal, not a race.

**G6 -- Publish.** *Closes:* "Announce the Gemma 4 26B-A4B mixture of experts". *Needs:* G4, G5, G5b, and G1's
harness for the card's quality line.

- The rest of `Gemma.md` §10.7's bar: quality across the planner's range by the method section 9
  item 18 settles; decode replay equal to the called path on a routed network; active parameter bytes in the plan
  and Chat's display; the model run through Chat, the inference server and the Python binding, tool calls
  included; then the package, its card and the capability row.
- The 26B-A4B is a first publish, so it is not held for the 12B. Neither is the 12B's Q4_0 build, since
  2026-10-20: it changes the variant and the base model, so it is a new model, `gemma-4-12b-it-q4_0`, and
  the FP4 package is superseded rather than republished (`ModelDistribution.md`, *A model replaced by
  another*). It ships when its own gates pass; G7's image embedder
  comes later as a revision of its repository.

**G7 -- Image input.** *Closes:* "Two questions decide the size of Gemma's image path" and "Gemma 4 12B can read
images, and Mila drops the weights it reads them with". Audio left G7 for v0.22.0 on 2026-12-28.

- The two questions are reading, not building, and they decided what the 12B's one republish would carry, so
  they were answered early -- before G4 lands. Since 2026-10-20 the embedders are a revision of the Q4_0 12B's
  own repository (G6). The build follows its BACKLOG entry, which is committed to v0.21.0, in every
  application (`Gemma4Modality.md` 5.7).
- **Answered 2026-10-04** (`Gemma4Modality.md` section 1): image soft tokens take ordinary positions, and they
  attend bidirectionally within their run. The second is a mask change in every prefill attention path, and
  it is the size of the work; the embedders are about 52M parameters, and the 12B's audio is one projection,
  not an encoder.

**Recommended order:** G1, then the G7 questions, then G2 with the QAT measurement, G3, G4, G5, G5b, G6, and the G7
build last. G5b's first step, the baseline measurement, needs no code and can run before G4. G1 is already next; the G7 questions are cheap and decide the republish; G2 is correctness and
is only machine time once the corpus is chosen. G3 can move anywhere, since nothing depends on it.

**Deferred, and why.** CUTLASS's SM120 grouped GEMM and the `120f` architecture target serve block-scaled FP4,
which this model does not run: its experts are Q4_0 and its grouped prefill is Mila's own INT8 kernel (G5b). The
CUTLASS path also needs NVFP4 activations, which `Gemma4MoE.md` keeps off this model. The grouped prefill itself
is no longer deferred: it was, as performance work with no parity cell, until the 26B-A4B was held to the 12B in
every respect (2026-09-29), and the 12B's prefill rate is a cell. Codebook weights and KV-cache compression stay
as section 9 item 1 records.

**Gemma's tokenizer departed from HuggingFace's on agentic text, 2026-10-20.** On 2026-10-19 both Gemma models
failed the Hermes short set through MIS (26B-A4B 2 of 8, 12B FP4 1 of 8) where llama.cpp b11216 passed 8 of 8 on
Google's GGUF, the replies' tool-call strings malformed. The render was byte-identical to llama.cpp's; the token ids
were not: the t01 prompt was 1,414 tokens in Mila and 1,096 in HuggingFace's `tokenizer.json` and llama.cpp alike.
`<|"|>`, the tool-call string delimiter, was not among the special tokens `loadGemma` matched whole (11 of
HuggingFace's 24), and the SentencePiece pre-tokenization split before every metaspace mark, so a run of spaces --
code's indentation -- never merged. Since the first Gemma 4 work; the tokenizer's test was one single-spaced
sentence. Fixed: `loadGemma` names all 24, the segment between special tokens is BPE'd whole as HuggingFace does,
merging through a priority queue (a 74,700-character segment in 0.02 s), and
`BpeTokenizer.Gemma.cpp` holds the ids to HuggingFace's on agentic text, each half mutation-checked. Qwen and Llama
matched HuggingFace on the same kind of text the same day, as far as that text went: it was ASCII. Measured later
that day, both match on every ASCII piece of the Qwen calibration corpus and differ on two thirds of the pieces
holding any non-ASCII text (below), and both loaders matched few of their checkpoint's added tokens whole --
Llama 7 of 256, Qwen 9 of 33 -- Gemma's defect again. The loaders now register every added token, and the suite
holds both on ASCII agentic text and on every added token. Ruled out on the way: the FP8 cache, the softcap, the
sampler.

*Text outside ASCII, exact since 2026-12-27.* `\p{L}`, `\p{N}` and `\p{M}` compile in no standard `std::regex`, so until then
every build split text by an ASCII approximation: of the 368 pieces of the Qwen calibration corpus holding non-ASCII text, 247
differed from HuggingFace's ids for Llama and 243 for Qwen. `BpePreTokenizer` now scans each family's pattern itself, over the
Unicode 16 classes in `UnicodeClass.cpp`, which were compared with HuggingFace's regex at every code point. On the corpus as it
is now, 1,288 pieces of 2,000 characters, 397 of them with non-ASCII text, and on 20,000 random strings, no id differs for
Llama 3.2 or Qwen 4. Qwen 3.8 differs nowhere on the corpus, and in the random strings only where a letter and its accent are
two characters: its tokenizer composes them first (NFC) and Mila does not. Qwen 4's tokenizer has no such step. GPT-2's ids are
held by a test on one such text, not by the corpus.

The same comparison found Qwen 4 encoded by Qwen 3.8's algorithm. Qwen 4 publishes tiktoken ranks: a word its vocabulary holds
whole is one token, where Qwen 3.8 builds every word by merges, which cannot make 201 of the vocabulary's words. 11 of the corpus
pieces differed. `BpeTokenizer::loadQwen4` reads the same file by rank. The rank path also rescanned a word at each merge: 20,000
Chinese characters without punctuation took 35 s, and now take 0.013 s through the queue the merge path uses.

Text outside ASCII measured before 2026-12-27 went through the approximation, for Llama and both Qwens. It shows in the loss: of
the five PG-19 books ContextProfile scored on Qwen 3.8's 2.82-bit build at 74752, the one with curly quotes throughout (26183,
13,532 non-ASCII bytes) is the one that fails gate 1, in every band, at 2.86 to 2.99 nats a token. It has not been scored again.

After the fix, RTX 5060 Ti, against llama.cpp v0.7.0 (build 11669) on Google's QAT Q4_0 GGUFs; t01 sampled 40 times at
Gemma's settings (1.0, 0.95, 64), 450 tokens, where a miss is a call not closed within them; the Hermes short set
once per arm:

| | t01 well-formed, of 40 | Hermes short set | Edits broken | Decode, tokens a second |
|---|---|---|---|---|
| 26B-A4B, Mila, FP8 cache, 75,776 | 36 (was 20) | 8/8 in 5.5 min (was 2/8) | 0/12 | about 116 |
| 26B-A4B, llama.cpp, q8_0 cache, 65,536 | 38 | 8/8 in 7.0 min | 0/14 | -- |
| 12B Q4_0, Mila, BF16 cache, 262,144 | -- | 6/8 in 18.8 min | 1/26 | about 48 |
| 12B Q4_0, llama.cpp, BF16 cache, 262,144 | -- | 6/8 in 14.5 min | 0/13 | about 47 |

Every miss of t01 on either engine was a patch longer than 450 tokens; none was malformed. A row's cache and context
are its Hermes run's; Mila's 26B probe ran with the BF16 cache at 8,192, as its 20-of-40 before the fix did. Both 12B arms answer t12 with the same wrong number, so that miss is the model's; Mila's other
was t01 over its time budget after 17 edits, llama.cpp's t16 declared blocked after the fetch's deliberate first
failure. One run per arm, so the arms' times are not a ranking. The 12B Q4_0 ran from a scratch store (G6 has not
published it); the FP4 12B, run first on the fixed tokenizer, had passed 2 of its first 3 tasks when it was stopped as the wrong
build. Decode rates
are from the servers' logs over the run, Mila's including prefill.

**Codex's five-turn session on the 26B-A4B needs thinking, on either engine, 2026-10-20.** Same card, cache and
context as the Hermes rows (Mila FP8 at 75,776; llama.cpp v0.7.0 q8_0 at 75,776), Gemma's settings, Codex 0.162.1,
the seven-check fixture once per arm:

| | Thinking off | Thinking on |
|---|---|---|
| 26B-A4B, Mila | 2/7 (was 1/7 before the tokenizer fix) | 7/7 in 2.5 min |
| 26B-A4B, llama.cpp | 1/7 | 7/7 in 1.8 min |

With thinking off both engines failed the same way in kind -- Mila looped on `sed` and claimed a README edit it never
made, llama.cpp wrote a 133,000-character call argument that outgrew the context -- so the misses are the model's.
Codex names no effort for a model it does not know, which gave Gemma its template's default, off, until the server
began turning thinking on when a request names none (`InferenceServerWire.md` 10.6, amended the same day).
llama.cpp's `--reasoning auto` thinks for such a request already. One run per arm; the times are not a ranking.

### 8.3 Qwen 3.8

*The model is dropped from 0.21 (2026-12-26, `Qwen3.8.md`). This section is its history, and nothing in it is scheduled.*

Started 2026-10-03, as Gemma's was: measure first, against llama.cpp, then reconcile. Several of Qwen's
gaps already had entries in the backlog (KV-cache compression, quality beyond 16K, streaming in Chat,
the smaller dense members); the stages below add what the measurements found. G1's shared reduction already
landed, gated by Qwen's scores staying bit-identical.

**Where the model sits.** Qwen 3.8 27B is dense: 64 layers, 48 of them DeltaNet with a constant-size state, 16 full
attention (4 KV heads x 256, so 64 KiB a token at BF16), an untied 248,320-token table and head. Every weight is read
every token, so generation is bandwidth-bound near 27-34 tokens a second on the reference card. The producers'
quality-preserving allocations do not fit 16 GB: Qwen's FP8 build (E4M3, one scale per 128 x 128 block, head and table
BF16) is about 30 GB, and NVIDIA's `nvidia/Qwen3.8-27B-NVFP4` -- NVFP4 feed-forward and head, every attention and
DeltaNet projection FP8 per tensor -- about 17.6 GB on the card. The 3.8 family has no mixture of experts at this size
(its others are Flash-Next, about 360 GB at BF16, and 2.4T-A95B). So the FP4 package fits 16 GB only short of 32K, and
**Mila's 2.82-bit build is the 12-16 GB model**: on 16 GB it holds 32K and more and generates
faster than FP4. All three producers' builds and Mila's keep DeltaNet's `in_proj_a` and `in_proj_b` at BF16.

**Q1 -- Mila's rates on the reference card.** *Measured 2026-10-03, `+31`, RTX 5060 Ti, three runs, within 0.5%.*

| Tokens a second | Prefill 512 / 2K / 8K / 32K | Generation at depth 0 / 8K / 32K |
|---|---|---|
| FP4 (the published package) | 1,266 / 1,375 / 1,298 / refused (16.67 GB against 15.90 free) | 26.9 / 26.0 / refused |
| 2.82-bit (cb2-3) | 681 / 727 / 705 / 634 | 33.8 / 32.4 / 29.0 |

FP4 decode reads at about 79% of the card's bandwidth, 2.82-bit at about 65%. August's figures (31-37 tokens a
second) were close: decode replay and the kernel work since did not change Qwen's picture much.

**Q2 -- llama.cpp on the format its users run.** llama.cpp b11216 (architecture `qwen35`) on
`unsloth/Qwen3.8-27B-UD-IQ4_XS` -- a 2-to-6-bit mix despite its name (feed-forward mostly IQ4_XS, about a third of
layers IQ3, a few IQ2; head Q5_K; table Q3_K; DeltaNet gates Q8_0), 14.24 GB, about 13.7 GB on the card. Flash
attention, every layer on the GPU, no vision projector, micro-batch swept, three runs. *Measured 2026-10-03, RTX
5060 Ti:*

| Tokens a second | Prefill 512 / 2K / 8K / 32K | Generation 0 / 8K / 32K |
|---|---|---|
| llama.cpp, FP16 cache | 986 / 988 / 953 / 849 (spills at a 2048 micro-batch: 105) | 27.7 / 26.9 / 24.3 |
| llama.cpp, q8_0 cache | 972 / 981 / 947 / 842 | 27.6 / 26.4 / 23.3 |
| Mila FP4 / llama.cpp FP16 | 1.28x / 1.39x / 1.36x / refused | 0.97x / 0.97x / refused |
| Mila 2.82-bit / llama.cpp FP16 | 0.69x / 0.74x / 0.74x / 0.75x | 1.22x / 1.20x / 1.19x |

**Capacity** -- generation of 32 tokens at rising depth, two runs; a spill into host memory shows as the rate
collapsing:

| Depth | 16K | 24K | 40K | 48K | 56K | 64K |
|---|---|---|---|---|---|---|
| llama.cpp, FP16 cache | 25.8 | 25.0 | 22.6 | 14.6 | 11.0 | 8.6 |
| llama.cpp, q8_0 cache | 25.2 | 24.1 | 22.3 | 21.5 | 20.8 | 20.1 |

With an FP16 cache llama.cpp runs at full speed to about 40K and spills past it; with q8_0 it holds 64K without
spilling, at a quarter less than its short-context rate. Mila's FP4 refuses 32K and its 2.82-bit build is still
faster at 32K (29.0 against 24.3 and 23.3); Mila has no compressed cache for Qwen to set against q8_0 (Q6).
Different formats, named in every cell: Mila's FP4 holds more bytes than the mix.

**Q3 -- Head to head on identical Q4_0 weights.** Q4_0 for Qwen in `Lib/Src` (`QwenModel.ixx:578` refuses it; the
INT8 prefill's width rules hold at 5120 and 17408) and a `qwen_q4_0_gguf.py` writer modelled on Llama's, the GGUF
proven equal by scores and greedy tokens before any rate is read -- the gate the other two families passed. Scope
open.

**Q4 -- FP4's footprint at 32K.** Mila refuses 32K at 16.67 GB where llama.cpp holds it with about 13.7 GB of weights
and a 2 GB FP16 cache. Split Mila's footprint into weights, state and scratch at 32K, name each difference from
llama.cpp's, and separate choices (FP4 holds more bytes than the mix) from allocations Mila does not need.

*Measured 2026-10-03, `+32`, RTX 5060 Ti.* Mila's side from the planner's refusals at 24576 and 32768 (512 MiB apart,
64 KiB a token) and the weights file; llama.cpp's from its own load report (`llama-completion -c 32768 -fa on -ngl
99`, b11216, default micro-batch).

| At 32K, MiB | Mila FP4 | llama.cpp, UD-IQ4_XS |
|---|---|---|
| Weights on the card | 13,019, plus **497 of allocation rounding** | 12,726; the embedding table on the host (521, Q3_K) |
| Embedding table on the host | 2,425 (BF16) | 521 |
| KV cache, 16 attention layers | 2,048 (BF16) | 2,048 (FP16) |
| DeltaNet state, other state, scratch | 332 | 150 state, 505 compute buffer |
| **Total on the card** | **15,896** | **15,429** |
| Free at the reading | 15,168 | 15,172 |

**The premise was wrong: llama.cpp does not fit 32K either.** Its own fit check projects 15,428 MiB against 15,022
free and proceeds, since it does not refuse; Windows keeps only the pages a run touches resident, which is why its
32K prefill spilled at a 2048-token micro-batch (Q2) while generation ran. Mila refuses where llama.cpp
over-commits. The gap between the two is 468 MiB:

- *A choice:* FP4 holds 293 MiB more weight bytes than the mix.
- *An allocation Mila does not need:* 497 MiB of rounding, because each tensor larger than 1 MiB is its own
  `cudaMalloc` and occupies a whole number of 2 MiB granules (`DeviceAllocation.ixx`; computed from the file's
  tensor sizes, it equals the planner's figure to the MiB). One allocation holding every weight would remove it,
  for every family.
- Mila's state and scratch are 323 MiB *smaller* than llama.cpp's.

With the rounding gone, 32K needs 15,399 MiB, still 231 over. An FP8 KV cache (Q6) saves 1,024 MiB and fits 32K on
its own, with about 300 MiB spare; both together leave about 800.

The load also consumed more than the plan: at 8K, 14,962 MiB against a footprint of 14,920. At 16K the footprint
left a 26 MiB margin, and the card read zero free after the load.

**Q5 -- Prompt-prefix reuse by snapshot and restore.** The agent blocker: without it every turn re-prefills the whole
conversation -- 6.3 s at 8K on FP4, 52 s at 32K on 2.82-bit, each turn. The per-block `snapshotState` /
`restoreState` existed when this was written, and a whole-model property did not; it is built (`../Core/Generation/PromptCaching.md`).

**Q6 -- An FP8 KV cache.** A capacity item on 16 GB, not a nicety: 32 KiB a token saved across the 16 cached layers,
about 1 GB at 32K, which is FP4's whole shortfall there.

**Q7 -- Quality across the planner's range, through ContextProfile.** Measured to 16K only. The 2.82-bit plan puts
DeltaNet's query and key at 3 bits, the opposite of NVIDIA's choice to keep every attention-side projection at 8,
and Gemma's long-context loss was carried by 4-bit query and key projections (8.2, G2). The profile's reliable depth
decides whether "12-16 GB" holds in public (`ContextProfile.md`).

**Q8 -- The output head's format.** Both Mila plans put the head in FP4; Qwen's FP8 build keeps it at BF16, NVIDIA's
puts it in NVFP4. Measured as Gemma's tied table was (`Quantization.md` Part II): the formats applied to the same final
hidden states, KL and top-1 against BF16. The INT6 kernels exist.

**Q9 -- The 2.82-bit build's prefill and decode efficiency.** Prefill trails llama.cpp by a quarter because the
codebook weights expand to BF16 before each GEMM (`Qwen3.8.md`, two-phase staging); decode reads at 65% of
bandwidth against FP4's 79%.

*Measured 2026-10-03, `+32`, RTX 5060 Ti; Nsight Systems on one 8K prefill and on 128 decode tokens (graph nodes
traced), Nsight Compute for the counters.* Both 8K and 32K plan a 1024-row chunk, the largest the context admits,
so the chunk is not a lever. **The expansion is not the cost; the GEMM is.**

| Prefill at 8K, 11.54 s GPU busy | ms | Share |
|---|---|---|
| Codebook GEMMs, cuBLASLt `cutlass_80_tensorop_bf16_s16816gemm` | 7,869 | 68.2% |
| DeltaNet `gated_delta_rule_chunked_kernel` | 1,808 | 15.7% |
| Codebook expansion to BF16 | 710 | 6.2% |
| Flash attention, 16 layers | 440 | 3.8% |
| FP8 GEMMs of the FP4 roles (query-key-value and output of the attention layers) | 174 | 1.5% |

The BF16 GEMM's tensor pipe is 99% busy: it runs 47 TFLOPS, at the card's BF16 `mma.sync` ceiling, so no BF16
kernel can close the gap -- the finding `Quantization.md` Q4_0 decision 4 made for Gemma, whose INT8 prefill GEMM
(84-94 TFLOPS on this card) reads packed codes with no staging. The FP4 roles' FP8 GEMM runs 170 TFLOPS here.

| Decode, depth 0, 29.4 ms a token busy | ms a token | Bytes | Share of 448 GB/s | SM throughput |
|---|---|---|---|---|
| `fc_gate_up`, 2-bit, 64 launches | 10.10 | 55.7 MB each | 79% (ncu 76%) | **93%** |
| `fc_down`, 3-bit, 64 | 6.91 | 36.2 MB | 75% | 73% |
| DeltaNet `in_proj_v` and `in_proj_z`, 2-bit, 96 | 2.88 | 9.8 MB | 73% | 80% |
| DeltaNet `out_proj`, 2-bit, 48 | 1.38 | 9.8 MB | 76% | 81% |
| DeltaNet `in_proj_qk`, 3-bit, 48 | 1.31 | 8.5 MB | 70% | 66% |
| FP4 head, 1 | 1.60 | 675 MB | 94% | |
| FP4 attention query-key-value and output, 32 | 2.25 | 39 / 16.7 MB | 90% / 85% | |
| DeltaNet state update, 48 | 1.34 | | | |
| BF16 `in_proj_a` and `in_proj_b`, 96 | 0.48 | 0.5 MB | 22%, launch-bound | |

Graph replay leaves 0.3 ms a token idle. The FP4 kernels reach 85-94% of bandwidth and the codebook kernels 70-79%.
The 2-bit kernel is bound by the SM, not by DRAM -- a shuffle and a bit extraction per weight fill the issue slots
-- and both codebook kernels hold 24 warps of 48 at 79-80 registers. The 2-bit roles' FP16 scale per 32 weights is
a fifth of their bytes, a format fact rather than a kernel one.

**Levers, ranked by what they are worth:**

1. *Prefill: the codebook GEMM in INT8* -- decision 4's arithmetic, codes mapped through an INT8 copy of the
   codebook in the tile load, no staging. Group 32 is one k32 MMA block and group 64 two. At the INT8 kernel's
   measured rate the GEMMs go from 7.9 s to about 4.2 s and the expansion's 0.7 s goes, so the 8K prefill goes from 705 to
   about 1,100 tokens a second, ahead of llama.cpp's 953. One new rounding -- the codebook's four or eight fitted
   entries to INT8, at most 1/254 of the largest -- and decode keeps its exact matvec, the split Q4_0 already has.
   Gated by Q7.
2. *Prefill: the INT8 kernel itself* runs at 40-45% of the INT8 `mma.sync` peak (207.5 TFLOPS on this card), and it
   is shared with Gemma's and Llama's Q4_0. At 150 TFLOPS the 2.82-bit build prefills at about 1,500.
3. *Decode: fewer instructions per weight in the 2-bit kernel.* Two adjacent 2-bit codes are one 4-bit field, so one
   shuffle can return both weights from a 16-entry FP16 pair table: half the shuffles and most of the bit
   extraction. It moves the kernel from SM-bound to DRAM-bound, about 1.8 ms a token. The codebook multiplies in
   FP16 rather than FP32, still finer than the prefill's BF16, and the host codec moves with it.
4. *Decode: the 3-bit kernel's occupancy* -- fewer registers or the next iteration's codes loaded early; about
   1 ms a token at 85% of bandwidth.
5. *Decode: `in_proj_a` and `in_proj_b` in one launch* -- the same input, 48 rows each; about 0.3 ms a token.
6. *Prefill: the DeltaNet chunked kernel*, 1.8 s at 8K and a quarter of prefill once lever 1 lands. Its efficiency
   is unmeasured.

Levers 3 to 5 together are about 3.1 ms a token: 33.8 to about 37.7 tokens a second at depth 0.

Levers 1 and 3 to 5 admitted to v0.21 on 2026-10-03, and moved to `Vnext.md` on 2026-10-04 with the rest of
Qwen's tuning, which waits for a 24 or 32 GB card (section 1); lever 2 and lever 6 were never admitted.

**Q10 -- Records that exist nowhere.** The vision tower (27 layers, width 1152) priced against 16 GB, and the
multi-token prediction layer (both converters skip `mtp.*`; the producers' builds carry it).

Q1 and Q2 are measurements; Q4 to Q9 follow from them and from the agentic positioning (`ContextProfile.md`). Streaming
in Chat and the smaller dense members keep their existing entries.

### 8.4 Llama 3.x

Started 2026-09-27, and the largest. Section 9 item 3's order: the measurement tooling first, as G1 was for
Gemma, because every later gate reads it; then correctness, then parity inside Mila, then grammar. The 1B
shares the 3B's chassis, so every Llama cell covers it; what it lacks of its own is a published package, and
whether that publish joins the pass or stays in `Future.md` is decided at L7. The Llama half of
`Gemma4MoE.md` Phase 2b -- delegating its FFN, which renames its tensors -- moves here from Gemma's pass
(section 9), so that Llama republishes once, together with whatever L6 changes in its package.

**L1 -- Sequence log-likelihood and HuggingFace token parity, in the suite.** *Closes:* 3.2's log-likelihood
row and 3.4's first row. *Needs:* nothing. `LlamaTransformer` gains `sequenceLogLikelihood` over G1's shared
reduction (no softcap) and `withLogLikelihoodWindow` on its config, reached only through
`Tools/Measurement/LogLikelihoodHarness.h` (8.1's audit). The reference is a tiny random Llama, as Gemma's MoE
gates use, not the real 3.2 1B: every real Llama 3.x checkpoint carries RoPE scaling, so no real model can
match HuggingFace before L2, and the real 1B's token parity moves to L2's gate.
`Tools/Converters/Llama/hf_llama_tiny_reference.py` builds it (head dimension 128, a group of 2, so L4 reuses
it), converts it with the converter, and records logits and per-position log-likelihood;
`Llama.HuggingFaceReference.Cuda.cpp` reproduces both. *Gate:* logits within 1e-4 and the total within 1e-4
of HuggingFace's at FP32; each scored position's argmax is the greedy token; window 1 and window 64 on the
3.1 8B at FP4 within G1's 2e-3.

- *Result, 2026-09-27* (RTX 5060 Ti). FP32 logits within 7.4e-6 at the prefill and every decode step; the total
  within 4.8e-6 of HuggingFace's -191.2256 at windows 1, 3 and 8; argmax is the greedy token at all six
  positions. BF16 within 2.1e-2 relative L2, and one argmax differs: step 1, where HuggingFace's own two best
  logits are 0.0087 apart, under one BF16 step at that magnitude (0.0156), which the BF16 head cannot order.
  The BF16 gate accepts a disagreement only inside that step -- set after this run, and said so. The 3.1 8B
  at FP4, 15,479 wikitext positions at context 1024: perplexity 11.8945 at window 1 and 11.8941 at window 64,
  2.8e-5 apart (the head is BF16, so there is no staged FP8 path to widen it as Gemma's is), 60 s against 15 s.
- The pass's audit removed from `LlamaTransformer` what nothing reached: five build-shape members never
  assigned (so `toString` and the saved metadata reported zeros), an unused prefill buffer, and two helpers,
  one of them the `createConfigFromMetadata` whose commented-out RoPE line `Vnext.md` cites.

**L2 -- RoPE scaling.** *Closes:* 3.1's context row and 4's Llama 3 RoPE row (`Vnext.md`, "Llama's
long-context scaling factor is stored, printed, and never used"). *Needs:* L1. Llama 3's frequency scaling
in the Rope component and its CPU and CUDA operations, from the factor, the low- and high-frequency factors
and the original context the checkpoint's `rope_scaling` carries. Below the original 8192 the scaled and
unscaled tables differ only in the low-frequency bands, so the gate must read past it -- or shrink it: a tiny
model with an original context of 32 shows the scaling inside a 32-token capture, and at head dimension 128
puts frequencies in all three of the rule's bands. *Gate:* L1's tiny-model gates on a capture with Llama 3
scaling, and *the gate can fail*: with scaling off it must; then the real 3.2 1B against HuggingFace at FP32
over 10240 wikitext tokens, mean log-likelihood within 1e-3 nats per token below 8192 and past it, with
scaling off missing past it; and its greedy tokens.

- *Built.* `RopeFrequencyScaling` (its own module) on `RopeConfig`, applied where the cos/sin table is built and
  part of the table's cache key; `RotaryLayout` left `Rope.Config.ixx` and `WeightsMetadata` left
  `WeightsReader.ixx` under the one-type rule. `LlamaConfig::withRoPEFrequencyScaling` replaces the bare factor
  nothing read. The converter writes the rule and its four values (`rope_scaling`: `none` or `llama3`), and
  `ExportArtifact` carries them. **A Llama file that records neither is refused**: 3.1 and 3.2 are wrong at
  every position without it, so every Llama file converted before this change must be converted and exported
  again -- including the two published packages, which L7's republish replaces.
- *Result, 2026-09-27* (RTX 5060 Ti). Tiny scaled capture: FP32 logits within 7.0e-6, the total within 1.1e-5
  at windows 1, 3 and 8, BF16 argmax equal at every step; the same weights read without the scaling miss by
  0.25 nats. The real 3.2 1B, 10240 tokens: 2.274533 and 1.855534 nats per token below and past 8192, within
  3.3e-8 and 5.1e-7 of HuggingFace; without the scaling, 2.301501 and 1.894908 -- 0.027 and 0.039 worse. That
  is what every Llama Mila shipped has run at: not only past 8192, at every position. Greedy tokens equal
  HuggingFace's.

**L3 -- Quality across the planner's range.** *Closes:* 3.4's third row, and section 9 item 2. *Needs:* L1,
L2. G2's protocol and its three tests on the same PG-19 books, inside a Llama user turn, on the 3.1 8B at
FP4 to the largest context the planner chooses on the reference card after L4.

- *Protocol, decided 2026-09-28.* One network built at 69632, the planner's choice for the 3.1 8B on
  the RTX 5060 Ti at chunk 1024 (L4), window 64. Bands 0-8K, 8K-16K, 16K-32K, 32K-64K and 64K-69632, the last
  the top of the range and the question. Five books: G2's two (30312 and 3608), so the families compare on the
  same text, then the next three in the test split's order that fill 69632 tokens. The turn is
  `<|begin_of_text|>`, a user turn "Continue this book.", the assistant header, then the book with its wraps
  joined -- no system block, as Chat renders it, although HuggingFace's 3.1 template adds a dated one by default;
  HuggingFace and llama.cpp are fed the same ids.
- *Test 1's short arm is 1024 tokens,* as Gemma's, in 1024-target blocks each after the turn and only the 1024
  book tokens before the block, so that the two families' tables compare. Llama has no sliding window, so the
  length is a choice, not the architecture's. An 8192 arm -- Llama's original context -- may be reported beside
  it and gates nothing.
- *Test 2's bound is written after a HuggingFace measurement and before Mila's run.* Meta publishes no
  quantization-aware 3.1 8B, so the package rounds weights not trained to be rounded, which is what cost Gemma
  +0.69 at 32K; section 9 item 14's fallback for that case is FP4 with all of attention at FP8, which Mila cannot
  build today. One book to 32K in HuggingFace -- BF16, FP8, FP4, FP4 with attention at FP8, and Q4_0, each as
  Mila rounds it -- decides the package's format and the bound.
- *Test 3 runs on a Q4_0 build,* since the FP4 package has no llama.cpp counterpart: the 8B rounded by the
  reference Q4_0 rule against a Q4_0 GGUF of the same checkpoint, first checked equal code for code (llama.cpp
  permutes the query and key rows, which the check undoes). It tests Mila's long-context arithmetic to 69632 on
  identical weights, which is what test 3 is for.
- *HuggingFace by weight format, 2026-09-28* (`Tools/Converters/Llama/hf_llama_long_context_loss.py`, books 30312
  and 3608 to 32K, the body rounded as Mila rounds it, embedding and head BF16; the text with CRLF joined, below).
  Cost over BF16, nats per token, by 8K band:

  | Weights | Book 30312 | Book 3608 | Mean |
  |---|---|---|---|
  | BF16 (loss) | 2.620, 2.562, 2.535, 2.631 | 2.180, 2.164, 2.091, 2.013 | |
  | FP8 | +0.003, +0.002, +0.003, +0.000 | -0.000, +0.000, +0.001, -0.001 | 0.001 |
  | FP4, attention at FP8 | +0.040, +0.020, +0.029, +0.027 | +0.033, +0.033, +0.033, +0.022 | 0.030 |
  | Q4_0 | +0.035, +0.032, +0.034, +0.036 | +0.037, +0.027, +0.040, +0.027 | 0.034 |
  | FP4 | +0.067, +0.041, +0.051, +0.048 | +0.056, +0.053, +0.059, +0.047 | 0.053 |

  **Llama does not lose long context to 4-bit weights.** Every format's cost is flat across the bands on both
  books, where Gemma's FP4 cost rose from +0.19 to +0.69 over the same range. Q4_0 on the original weights and FP4
  with attention at FP8 agree within 0.004 on average and both stay under 0.05 in every band; Q4_0's body is about
  3.7 GiB against about 4.0. On Gemma the two separate: Q4_0 on the original weights cost +0.30 to +0.65, FP8
  attention +0.04 to +0.11. The same sweep on the text before its line endings were fixed read Q4_0 ahead of FP8
  attention in every band -- an artifact of that text, and the first statement of this decision rested on it.
- *Decided 2026-09-28, on that result.* Test 2's bound is 0.05 nats per token, Gemma's; today's FP4 package
  fails it (+0.067 over book 30312's first 8K), so **the Llama package leaves FP4** at L7's republish. Section 9
  item 14's fallback is corrected to depend on the family. **Q4_0 or FP4 with attention at FP8 is decided after
  the Q4_0 GEMM queued for Gemma lands**, on prefill rate measured beside this table: the two are the same quality
  within 0.004, Q4_0 is about 0.4 GiB smaller, one format across the two families, and a policy Llama already has,
  where the mixed build needs a new one; Q4_0's prefill stages its weights to BF16 until that GEMM exists. First
  proposed as Q4_0 outright, on the sweep over the damaged text. *How, decided 2026-09-28:* when the GEMM
  lands, Q4_0's prefill is measured and each projection is timed in the existing FP8 and FP4 builds (nsys); the
  faster format per role bounds any mixed build from above, since a projection runs the same kernel at the same
  shape in either. If Q4_0 meets that bound, Q4_0 is the package and nothing is built. Otherwise the mixed build
  is built -- `LlamaBlock` and `LlamaTransformer` taking a precision plan as Qwen's blocks do, and
  `Fp8AttentionPrecisionPlan<TBody>` in a module of its own -- and decides by L3's protocol and the prefill
  harness in Mila's own arithmetic, with `PlanEqualsBuild` pricing its footprint: the estimate decides whether a
  build is worth making, never the package.
- *Two defects found by the first Mila run, 2026-09-28, both fixed before any result stands.* Mila's FP4 read
  3.085 and 2.459 nats per token over the first 8K of books 30312 and 3608, against 2.567 and 2.122 in
  HuggingFace on the same format -- far past any arithmetic offset -- because the two were not scoring the same
  tokens.
  1. **Mila's Llama 3 tokenizer did not produce HuggingFace's ids.** It encoded a pre-token by the longest
     vocabulary match at each position; tiktoken, and HuggingFace's `ignore_merges` tokenizer, emit a pre-token
     the vocabulary holds whole and otherwise merge adjacent units lowest rank first, a token's rank being its id.
     The two agree on most words and not on rarer ones (" seminary": 54675 88 against 5347 3367), so about one
     token in seventeen of English prose differed -- 2,913 of 45,870 on book 30312, 807 of 14,167 on wikitext.
     The premise that `ignore_merges` made Llama 3 "max-munch equivalent" was written into the tokenizer, the
     Qwen loader's comments, the Converters README, `Qwen3.8.md` and a test that asserted it. Separately, the ASCII
     fallback pattern -- the one MSVC runs for all text, since its `std::regex` has no `\p{L}` -- matched
     contractions case-sensitively where the pattern's `(?i:...)` does not, so a quote before a capital after a
     line break ("'Didn") split differently; Qwen's fallback had the same fault. Fixed in `BpeTokenizer.ixx`
     (rank path) and `BpePreTokenizationMode.ixx`, gated by `BpeTokenizerLlama32.Encode_MatchesHuggingFaceIds`
     and `Encode_QuoteBeforeCapital_MatchesHuggingFaceIds` (each checked failing on the old code). All five L3
     books now tokenize to HuggingFace's ids for all 69,618 book tokens; what still differed then was non-ASCII
     text through the fallback (20 regions in 68,538 wikitext tokens; exact since 2026-12-27). Every Llama and GPT-2 encode in Mila --
     Chat, the binding -- took the old path. L2 compared HuggingFace's own ids and is unaffected; L1's window
     gate and L4's flash A/B tokenized wikitext through Mila, and were re-run (RTX 4070, the 3.1 8B at FP4): at
     context 1024 perplexity is **8.303, where it read 11.89** -- the tokenizer alone cost the 8B 0.36 nats per
     token on wikitext -- with windows 1 and 64 1.6e-5 apart; at context 4096, 6.807 with flash against 6.803 with
     cuBLASLt, 6.3e-4 nats per token apart (from 9.47 and 8.3e-4).
  2. **PG-19's books are stored with CRLF line endings, and the wrap join never saw a bare newline.** All 100 test
     books; every line break, paragraph breaks included, became "\r " -- no paragraph survived. Mila's `joinWraps`
     and the Python harnesses did the same, so every Mila, HuggingFace and llama.cpp comparison in G2 and here
     read identical text, but every level was measured on it, diagnostic H's included. CRLF now becomes LF first
     in all three; G2's results before 2026-09-28 read the old text, and its next run reads the new.
- *Mila on the Q4_0 build, 2026-09-28* (`LlamaQualityCudaTests.DISABLED_AcrossContextLengths_Q4_0`, RTX 5060 Ti, the
  tokenizer and line-ending fixes in, chunk 128 -- the library's rule on the live reading, below the recorded
  readings' 1024 because Q4_0 stages its weights; 56 minutes for five books). Nats per book token, whole book
  against 1024 tokens of it alone:

  | Book | 0-8K | 8K-16K | 16K-32K | 32K-64K | 64K-69632 |
  |---|---|---|---|---|---|
  | 30312 | 2.6539 / 2.6713 | 2.5932 / 2.6381 | 2.6176 / 2.6476 | 2.6568 / 2.6847 | 2.6097 / 2.6813 |
  | 3608 | 2.2168 / 2.2385 | 2.1925 / 2.2320 | 2.0849 / 2.1020 | 2.1165 / 2.1444 | 2.1459 / 2.2279 |
  | 10321 | 3.2545 / 3.2666 | 3.2364 / 3.3035 | 3.2297 / 3.2997 | 3.0840 / 3.1503 | 3.0197 / 3.0697 |
  | 10356 | 2.6639 / 2.7458 | 2.4720 / 2.5650 | 2.5126 / 2.6311 | 2.6279 / 2.7188 | 2.7536 / 2.8509 |
  | 10762 | 3.1432 / 3.1470 | **3.1872 / 3.1709** | **3.1357 / 3.1233** | **3.1489 / 3.1335** | **3.1054 / 3.0687** |
  | Pooled | 2.7865 / 2.8138 | 2.7363 / 2.7819 | 2.7161 / 2.7607 | 2.7268 / 2.7663 | 2.7269 / 2.7797 |

  **Test 1 passes on four books and fails on the fifth.** Book 10762 -- George Eliot's *Impressions of Theophrastus
  Such*, eighteen separate character essays -- reads 0.013 to 0.037 nats worse with the whole book before each band
  than with 1024 tokens of it, in every band past 8K; the other four books gain 0.02 to 0.10 from the whole book,
  and so does the pool in every band. **The failure is the model's, not the quantization's.** Test 1 on book 10762 in
  HuggingFace to 32K (`hf_llama_long_context_loss.py --short-context 1024`), whole book less short context by 8K band:
  BF16 -0.0001, +0.025, +0.009, +0.022; Q4_0 -0.004, +0.016, +0.005, +0.019. BF16 fails it by more than Q4_0 does: on a
  collection of unrelated essays the 3.1 8B predicts slightly worse with the whole book before it, however it is
  quantized. HuggingFace's Q4_0 matches Mila's in both arms to 0.001 (8K-16K: 3.1873 / 3.1718 against 3.1872 /
  3.1709), which checks Mila's short-context arm as well. The gate as written counts these bands as failures and
  reads a failure that is the model's as marking where it stops using its context -- which, from one essay
  collection, would put the 8B's ceiling at 8192 while the other four books and the pool gain from context in every
  band to 69632. How test 1 treats a book the model itself does not use is open (section 9).
  **Test 2 passes on both books it has references for**: cost over HuggingFace BF16 +0.034, +0.031, +0.035 on 30312
  and +0.037, +0.028, +0.033 on 3608 over 0-8K, 8K-16K and 16K-32K, against 0.05. Mila agrees with HuggingFace's Q4_0
  emulation of the same weights to 0.001 in every one of those bands.
  **Test 3 passes on all five books.** llama.cpp b11216 on the reference GGUF (below; `llama_cpp_long_context_loss.py
  --family llama`, 1024-token chunks, RTX 5060 Ti), Mila less llama.cpp by band: 30312 -0.0005, +0.0006, +0.0007,
  +0.0023, +0.0023; 3608 +0.0010, +0.0025, +0.0021, +0.0034, +0.0051; 10321 0.0000, +0.0004, +0.0012, +0.0031,
  +0.0023; 10356 +0.0005, +0.0007, +0.0009, +0.0014, +0.0012; 10762 -0.0004, +0.0007, +0.0012, +0.0011, +0.0009. The
  largest difference anywhere is 0.005, against bounds of 0.021 to 0.023. llama.cpp reads book 10762 as Mila does,
  so its test 1 result is not Mila's arithmetic.
- *Test 3's weights, 2026-09-28.* Published Q4_0 GGUFs of the 8B cannot serve: unsloth's is fitted with an
  importance matrix and mixes in Q4_1 (four `ffn_down`) and a Q6_K head. `Tools/Converters/Llama/llama_q4_0_gguf.py`
  writes one from Meta's BF16 checkpoint -- projections by gguf-py's port of the reference Q4_0 rule, query and key
  rows permuted into the GGUF's rotary layout, embedding and head BF16, metadata and the RoPE scaling table from a
  published GGUF. `ExportArtifact --quantization q4_0` on the converted checkpoint (5.61 GiB, 14 s) equals it in
  every code and every scale bit of all 224 Q4_0 tensors (`llama_q4_0_package_gate.py`); the same gate without
  undoing the query and key permutation reports 598 million codes differing, all in those two projections.

**L4 -- Flash-attention prefill, and the context threshold retired in every family.** *Closes:* 3.1's flash
row (`Vnext.md`, "Llama prefill has no flash path and is 3.8x slower than a larger Gemma") and the rest of
`Untriaged.md`'s long-context prefill entry ("Gemma and Qwen still switch flash off below a context
threshold"). *Needs:* L1 for its end-to-end gate; L2, or section 9 item 2's stopgap, before it reaches a
user, because removing the score buffers raises the context the planner chooses for Llama.

- *Measured, 2026-09-27* (`CudaGqaFlashPrefillRate.DISABLED_AcrossPromptLengths`, one binary, both paths
  on one op, chunk 512, attention alone). The packed kernel beats the cuBLASLt pipeline at every prompt
  length from 512 to 32768 and at every unbounded geometry, on both cards:

  | Geometry | RTX 5060 Ti | RTX 4070 |
  |---|---|---|
  | Llama 3.1 8B (32 / 8 / 128) | 6.5x at 512, 7.4x at 32K | 6.4x, 8.4x |
  | Llama 3.2 3B (24 / 8 / 128) | 7.4x, 8.9x | 5.9x, 8.2x |
  | Qwen 3.8 full attention (24 / 4 / 256) | 4.4x, 3.5x | 4.6x, 3.8x |
  | Gemma 4 global (16 / 1 / 512) | 2.4x, 1.45x | 3.7x, 1.9x |

  The op is built at the prompt length; a deployed op is built at the whole context, which can only add to
  the cuBLASLt side. The threshold existed because Stage 2d lost at short prompts (`GqaFlashAttention.md`
  5.7); the packed kernel does not, so no unbounded layer keeps it. Gemma's sliding layers run the bounded
  ring kernel, which this table does not cover, and are measured the same way before Gemma's threshold goes.
- *Llama.* Flash on for every BF16 build; FP32 keeps cuBLASLt. The seven loose workspace tensors become
  `GqaWorkspace` from `makeGqaWorkspace`, as Qwen's are, with the score width derived from the same
  decision, so the 3.1 8B at 131072 and chunk 512 stops reserving 4 GiB per score buffer. The footprint
  (`requiredMemoryAtChunk`) reads the same width. Fused decode is wired in the same change
  (`withFusedDecode`): its kernel already passes at Llama's geometry
  (`CudaGqaDecodeParity.FusedMatchesCublasLt_LlamaConfig`) and nothing turns it on; it ships only if the
  decode rate does not fall. The chunk rungs (512, 256, 128, against 1024 first in the other families) were
  set while the score buffers scaled with the chunk; they are re-measured, not assumed.
- *Llama result, 2026-09-27* (3.1 8B FP4, RTX 5060 Ti, one build; the cuBLASLt arm is the same network with a
  full-width score buffer installed and flash off, `Llama.LogLikelihood.Cuda.cpp`). Flash scores 15,479
  wikitext positions at context 4096 at 2.248195 nats per token against cuBLASLt's 2.249025, 8.3e-4 apart.
  Prefill: 4,193 tokens/s against 1,569 at an 8K prompt (2.7x), 2,383 against 509 at 32K (4.7x). Fused decode
  in a 32K deployment: 66.8 tokens/s against 38.3 after a 512-token prompt, 46.8 against 34.6 after 16K. The
  tiny model's BF16 gates hold with both on. RTX 4070: 9.6e-4 apart; prefill 3,698 against 1,486 at 8K and
  1,388 against 415 at 32K (where the 12 GB card plans a 128-row chunk); decode 78.0 against 40.1 and 57.1
  against 34.8. The planner's choice for the 8B on `DeploymentPlanner.G2.Cuda.cpp`'s recorded readings rises
  from 13312 to 19456 on the 4070 and from 33792 to 50176 on the 5060 Ti.
- *Chunk rungs and llama.cpp, 2026-09-27* (3.1 8B FP4, RTX 5060 Ti, one build,
  `LlamaFlashPrefillCudaTests.DISABLED_PrefillRateByChunk_Fp4`: each chunk built directly, the planner bypassed,
  best of three). A 1024 rung was 12.9% faster than 512 at an 8K prompt and 6.9% at 32K, but cost 2,762 MiB,
  about 20,800 tokens of context at 136 KiB a token: the 32 blocks each allocated their own activations at the
  chunk, about 5.4 MB a row, where Gemma's and Qwen's share one block workspace (3.2). The planner prefers the
  largest context at which the top rung fits, so the rung alone would have traded 20,800 tokens for that gain.
- *Pooled.* One `LlamaBlockWorkspace` (`Llama.Block.Workspace.ixx`, 13 slots, 164 KiB a row on the 8B) is
  installed on every block in inference, as Qwen's attention workspace is, and the per-block copy of the block's
  input left with it: `res_1` reads the input directly, which the stream slot's alias rule makes safe. Training
  still self-allocates. The rungs are now 1024, 512, 256 and 128. Footprint equals the build at every rung
  (`PlanEqualsBuild`), and Gate B at context 8192 predicts 6.793 GiB against 6.799 consumed. 1024 now costs 92 MiB
  over 512, about 700 tokens. The planner's choice on the recorded readings rises to 38912 on the 4070 and 69632
  on the 5060 Ti, both at chunk 1024 (from 19456 and 50176 at 512). Prefill, same test and card: 5,206 / 4,763 /
  4,238 / 3,319 / 2,210 tokens/s at an 8K prompt and chunks 2048 / 1024 / 512 / 256 / 128; 2,766 / 2,559 / 2,404
  / 2,073 / 1,578 at 32K. Every gate re-ran on the pooled build: the 3.2 1B against HuggingFace 1.7e-7 and 2.5e-7
  nats a token below and past 8192, greedy tokens equal; flash against cuBLASLt 8.3e-4; window 1 against 64 on the
  8B at 9.6e-6 (perplexity 11.8863, from 11.8945 at the old chunk of 512: 0.07% with the chunk, cause not
  measured); fused decode 66.5 and 46.4 tokens/s, unchanged. 2048, above every
  family's top rung, would add 9.3% at 8K and 8.1% at 32K for 184 MiB more, about 1,400 tokens.
- *llama.cpp.* b11216 on a Q4_0 GGUF of the same model (`unsloth/Llama-3.1-8B-Instruct-GGUF`,
  `llama-bench -ngl 99 -fa 1 -p 8192,32768 -n 0 -r 3`, its default 512-token micro-batch): 3,686 and 1,883
  tokens/s. Mila at chunk 1024 is 1.29x and 1.36x ahead.
- *Gemma and Qwen.* `kGemmaFlashPrefillMinContext` and `kFlashPrefillMinContext` are deleted and the flash
  decision is precision alone (`usesFlashPrefill()`), after the ring kernel measured 2.0x to 3.5x ahead at the
  sliding layers' geometry (`GqaFlashAttention.md` 5.7). Gemma keeps its score buffer at the ring capacity so a
  standalone op's cuBLASLt fallback stays valid; Qwen's is one row.
- *The threshold had been hiding a head-size limit.* The unbounded kernel serves head sizes 128, 256 and 512 and
  the ring kernel multiples of 16 to 256; below 16384 nothing reached them, so nothing asked. With the threshold
  gone the tiny Gemma models (head size 64) threw at prefill, and so would Llama 3.2 1B in BF16 (also 64). Each
  kernel file now owns a `...supported( head_size )` its launcher checks through, `CudaGqaOp::supportsFlashPrefill`
  and `GroupedQueryAttention::supportsFlashPrefill` carry it up, and every family's decision is BF16 *and*
  supported, per layer kind in Gemma, whose score width is the whole context whenever a layer that needs it is
  left on cuBLASLt. `Llama.Cuda.cpp`'s `Bf16_UnsupportedFlashHeadSize_PrefillsThroughCublasLt` holds it.
- *Gate, written before the run:*
  - `CudaGqaFlashPrefillParity` at the 3B and 8B geometries, on both cards. *Passed 2026-09-27.*
  - L1's HuggingFace token parity and log-likelihood hold with flash on.
  - The 3.1 8B at FP4 scores the same book prefix with flash and with cuBLASLt within 0.02 nats per token
    in every band that fits both (Gemma's A/B agreed within 0.016 bare and 0.003 in a turn).
  - Footprint agreement stays exact (`PlanEqualsBuild`), at every rung.
  - Prefill rate at 8K and 32K on the RTX 5060 Ti, against the cuBLASLt build and against llama.cpp on a
    Q4_0 GGUF of the same model, recorded. *Recorded 2026-09-27.*

**L5 -- Sampling on the device, overlapped with the next forward.** *Closes:* 3.1's first two rows. Applies
Gemma's and Qwen's sampler; `top_p` and `seedSampler` start working. *Done 2026-09-29:* `LlamaModel::onGenerating`
is Qwen's loop, and the host sampler, its logits staging and its clock-seeded RNG are gone. Gates
(`LlamaModel.Generation.Cuda.cpp`, tiny HuggingFace Llama): greedy generation equals a prefill-argmax-decode walk
of the same network; one seed twice gives one token stream, another seed a different one; a `top_p` of 1e-6 is
greedy; a run to the context bound reports every position and ends in `ContextOverflow`.

*Measured 2026-09-29, before L5 (`Lib/Profiling/Benchmarks/benchmark_comparison.py`, nsys on ProfileModel, RTX
5060 Ti).* Llama 3.1 8B Q4_0 generates 62 / 51 / 34 tokens a second at depth 0 / 8K / 32K against llama.cpp's 78 /
65 / 39 on the same GGUF weights -- whose output head is BF16, as Mila's is, so the head is not the difference.
One token at depth 0 takes 16.17 ms of wall time, 13.81 ms of it kernels (465 of them):

| Per token | ms | Note |
|---|---|---|
| Q4_0 matvecs, 224 projections | 9.47 | 3.93 GB at 415 GB/s -- at the card's bandwidth already |
| Output head, BF16 matvec | 2.46 | 1.05 GB, the same in both engines |
| RMSNorm, 65 launches | 1.63 | 25 us each: one warp per row, so a decode row runs on one warp of the GPU |
| Everything else | 0.25 | attention at depth 0, RoPE, residuals, SwiGLU, cache writes |
| GPU idle | 2.36 | 1.33 ms in gaps over 20 us, after the head: the host synchronizes (3 `cudaStreamSynchronize` a token), copies 128K logits back, samples on the CPU and copies the token up before it enqueues the next forward; the rest is ~1.7 us between consecutive kernels |

Three levers, in order of size: the RMSNorm kernel at decode shape (a block per row, vectorised) returns ~1.4 ms;
L5 itself returns the 1.33 ms of host gaps; fewer launches (fusing residual + norm, the split + RoPE + cache write,
or one CUDA graph per decode step) return part of the ~0.8 ms between kernels. Together about 12.5 ms, 80 tokens a
second -- ahead at depth 0 by a few percent only. Decode attention reads the 8K cache at ~70% of bandwidth
(106 us a layer), about 0.8 ms a token behind at 8K; level at 32K. L6's quantized head would take ~1.2 ms more.

The RMSNorm kernel is shared: Gemma 4 12B Q4_0 spends 4.96 of 23.01 kernel-ms a token in it (337 launches, 21.6%),
at 25.23 ms a token with its decode-ahead sampler already in place.

*After the first two levers, 2026-09-29, same card, three runs each.* RMSNorm now runs a block per contiguous row
with 16-byte loads (`RmsNorm.Bf16.cu`; the warp-per-row kernel remains for strided or unaligned input), and L5 is
done. Generation at depth 0 / 8K / 32K:

| Tokens a second | 0 | 8K | 32K |
|---|---|---|---|
| Llama 3.1 8B Q4_0, before | 62 | 51 | 34 |
| after RMSNorm | 68 | 55 | -- |
| after RMSNorm and L5 | 75 | 59 | 38 |
| llama.cpp, same GGUF | 78 | 65 | 39 |
| Gemma 4 12B Q4_0, before | 40 | 37 | 35 |
| after RMSNorm | 48 | 44 | 41 |
| llama.cpp, Google's GGUF | 54 | 50 | 48 |

(The RMSNorm-only 32K Llama cell is not reported: a build ran beside it and its runs read 35.7, 30.2, 11.1.)
Prefill rose by 0-2% in every cell. Llama is at 0.96x / 0.91x / 0.96x, Gemma 0.89x / 0.88x / 0.85x;
launch count and decode attention are the next levers.

*Launches, measured after L5 (nsys, depth 0).* The idle time is the launch count times the gap between consecutive
kernels, and nothing else: Llama 468 kernels a token x 2.1 us = 0.98 ms of 13.36; Gemma 989 x 2.55 us = 2.52 ms of
21.04. No host stall remains (Llama's per-token `cudaMallocAsync` left with its host sampler). Gemma's kernels alone
take 18.52 ms, which is llama.cpp's whole token (18.5 ms), so at depth 0 fewer launches can bring Gemma level and no
further. A third of Gemma's launches are RMSNorm (337 a token: four a layer, and the q/k/v norms). Gemma's host shows
19 us a launch against Llama's 4.5 because two queued forwards fill the launch queue and launches wait for room.

*The ceiling* (`DecodeLaunch.Cuda.cpp`, `DISABLED_DecodeStepAsOneGraph_*`): one decode step, at a fixed position so
both arms do the same work, launched as today and replayed as one captured CUDA graph. Capture needed no change.

| One decode step | Kernels | Launched | One graph | Saved |
|---|---|---|---|---|
| Llama 3.1 8B Q4_0, RTX 5060 Ti | 451 | 13.28 ms (75.3 tokens/s) | 12.33 ms (81.1) | 0.95 ms, 2.1 us a kernel |
| Gemma 4 12B Q4_0, RTX 5060 Ti | 964 | 20.77 ms (48.2) | 18.45 ms (54.2) | 2.32 ms, 2.4 us a kernel |
| Llama 3.1 8B Q4_0, RTX 4070 | 451 | 12.60 ms (79.4) | 11.49 ms (87.1) | 1.11 ms, 2.5 us a kernel |
| Gemma 4 12B Q4_0, RTX 4070 | 964 | 20.23 ms (49.4) | 17.32 ms (57.7) | 2.91 ms, 3.0 us a kernel |

This reverses the May 2026 reading that graphs would not pay (Llama 3.1 8B FP4 on the 4070, and
`Gemma4InferenceReview.md` 4.6 after it). That reading was inferred from a busy/idle ratio, never measured with a
graph, and it was true of its token: 17.5-21 ms of which a decode softmax, an M=1 tile GEMM for attention and a
warp-per-row RMSNorm held most, with the host's per-token synchronize hiding the gaps behind it. Since then those
kernels were replaced, the host left the token loop (decode-ahead, and L5 for Llama), and the matvecs reached the
card's bandwidth -- so a fixed ~2-3 us a launch went from a few percent of a slow token to 7-14% of a fast one.

The replay equals the kernels' own time: a graph removes the whole gap. Design of record: `DecodeGraph.md`
(agreed 2026-09-29). Fusion removes it only for the launches it
deletes -- residual + norm, split + RoPE + cache write, the gated activation and the attention fix-up come to about
200 of Llama's 451 (about 0.42 ms, ~78 tokens a second) and about 500 of Gemma's 964 (about 1.2 ms, ~51).

**L6 -- Embedding table and output head quantized with the body, and held once where the checkpoint ties
them.** *Closes:* 3.2's second and third rows. The converter writes a tied checkpoint's table once and records
the tie, and the transformer shares it between the embedding and the head, as Gemma's does. Changes the
package, so it is collected for L7.

**L7 -- One republish, grammar in `Lib/Src`, and the rest of the matrix.** Phase 2b's FFN delegation and
L6 ride one republish (8.1). The grammar is `ModelHandle.md` Phase 2's Llama half. Then a rate harness and
streaming in Chat.

---

## 9. Open Decisions

1. ~~**Where the work is committed.**~~ **Decided 2026-09-25: not a ROADMAP theme.** A parity pass
   over the existing families, Gemma 4 first. Each family's gaps become `BACKLOG.md` entries under its
   existing theme, whose success criteria gain the parity clause that admits them.

   **Gemma, started 2026-09-25.** Three entries admitted: scoring and head width, quality across the
   planner's range, one template. Deferred rather than admitted, with the reason: codebook weights (the
   12B's FP4 build already fits 12 GB; the case for it is the 26B-A4B on a 12 GB card) and KV-cache
   compression (missing in all three families; Qwen's entry leads it). Its section 4 rows -- image and
   audio, the drafter, the QAT build, the 26B-A4B -- were already in `BACKLOG.md`; the drafter and QAT
   *implementations* sit in `Vnext.md` behind their measurements, which the ROADMAP text keeps out of this
   release (open, item 5).
2. ~~**Llama above the context it is accurate at, until RoPE scaling lands.**~~ **Resolved 2026-09-27: the
   scaling landed first** (8.4, L2), before flash raised the planner's choice for the 3.1 8B from 13312 to
   19456 on the 4070 and from 33792 to 50176 on the 5060 Ti. No stopgap was written.
3. **The order of the three kinds of work.** Recommend correctness first (RoPE scaling, then quality across
   the planner's range), then parity inside Mila (sampling, flash prefill, tables,
   `sequenceLogLikelihood`), then grammar -- which is also `ModelHandle.md` Phase 2, so it builds the handle's
   foundation at the same time.
4. **Llama 3.1's built-in tools.** In scope under section 1, but they are a tool-execution convention
   (`ipython`) as much as a grammar. Decide with the agent core's spec whether they are a Llama capability or
   a `Mila::Agents` one.
5. **Gemma's drafter and QAT implementations under the 16 GB rule.** Section 1 puts both in scope, but
   `ROADMAP.md`'s Gemma 4 Complete text makes only their measurements this release. Recommend keeping it
   that way: each measurement carries a stop condition that can decline the work, so admitting the
   implementation first would commit to something the number may reject. **QAT resolved 2026-09-27:** its
   measurement answered in QAT's favour and the implementation is admitted (item 14). **The drafter's
   measurement answered in its favour too, and its loop is built** (`Gemma4Mtp.md`).
6. ~~**Admit G4, G5 and G5b (8.2).**~~ **Done 2026-09-29:** Gemma 4 Complete's criterion was rewritten to the
   parity bar (item 9) first, then all three were admitted under it with no removal, recorded in `BACKLOG.md` as
   scope growth held to the release date. The 26B entry's "not more implementation" was corrected in the same
   edit and now carries G6.
7. ~~**G4's four design choices.**~~ **Decided 2026-09-29:** (a) an enum, `GemmaFeedForward { Dense,
   Routed }`, mapped by traits to the sublayer type, not a template template parameter; (b) the sublayer's
   child name is `ffn`, and becomes part of every feed-forward tensor name; (c) the tiny routed checkpoint and
   its HuggingFace capture are regenerated under the new names, and the converter writes one naming only;
   (d) two changes, each committed before the next begins. As first worded -- Phase 2b with the rename, then
   the sublayer types -- it renamed the tensors twice, since either composite adds a scope, and each rename
   reconverts every Gemma weights file. Corrected the same day: the first change renames no tensor (the enum and traits replace the flags,
   the footprint routes through `dispatchChassis`, a routed FP8 build is refused before instantiation, the
   workspace slots come from one table), gated bit-identical with nothing reconverted; the second adds the
   two sublayer composites under `ffn`, deletes the inline FFN and renames once. Both land before any Gemma
   publish. **Names inside `ffn`: the prefix goes and the norms are named by role** --
   `ffn.pre_norm`, `ffn.mlp.fc_gate_up`, `ffn.mlp.fc_down`, `ffn.post_norm`, and on a routed layer
   `ffn.dense_post_norm`, `ffn.router.*`, `ffn.experts_pre_norm`, `ffn.experts.*`, `ffn.experts_post_norm`
   (HuggingFace's `post_feedforward_layernorm_1`, `pre_feedforward_layernorm_2` and
   `post_feedforward_layernorm_2`, in that order). The converter's table carries the mapping.
8. **Llama's half of Phase 2b moves to Llama's pass** (8.4). `Gemma4MoE.md` pairs the two families so they
   republish once together. That pairing predates the one-republish-per-family rule (8.1), under which each
   family's rename rides its own pass.
9. ~~**Whether the 26B's decode kernels are admitted** -- decided on G5's measured rate against the expert
   floor, the way the drafter and QAT questions are decided on theirs.~~ **Decided 2026-09-29:** the
   26B-A4B is production ready when it is equivalent to Llama 3.1 and 3.2, Gemma 4 12B and Qwen 3.8 in every
   respect -- parity with the 12B and every other Mila model. Its prefill and generation rates are parity cells,
   so the grouped prefill and the decode kernels are admitted (G5b); the measurement locates the work rather
   than deciding whether it happens.
10. ~~**The long-document corpus for G2**: which one, and its licence verified at the source.~~ **Decided
    2026-09-26: the PG-19 test split** (DeepMind, `github.com/google-deepmind/pg19`): 100 Project
    Gutenberg books published before 1919, the dataset Apache 2.0 and the texts public domain, read at the
    source 2026-09-26. Kept in `Data/Datasets/PG19/raw/`, gitignored, never redistributed. The test split's
    books run to 4.5 million characters, so single books fill a 262144 window. The books are almost certainly
    in Gemma's training data, which matters little for a measurement that compares one build with itself
    across lengths, and would matter for a comparison against published numbers. The same decision replaces
    wikitext perplexity with KL divergence from BF16 as the QAT measurement's metric (8.2, G2).
11. ~~**G1's names and tolerance.**~~ **Decided 2026-09-26:** `sequenceLogLikelihood` and
    `withLogLikelihoodWindow`, and window 1 against window 64 within a relative perplexity difference of
    1e-3. `Qwen3.8.md` measured 7.513 against 7.515 and set no bound, so this is the first recorded one.
12. ~~**Does the impl-only exception let `Gemma.Block.Workspace.ixx` keep two types?**~~ **Decided
    2026-09-26: no.** A type other modules must name gets its own file; a type only its own file
    uses is not exported (CLAUDE.md). Resolved in G4: the widths stop being exported once the workspace
    prices itself from the one table of slots it allocates from.
13. ~~**G1's two 12B gates, both failed as written, both now diagnosed (8.2, G1 result).**~~ **Decided 2026-09-26
   :** the window bound is 2e-3 for G1, with the cause named in the test; the FP8 staged path's scale moves
    after the dot product as its own change, gated at Linear level against exact FP64, and that change sets the
    bound back to 1e-3. The 12B argmax check reports its agreement count; the tiny FP32 model asserts it.
    The analysis as it stood:
    *Built:* the staged path widens the FP8 codes to BF16, which is exact, and applies each output's scale and
    bias in FP32 after the GEMM (`Kernels/Fp8Prefill/`), and the window bound is 1e-3 again: windows 1 and 64 differ by 7.632e-08 on the 12B at FP4 (RTX 5060 Ti), where
    they differed by 1.06e-3. The Linear gate is
    `PerChannelFp8_ABatchIsExactToTheRoundingOfItsOutputs`.
    (a) *The window bound.* The 1.06e-3 is the FP8 head's staged path rounding each weight to BF16 before the
    GEMM, against a matvec that is already as exact as BF16 logits allow. Fixing the staged path -- scale after
    the dot product, as the matvec does -- would bring window 64 to window 1's accuracy, and the 1e-3 bound
    would then test what it was meant to. The same path serves every per-channel FP8 Linear above one row, so it
    is a `Lib/Src` kernel change with its own gate. Or the bound widens to 2e-3 with the mechanism recorded.
    (b) *The argmax gate.* Exact agreement between prefill and decode is not a property BF16 inference of this
    model has, in Mila or in HuggingFace; it holds on the tiny FP32 model, where it passes. The 12B check
    reports its agreement count instead of asserting it.
14. ~~**The Gemma 4 12B package** (8.2, G2 result).~~ **Decided 2026-09-27:** where the producer
    publishes quantization-aware weights, Mila runs those weights in the format they were trained for; where it
    does not, FP4 with all of attention at FP8. For Gemma 4 12B that is Google's QAT weights at Q4_0, which needs
    a `PerGroupInt4<32>`-class policy (`Vnext.md`'s QAT entry, its blocking measurement answered). Measured on one
    book, cost over BF16 at 24K-32K: today's FP4 +0.69; FP4 with query and key at FP8 +0.26 (+0.53 GiB); FP4 with
    all attention at FP8 +0.11 (+1.05 GiB); QAT at Q4_0 +0.03 (about +0.3 GiB; confirmed in llama.cpp). The
    fallback is all of attention, not query and key alone. **The Q4_0 policy is admitted to 0.21** -- deliberate scope growth against the 2026-12-15 date, since Gemma 4 is committed and must
    hold up at agentic context lengths. **Source and delivery decided 2026-09-27
   :** built from Google's BF16 QAT checkpoint by the reference Q4_0 rule (bit-identical to Google's GGUF,
    8.2 G2 result), and delivered as a Mila package. Google's only complete source is 22 GiB (the 26B-A4B's far
    more); its GGUF is small but has no image or audio weights and a Q6_K embedding. This refines item 16: a
    recipe where the producer's trained format is usable as shipped, a package where its only complete source
    is full precision. **The fallback corrected 2026-09-28:** "FP4 with all of attention at FP8" was
    Gemma's measurement, not a rule. Llama 3.1 8B, with no quantization-aware checkpoint, loses no long context at
    4 bits, and Q4_0 matches FP8 attention there within 0.004 nats per token in fewer bytes (8.4, L3). Without quantization-aware
    weights, the format is chosen per family by the long-context measurement. The 12B's Q4_0 build ships as
    its own package (G6, since 2026-10-20), and before it: a second book, and G2 re-run in Mila on the Q4_0
    build, with its prefill's activation precision gated by the curve.
15. ~~**G2's gate.**~~ **Decided 2026-09-27:** three tests replace "the top band within 1.05 of the band
    below", which failed on book 30312 (1.67) because the loss rises from 16K, not past 131072 (8.2, G2). A
    gate against BF16 at every length, as first proposed here, cannot run: BF16 has no reference past 32K on
    this machine. So the length test is the model against itself -- the whole book predicts no worse than the
    1024-token sliding window alone -- with the cost over BF16 bounded at 0.05 nats per token to 32K, and Mila
    checked against llama.cpp on Google's GGUF to 262144. Chat's 131072 cap (`ModelHandle.md` 10.3) is decided
    on that run.
16. **Recipes rather than packages, and what Mila is at the edge.** Agreed in discussion 2026-09-27:
    where a producer publishes its trained quantized format, Mila installs it rather than republishing weights;
    and Mila's place beside llama.cpp is a library you build with and measure through, not breadth. Where each is
    written (`ModelDistribution.md`, `Direction.md`) is open, with the format principle, in `Untriaged.md`.
17. **How test 1 treats a book the model does not use (8.4, L3).** Written for G2 and taken for L3: in every band of
    every book, the whole book must predict no worse than 1024 tokens of it alone; a failure that is the model's
    marks where it stops using its context. Book 10762, a collection of unrelated essays, fails it past 8K on the
    Llama Q4_0 build -- and on BF16, by more. Read as written, that one book caps the 8B at 8192 while four books and
    the pool gain in every band to 69632. (a) Keep it as written. (b) Gate test 1 on the pool of books, band by band,
    report every book, and trace any book that fails to BF16 where BF16 runs (to 32K): a failure BF16 shares is the
    model's and is recorded, not gated. (c) Per book, gate the build against BF16 -- the quantized build's whole-book
    gain no smaller than BF16's less a margin -- which reaches only 32K. Recommend (b), for G2 as well: it keeps the
    question test 1 was written to ask (does quantization damage long context) and keeps a model's own limit on one
    kind of text from being read as its limit on all of them.
18. **How the 26B-A4B's quality is measured across the planner's range (3.6).** The 12B's G2 bounds the cost over
    BF16 to 32K and tests the model against itself beyond. The 26B's BF16 is 47 GiB and fits neither card, so a
    whole-model BF16 reference exists for no length; the only BF16 run is layer-streamed, one block resident,
    and has been used on 18 tokens. Options, none measured: (a) layer-streamed BF16 log-likelihood to some
    length, pricing its time first; (b) the self-test beyond, with llama.cpp on Google's GGUF as the cross-check,
    as G2 already does past 32K; (c) BF16 on a card that holds 47 GiB, which Mila does not have.
19. ~~**The 26B-A4B's format.**~~ **Follows item 14, verified 2026-09-29:** Google publishes the 26B-A4B
    quantization-aware at Q4_0 (instruct only), and its GGUF stores the experts, the dense branch and attention as
    Q4_0 (`Gemma.md` §10.4). The model publishes in Q4_0; `PerGroupFp4<64>` is its fallback.

---

## 10. Relationship To Other Specs

- `ModelHandle.md` -- its capability sources (3.2) and protocol (3.4) are this matrix's grammar and
  capability rows; its Phase 2 closes section 3.3.
- `Deployment.md` -- the planner whose range section 1's third rule and row 3.4 hold quality to.
- `Qwen3.8.md`, `Gemma.md` -- each family's design of record; section 4 points into them. `Gemma.md` §10 is the
  26B-A4B's: its format, memory and bar (G5, G5b, G6).
- `MixtureOfExperts.md` -- the MoE path's design of record: the router, the expert bank, its kernels per format, and
  G5b's floor.
- `Notebooks/Gemma4MoE.md` -- the 26B-A4B's notebook, one phase per stage.
- `Gemma4Mtp.md` -- the design behind the MTP row.
- `Gemma4Modality.md` -- the design behind the image and audio rows, and G7.
- `PromptCaching.md` -- the prefix-reuse row.
- `TokenSampling.md` -- the device sampler every family uses.
