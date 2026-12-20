# Qwen 4 35B-A3B: the Supervisor Model and Expert Caching

**Status:** design, draft, 2026-12-19. Phases A and B done; phase C in progress (section 8). Written the day Todd chose
the model and its two storage
decisions; each statement is marked **decided** (Todd's words), **proposed** (Claude's, not taken up) or **open**.
Every figure is *measured* (with its source), *published* (another party's number, with its page) or *arithmetic*
(with its inputs). The model's facts were read from Hugging Face on 2026-12-19.

This document owns the 35B-A3B as Mila's supervisor: what the model is, how it fits Todd's machine, where its experts
and its n-gram table live, how the expert cache works, and the plan to build it. It does not redesign what other specs
own (section 3): the Qwen 4 architecture is `../Qwen4.md`'s, the router and stacked bank are `../MixtureOfExperts.md`'s,
and the supervisor's place among Mila's agents is `../Direction/DynamicDeployment.md`'s. A decision made here that
belongs to one of them is carried to it in the same change.

---

## 1. What it is for

- **Two roles** (*decided*, Todd, 2026-12-19): "Master is: best snappy model for interactive use. Supervisor: smarter,
  bigger, slower but non interactive; scheduled".
- **The supervisor is Qwen 4 35B-A3B** (*decided*): "the MoE changes are for coming for supervisor models that can run
  non-interactively. This will be qwen 4 35b a3b." It can be used as an agent too.
- **The master stays whole on its card** (*decided*): "The Gemma 4 26B A4b runs within the 16GB VRAM without any
  offloading or expert caching. The master must stay this way as it interacts with the user and must be 'snappy'".
  Expert caching is the supervisor's alone.
- **Rate is measured, not assumed away** (*decided*): "The supervisor runs non-interactively so the latency issue and
  decode rate should not be an issue (of course we will measure to see and then make the call)".
- **No Qwen 4 27B is assumed.** None is published; Todd, 2026-12-19: "The 35B MoE model will likely be the only one."

---

## 2. The model

Read 2026-12-19 from `Qwen/Qwen4-35B-A3B` (created 2026-12-03, Apache 2.0, commit `c93e56b8`): its `config.json`,
`generation_config.json`, model card and file list. The official `Qwen/Qwen4-35B-A3B-FP8` has the same architecture
with 128 x 128 block-scaled FP8.

| Field | Value | Note |
|---|---|---|
| `architectures`; `model_type` | `Qwen4MoeForConditionalGeneration`; `qwen4_moe` | `../Qwen4.md` was written from `qwen4_exp` (Flash-Next) |
| Saved by | `transformers` 5.26.0.dev0 | `qwen4_moe` is in the 5.27.1 release; its code is `qwen4_exp`'s (8, phase A) |
| Layers; width | 40; 2048 | `10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Qwen Sparse Attention -> MoE))` |
| Sparse attention | 16 query heads, 2 KV heads, head dim 256, 64 rotary dims | Indexer: 4 heads, 1 KV head, dim 128, budget 2048 tokens, compression 4 |
| Gated DeltaNet | 16 key heads, 32 value heads, dim 128, conv kernel 4 | State in FP32 (`mamba_ssm_dtype`) |
| Experts | 256 routed, top 8, plus 1 shared; width 512 | MoE on every layer; router aux loss 0.001 |
| Gated residual | 4 streams, rank 256 | `../Qwen4.md` 3.1 |
| N-gram embedding | ~20.5B parameters, before layer index 2 (`ple_layer_ids` [2], 1-based) | `ngram_vocab_size_base` 10,000,000; 16 heads of 128; 128 shards |
| Vocabulary; context | 248,320; 1,048,576 native | `tie_word_embeddings` false |
| MTP | 1 layer, full attention, "trained with multi-steps" | Out of scope here, as in `../Qwen4.md` |
| Vision tower | 27 layers, width 1152 | Out of scope |
| Parameters | "35B with 3B activated, plus 20B n-gram embedding and 2B MTP" | 56,823,261,843 in the files |
| Released format | BF16 (113.6 GB); Qwen's own FP8 (60.2 GB) | No QAT. BF16 is the format it was trained in |
| FP8 build | Routed experts at FP8 E4M3, 128 x 128 block scales; the n-gram table at FP8 with one per-tensor scale; everything else BF16 | Read from its `quantization_config` and index (8, phase A) |
| Thinking | `reasoning_effort`: `xhigh`, `high` (default), `low`, `off`; `preserve_thinking` on | `enable_thinking=False` is `off` |
| Sampling | Thinking: temperature 1.0, top_p 0.95, top_k 20. Not thinking: 0.7, 0.8, 20, presence penalty 1.5 | Measured at these (CLAUDE.md, *Measurement*) |

Not on the card: a tool-calling format, and the `transformers` version it requires.

---

## 3. What it reuses, and where it differs

| Spec | What it gives this model | What changes here |
|---|---|---|
| `../Qwen4.md` | The architecture and its formulas (3.1-3.6); phases 0 and 1 built; `GatedResidual` and `NgramEmbedding` built on CUDA | Its plan targets a 27B that does not exist. This model is the Qwen 4 Mila ports; its section 2 gains this model's column and section 10's questions 1-4 are closed from section 2 above |
| `../MixtureOfExperts.md` | `Router` and `RouterOp` (softmax over all, select, renormalize), the stacked bank, the grouped kernels; limits: top_k at most 16, the Q4_0 grouped prefill at most 256 experts | Section 8 calls expert residency an open axis; section 6 below is its first design, and the family-neutral part is carried back to section 8 |
| `../Direction/DynamicDeployment.md` 14 | The supervisor as a role, borrowing the master's card while the person is away, a disk tier | 9.7 (which model) is closed by section 1 |
| `../LayerSplit.md` 2 | The dev machine's links: 5060 Ti PCIe Gen5 x8, ~24 GB/s from host; 4070 Gen4 x4 through the chipset, ~6.5 GB/s (*measured*) | -- |
| `../Apps/AssistantMasterSession.md` 8.2 | Parked state in pinned host memory; disk waits for its 8.4 measurements | Unchanged |

---

## 4. Memory on DEV-BUILDER

DEV-BUILDER: RTX 5060 Ti 16 GB, RTX 4070 12 GB, 32 GB of host memory. *Arithmetic* throughout; Q4_0 is 4.5 bits a
weight (18 bytes per 32 weights).

| Term | Inputs | Result |
|---|---|---|
| One expert | 3 x 2048 x 512 = 3,145,728 parameters | 1.77 MB at 4.5 bits; 3.1 MB at FP8 |
| Expert bank | 40 layers x 256 x 3,145,728 | 32.2B parameters: 18.1 GB at 4.5 bits, 32.2 GB at FP8 |
| Experts a token reads | 40 x 8 routed | 1.0B parameters, 0.57 GB at 4.5 bits; plus 40 shared experts, always resident |
| N-gram table | 160,003,584 rows x 128 (published, ISTA-DASLab's card) | 20.5B: 41.0 GB BF16, 20.5 GB FP8, ~10-13 GB at 4 bits with scales |
| N-gram rows a token reads | 16 heads x one 128-wide row | 2 KiB at FP8; each row on its own 4 KiB page of the file unless rows cluster |
| Everything else | ~35B less the bank: attention, DeltaNet, shared experts, gated residual, indexer, embeddings, `lm_head` | ~2.8B: 5.6 GB BF16, ~3 GB mostly 8-bit |
| KV cache | 10 full-attention layers x 2 x 2 heads x 256 x 2 B | 20 KiB a token; 5 GiB at 262,144 tokens |
| DeltaNet state | 30 layers x 32 heads x 128 x 128 x 4 B | 60 MiB a sequence |

So, on this machine:

- **Not on one card.** The bank alone at 4.5 bits (18.1 GB) is more than the 5060 Ti holds.
- **On both cards, with no cache**: the bank at 4.5 bits plus the rest is ~21-24 GB of the 28 GB, with the n-gram
  table off the cards. This is the first configuration (8, phase C).
- **In host memory**: the bank at 4.5 bits (18.1 GB) and the table at FP8 (20.5 GB) together exceed 32 GB, which is why
  the table lives on the SSD (5.1).
- **The supervisor on one card with a cache**: on the 4070, ~4-6 GB of expert slots after the rest, the cache and
  workspace, about 2,300-3,400 of the 10,240 experts (22-33 %); borrowing the 5060 Ti, ~8-10 GB, 4,500-5,600 (44-55 %).
- **The cost of a miss**: a token whose experts all miss moves 0.57 GB: ~24 ms over the 5060 Ti's link, ~87 ms over the
  4070's. A prefill chunk touches nearly every expert, so streaming the bank once per chunk costs ~0.75 s or ~2.8 s,
  which bounds a 2,048-token chunk near 2,700 or 730 tokens a second from the link alone.

---

## 5. Decisions on storage

### 5.1 The n-gram table runs from the SSD

**Decided** (Todd, 2026-12-19): the table runs from the SSD; "I would start with FP8 and then measure FP4 to see if the
quality holds."

- **FP8 first, then FP4 measured.** Qwen's own FP8 build stores the table at FP8 with one scale for the whole
  table (2), so the FP8 starting point is Qwen's table as published. The quality of each is measured against the
  BF16 reference (8, phase C gate). No
  card publishes the effect of quantizing the table on its own: ISTA-DASLab's Q8_0 table is "not benchmarked", and the
  NVFP4 and MLX cards report only whole-model numbers (*published*, read 2026-12-19). So Mila's measurement isolates it:
  the same weights with the table at BF16, FP8 and FP4.
- **What others do** (*published*, model cards and serving recipes, 2026-12-19; figures for context, not a design source):
  ISTA-DASLab keeps it at BF16 or Q8_0, "memory-mapped from its file" on the SSD; ggml-org stores it at IQ4_NL and loads
  it "lazy ... from disk"; `mlx-community`'s oQ4e build stores it at affine 4-bit (12.8 GB) with an SSD option that
  "reads only the rows each token needs"; RadixArk's and NVIDIA's NVFP4 builds store it at FP8-E4M3; vLLM's recipe holds it in host
  memory by default (20.5 GB FP8); SGLang offers a file backend.
- **A memory-mapped file, read by row** (built in phase B). A token reads 16 rows, so the read is small; a prefill
  chunk of 2,048 tokens reads ~32,768 rows, each pulling a 4 KiB page unless rows cluster (4). The hash stays on the
  device; its ids come back to the host, which copies the rows they name from the mapping into a pinned staging
  buffer; the device copies them in and dequantizes them. The file holds `weight` [rows, 128] at FP8 E4M3 and
  `weight_scale`, one FP32 value: Qwen's own layout, so the converter copies Qwen's bytes unchanged
  (`EmbeddingTableResidency::File`, which only `NgramEmbedding` offers).
- **Decode reads its rows between replayed steps.** The host read cannot sit inside a replayed decode step (a decode
  step is a pure function of device memory, CLAUDE.md), and the ids for step t+1 are known only after step t's token.
  So decode is split: `prepareDecode()` runs outside the recording, hashing without advancing the history and copying
  the rows in; the recorded step hashes again, advancing the history and writing the same ids, and dequantizes. The
  preparation is idempotent, which the replay self-check needs, since it runs the pass twice. Phase C passes it to the
  network's `prepare` hook, which runs before every run of a replayed pass.
- **The host read is serial for now.** A prefill chunk's 32,768 row copies run on one thread; whether that bounds a
  2,048-token chunk is measured in phase C.
- **The page cache does the caching.** The OS keeps hot pages; Mila does not build a cache over the table until a
  measurement shows the page cache falls short.
- **On the Mac and Linux** the same file is memory-mapped the same way (`mmap`); on Windows, a file mapping. On the Mac
  the staging buffer is unified memory, with no copy to a device.

### 5.2 The experts live in pinned host memory, with a possible SSD tier

**Decided** (Todd, 2026-12-19): "most definitely pinned memory for the most part. There may be a SSD caching level. We
would need to measure and see the mem sizes".

- **Pinned host memory holds the whole bank** at the chosen format (18.1 GB at 4.5 bits); the device holds a resident
  subset (section 6). Pinned memory is wired: the OS does not page it out.
- **An SSD tier only if host memory cannot hold the bank** beside Windows, the app and parked states. Measured first:
  the free host memory with Mila Assistant and the master running, and the bank's size at each format.
- **What others publish** (*published*, 2026-12-19): SGLang's experimental 16 GB recipe keeps "32 of 256 routed experts
  per layer on the GPU" with a "24 GiB host RAM budget" for the rest, at 98-99 tokens a second decode, measured on a
  96 GB card standing in for a 16 GB one; "Validation on a physical 16 GB GPU is pending". No model card read gives
  expert offload numbers on a 16 GB card.
- **On the Mac**, memory is unified: there is no copy over a link, so the "cache" is only whether the bank fits in
  memory and how much of it is wired. Measured on a Mac with enough memory, which the 16 GB test Mac is not
  (`../Metal/MetalBackend.md`).

---

## 6. The expert cache (*proposed*, Claude's, not taken up)

The constraint that shapes it: **a decode step must be a pure function of device memory** (CLAUDE.md, *Quantization
Pipeline*; `../DecodeGraph.md`). A cache that reads the routing back to the host and then copies the missing experts
breaks replay, and the self-check turns replay off. So no host decision happens per token.

- **Slots and a map on the device.** Each layer has a number of device slots for experts. A device table maps each of
  the layer's 256 experts to a slot, or to its address in pinned host memory, which CUDA maps into the device's
  address space.
- **Decode reads where the expert is.** The grouped kernel reads a resident expert from its slot and a missing one
  straight from mapped pinned memory over the link. Nothing on the host runs per token, the weights never change, so
  the step replays. The cost of a miss is the link's rate (4).
- **The resident set changes outside the step.** Proposed first: a fixed set per layer, chosen from routing traces
  (section 7) and loaded at start, the `pinned-train` policy of the trace report. Then, if traces show drift over a
  task, a promotion pass between tasks or between turns. A promotion inside decode would be device work: a kernel that
  copies a hot expert into a slot and updates the table, which replay allows because it reads only device memory and
  constant host weights.
- **Prefill streams.** A chunk touches nearly every expert, so prefill copies each layer's bank to the device by the
  copy engine, double-buffered, as `../TieredKvCache.md` streams its host tier. Prefill is not replayed. Whether a
  prefill leaves the resident set alone (`--prefill bypass` in the report) is measured.
- **Where the format matters.** The bank's grouped kernels today run Q4_0 and FP4 (`../MixtureOfExperts.md` 7.6); a
  mixed resident-and-mapped read is a change to those kernels, the main new kernel work here.
- **Metal.** No link and no copy: the bank is in unified memory and the grouped kernel reads it in place. The design
  reduces to the bank fitting in memory (5.2).
- **Linux** is CUDA's design, built and tested in WSL.

---

## 7. Measuring routing

The slots are sized from traces of the supervisor's own work, not guessed. Branch `moe/expert-routing-trace` (not
merged) records each router's choice and replays traces through simulated caches; the report's policies (`lru`,
`lfu`, `pinned-train`, `pinned-lru`, `optimal` and others) and its link model apply here with this model's expert size.

- **Proposed: slimmed to Todd's rule on library API** (no public API exists for a diagnostic, 2026-09-15): the library
  gains only `Router` publishing `indices` beside `weights`; the recorder and the report move to `Lib/Tools`.
- **What to record:** supervisor-shaped tasks (long reads, tool output, scheduled summaries), thinking at the default
  effort, the default sampling; prefill and decode labelled.
- **What the report ranks by:** time per task, prefill included, before decode tokens a second, since nobody waits on
  the supervisor (*proposed*).

---

## 8. Plan

One variable at a time; each phase's gate is written before it runs. Every `Lib/Src` change is agreed before it starts.
Each phase is built and tested on Windows and on Linux in WSL; Metal follows each phase where a Mac can hold what it
tests, and where it cannot, the spec says so (CLAUDE.md, *Windows, macOS and Linux*).

**Phase A -- read and diff.** Read the model's `modeling_qwen4_moe.py` at the `transformers` that ships it and diff it
against `qwen4_exp` at 5.16.0, formula by formula. Extend the tiny reference with a `qwen4_moe` variant at this model's
shapes, scaled down. Run the converter's name map over the 35B-A3B's own index.
*Gate:* every tensor accounted for, consumed, moved to metadata or skipped (vision, MTP); each formula difference
listed; the phase 0 and 2 gates re-run against the new reference.

**Progress (2026-12-19).** Read at `transformers` 5.27.1, the first release that ships `qwen4_moe`:

- **Which FP8 checkpoint is used for what.** *Decided* (Todd): "I think we should use the 8bit hf model for the
  size". *Proposed* (Claude, not taken up): the FP8 build is the conversion source and the reference for the
  chassis check of phase C, where both engines run the same weights; BF16 stays the yardstick for the quality
  measurements, since FP8 carries its own error. One sample of Qwen's FP8 against BF16 would show whether FP8 can
  stand in for BF16 with that gap stated.
- **No formula changed.** `qwen4_moe` is `qwen4_exp` with new config defaults (indexer, MTP compatibility) and
  no modeling code of its own. `qwen4_exp` from 5.19 to 5.27.1, class by class: the QSA indexer is rewritten as
  vectorized code but selects the same `budget / ratio` complete blocks plus the open tail, pools and rotates
  the same way and scores the same way; the DeltaNet key-head repeat moved into the delta-rule kernels; the
  router, experts, gated residual, n-gram embedding and norms are unchanged. The rest is the `cache` rename,
  states kept for speculative decoding and packed-sequence handling for training.
- **The tiny reference re-run.** With the same seed, the 5.27.1 capture equals the 5.19 capture Mila's gates
  read: weights bit-equal, every n-gram id and embedding exact, every indexer selection equal, every other value
  within 1.13e-6 of FP32. The 5.16-to-5.19 step was not diffed; Mila's gates pass against the 5.19 capture.
- **What the tooling needed.** The indexer returns key indices by 5.27, where it returned a mask; the capture
  records both as `[query, key]`. The tiny reference's check that selection leaves the dense prefix's logits
  exactly unchanged fails by 1.2e-7 on 5.19 and 5.27.1 alike with torch 2.11: attention there is bit-equal and
  the difference first appears in the next MoE, where later tokens route to other experts. The check now
  requires every prefix query to select every key it sees, and the logits within 1e-5. `from_pretrained` in
  5.27.1 fetches Hub kernels by default; the gate passes `use_kernels=False`.
- **A tiny `a3b` variant**: `qwen4_moe`'s class with the 35B-A3B's n-gram padding of 512 rows, at a base where
  that padding binds. The two checkpoints differ from Flash-Next only in sizes (width, heads, experts,
  `hc_lowrank`, n-gram base and padding); structurally they are one model.
- **The name map.** Over the BF16 index, 1,102 tensors consumed or moved to metadata, 364 skipped, none
  unaccounted. Over the FP8 index, the converter now expands FP8 as it reads it (each expert's weight times its
  block scales, the table's shards times its one scale, as `transformers` computes them); 62,463 consumed or
  moved to metadata, 30,721 of them scales, 1,898 skipped. On the tiny `a3b` checkpoint rewritten in that
  layout, every expanded tensor equals `transformers`' own expansion and every other tensor the full-precision
  conversion.
- **The reference on a 32 GB machine** is `Tools/Converters/Qwen4/hf_qwen4_layer_stream.py`, the method of
  `../Qwen3.8.md` 8 as the Gemma 26B parity gate applies it: one decoder layer resident (~0.8B parameters),
  the n-gram table never loaded, only the rows the prompt's n-gram ids name read from the shards. It reads the
  BF16 files or Qwen's FP8 build, expanding FP8 by `transformers`' own expansion, so from the FP8 build it is a
  weights-only reference. Its self-test, on an eight-layer `qwen4_moe` model read from checkpoint files, is bitwise
  against the whole model from both layouts, and dropping sparse selection or the PLE diverges. The stacked
  BF16 expert layout passes straight to the module's parameters and is not in the self-test.
- **The layer stream on the real weights** (2026-12-19, Qwen's FP8 build, BF16 compute on the 5060 Ti): all 40
  layers of a 41-token prompt in 121 s, one layer resident. The prompt is one user turn through the model's own
  template, which adds the system line "Reasoning effort is set to high" and opens a think block; the reference's
  first token is "The" at logit 29.0, the next 18.1. The reference is kept at
  `D:\Claude\qwen4moe\qwen4_35b_a3b_fp8_ref.bin` for phase C's per-layer check.
- **The tokenizer is not at the top of the FP8 build.** Its `tokenizer.json`, vocabulary, merges and chat template
  are in a `tokenizer-compat/` folder; the top level has a `tokenizer_config.json` and processor configs only. Phase G's
  packaging reads it from there.

**Phase B -- the components dense attention needs.** `PerLayerEmbedding` (`../Qwen4.md` 9, phase 2.3), with the
n-gram gather from a memory-mapped file (5.1). The indexer and sparse attention wait: below 2,051 tokens dense
attention equals sparse attention exactly (`../Qwen4.md` 9, phase 4).
*Gate:* `../Qwen4.md`'s phase 2 gate for `PerLayerEmbedding`, with the table read from a file.

**Progress (2026-12-19).** `PerLayerEmbedding` is built with its CUDA operation at FP32 and BF16, and `NgramEmbedding`
reads its table from an FP8 file (5.1):

- **`PerLayerEmbedding`** composes the n-gram embedding, the key and value projections, the three grouped
  unit-offset norms and the dilated depthwise convolution; its own operation is the gate (the per-stream score, its
  signed square root and sigmoid) and the closing `G + silu(conv)` added to the stream. Against the tiny reference at
  both prefill chunks and every decode step its worst error is 0.077 of the FP32 tolerance (1e-5 absolute plus 1e-5
  relative) and 0.32 of BF16's (3e-2 plus 3e-2). Its decode under replay equals a called decode at every later token.
- **The table from its file** gives bit for bit what the same dequantized values give on the device, at every prefill
  and decode step, for the n-gram embedding alone and inside `PerLayerEmbedding`, and under replay with
  `prepareDecode()` between replays. Preparing twice changes nothing. A table not at FP8, without its scale, or of
  another shape is refused.
- **The converter** writes each table at FP8 to `ngram_table.tf_layer_<i>.safetensors` with `--ngram-table-files`,
  a shard at a time in numeric order and padded, never held whole; Qwen's FP8 bytes and scale are copied, a BF16
  table is quantized onto one scale (absolute maximum over 448). On the tiny checkpoint it decodes to within E4M3's
  rounding of the reference table. On the 35B-A3B's FP8 build it writes the table, 160,003,584 rows by 128 (19.07
  GiB, no padding needed), in 28 s; 640 rows sampled across the 128 shards equal Qwen's bytes and the scale is Qwen's.
- **Mutation-checked:** the gate without its signed square root fails both precisions' gate; a dequantize that
  drops the scale fails every file-table equality test.
- **Platforms.** Built and tested on Windows on both cards, and on Linux in WSL on the 5060 Ti with the same errors
  (the WSL build is sm_120 alone, so it does not run on the 4070). The Metal
  operations for `GatedResidual`, `NgramEmbedding` and `PerLayerEmbedding` do not exist yet, so none of Qwen 4 runs on
  the Mac; they are phase C's on the Mac, and the 16 GB test Mac cannot hold the model (5.2).

**Phase C -- the chassis, correct, with no cache.** `Qwen4Config`, the blocks over the four-stream state, the
transformer and `Qwen4Model` with `planDeployment` and `load`; the MoE feed-forward through `Router` and the bank, with
the shared expert's sigmoid gate. Split across both cards, experts at 4.5 bits, the table at FP8 on the SSD.
*Gate:* the tiny reference's logits at prefill and each decode step; on the real checkpoint, per-layer parity against
the BF16 reference at contexts of at most 2,051 tokens; KL divergence of the next-token distribution against BF16 with
the table at BF16, FP8 and FP4, everything else fixed. The reference, 113.6 GB at BF16 and 60.2 GB at FP8, more than this
machine holds, runs layer by layer (`hf_qwen4_layer_stream.py`, phase A progress).

**Build order** (2026-12-20, Todd: "Yes, start phase C"), each step tested before the next:

1. **`Router` with Qwen's chain.** `Router` composes Gemma's chain (an unscaled norm, a learned `scale`, a
   `per_expert_scale` on each weight); Qwen's is the bare projection, softmax over all experts, top-k, renormalized
   (`../Qwen4.md` 3.5). `RouterConfig::withLearnedScales( false )` drops the norm and both vectors; `RouterOp`
   already selects in Qwen's order.
2. **The shared expert's gate**, `y = routed + sigmoid( x . w ) * shared( x )`, one scalar a token. No operation
   broadcasts a per-token scalar over a row, so this is a new component with a CUDA operation:
   `SharedExpertGate`, one parameter `weight` [1, H], the dot product, sigmoid and sum in one kernel.
3. **`Qwen4Config`**, read from the converter's metadata (`architecture` `qwen4`).
4. **`Qwen4FeedForward`**: the router, the bank (SwiGLU experts, `TExpertQuantization`), the shared expert as a
   `GatedMLP`, and its gate. Its gate is its output against the capture's `layer<i>.mlp`.
5. **The two blocks**, `Qwen4DeltaNetBlock` and `Qwen4AttentionBlock`: the gated residual read, the mixer, the
   inject, then the same around the feed-forward, over the `n * H` stream. The mixers are Qwen 3.8's components
   (`GatedDeltaRule`, `CausalConv1d`, `Gqa`, `Rope`, `AttentionOutputGate`) wired again, since the 3.8 blocks hold
   theirs beside a dense feed-forward and a single-stream residual (`../Qwen4.md` 6). The DeltaNet gate is sigmoid.
6. **`Qwen4Transformer`**: the embedding repeated into the streams, `PerLayerEmbedding` before its layer, the
   blocks, the read-only final mixer and `lm_head`. *Gate:* the tiny reference's `dense.logits` at a whole prefill,
   at the capture's two chunks and at each decode step (8.3 of `../Qwen4.md`), FP32 and BF16; decode under replay.
7. **`Qwen4Model`**, `planDeployment` and `load`, and the per-layer parity on the real checkpoint, one layer
   resident at a time as the reference runs.

*Progress* (2026-12-20). Steps 1, 2, 4, 5 and 6 are built and tested in FP32 and BF16, Windows only so far: steps 1
and 2 on the 5060 Ti, steps 4 to 6 on both cards.
- **Step 1.** The bare router holds `.proj` alone and binds a buffer of ones where the selection reads
  `per_expert_scale`, so `RouterOp` is unchanged. It refuses `scale` and `per_expert_scale`, and saves the projection
  alone. Its weights are the renormalized softmax of `x . W` to float rounding. Gemma's router reference at layer 5 is
  unchanged.
- **Step 2.** `SharedExpertGate` (`OperationType::SharedExpertGateOp`) matches its definition, computed on the host in
  double, to float rounding, and to one bfloat16 step in BF16.
- **Step 3, the geometry.** `Qwen4Config` (`Components/Transformers/Qwen4/`) holds the geometry with no published
  defaults, so an unset field is refused. It holds each per-layer embedding's n-gram config whole, and gives the
  residual, final-mixer, router, bank and gate configs. Tested on the tiny model's geometry.
- **Not yet done: reading the geometry from the weights.** `WeightsReader` parses metadata into the fixed
  `WeightsMetadata` struct by string search. That cannot carry Qwen 4's per-layer keys
  (`ple_layer_<i>_multipliers`, ...) or its lists (`full_attention_layers`, `ple_layers`). Two ways:
  - grow the struct again, with a map for the per-layer keys;
  - have the reader keep the parsed metadata object, so a family's config reads its own keys.

  Todd's call (*open*). Until then a test builds the config by hand.
- **Step 4.** `Qwen4FeedForward` (`Components/Transformers/Qwen4/`) is the component `ffn` with the converter's children
  `router`, `experts`, `shared` and `shared_gate`; the router reads the gated residual's output with no norm between.
  `TExpertQuantization` is the bank's alone: the shared expert, the router and the gate stay at the activation
  precision, the first plan of 9.2. Against the capture's `layer<i>.mlp`, at every layer, both prefill chunks and
  every decode step, its worst error is 0.005 of the FP32 tolerance (1e-5 absolute plus 1e-5 relative) and 0.22 of
  BF16's (3e-3 plus 3e-2). BF16's absolute term is smaller than the stream tests' 3e-2 because this output is small
  (largest 0.12): at 3e-2 a shared gate stuck at one half passed. Mutation-checked: that gate, the shared expert
  dropped, the gate fixed at one, and gate and up swapped in the shared expert or in the bank each fail both
  precisions by 9 times the tolerance or more. A decode step under replay equals a called one at every later token.
- **Step 5.** `Qwen4DeltaNetBlock` and `Qwen4AttentionBlock` (`Components/Transformers/Qwen4/`) take the `n * H`
  stream and return it, with the converter's children: `attn_residual`, the mixer's own, `mlp_residual` and `ffn`.
  A block takes its layer index, and on a layer with a per-layer embedding holds it as `ple`, the converter's name.
  The block builds and counts the embedding but does not run it: the embedding reads the token ids, so the network
  runs it before the block's step (step 6). The attention block attends densely and loads no `indexer`, which is
  phase D's. The gate reads the converter's own weights file and the capture's `layer<i>.input` and
  `.output` (the embedding's output added at layer 1):
  - **DeltaNet layers 0 to 2:** every row of both prefill chunks and every decode step, so the recurrent state and
    the convolution windows carry through all 32 positions. Worst error 0.07 of FP32's tolerance and 0.56 of BF16's.
  - **Attention layer 3:** the capture ran Qwen's sparse attention. The rows whose query kept every key it sees (11,
    read from the capture's `indexer.selected`) are gated against it: 0.03 of FP32's tolerance and 0.65 of BF16's.
    Every row of the two chunks and the decode steps is gated against one prefill of all 32 positions: 0.02 and 0.44.

  The FP32 tolerance is 1e-5 absolute plus 1e-5 relative. BF16 has one pair for each block: 2e-2 plus 2e-2 for the
  DeltaNet and 8e-3 plus 8e-3 for attention. The stream tests' 3e-2 plus 3e-2 let a residual with `fc_up` zeroed
  pass the attention block, because the relative term is scaled to a stream that mostly passes straight through.
  The DeltaNet's BF16 error is about twice the attention's, so one pair cannot serve both.

  Mutation-checked:
  - `norm_gate` offset by one, `q_norm` and `k_norm` offset by minus one, the output gate's rows of `fc_qkv_proj`
    zeroed, `fc_in_proj_z` zeroed, `A_log` zeroed, `conv_v` zeroed, and the wrong RoPE theta each fail FP32 by 11,000
    times its tolerance or more, and BF16 by 13 times or more.
  - Either residual's `fc_inject` zeroed, or the attention residual's `fc_up` zeroed, fail FP32 by 980 times or more.
    In BF16 they fail by 1.4 times or more (attention) and 2 times or more (DeltaNet).

  The BF16 multiples were measured at 3e-2 plus 3e-2 and scaled to these pairs, which is exact, since both terms
  scale together.

  The DeltaNet's state copied out after a chunk and copied back in repeats the next chunk bit for bit. A decode step
  of each block under replay equals a called one at every later token. Each block's predicted parameter and state
  bytes equal what its build allocates.
- **Step 6.** `Qwen4Transformer` (`Components/Transformers/Qwen4/Qwen4.ixx`): `temb`, the embedding repeated into the
  streams, each layer's `ple` then its block, the read-only `final_mixer` and `lm_head`. Qwen 4 has no final norm: the
  final mixer's norm is the head's. The repeat is a new tensor op, `repeat`, beside `split`; on CUDA it is one pitched
  device copy per stream, which a CUDA graph records. The network reads past the file's `indexer.*`, phase D's, and
  refuses any other name it does not hold. Against the tiny reference's `dense.logits` (HuggingFace's run with the
  indexer's budget lifted, so dense):
  - every one of the 32 positions, each the last of a prompt prefilled from 0, in one chunk and at the capture's chunk
    of 13, so every prompt past 13 tokens crosses a chunk boundary;
  - the capture's two chunks, then each of the 8 decode steps.

  Worst logit error: FP32 1.8e-6 (bound 1e-4); BF16 0.037, relative L2 0.040 (bounds 0.1 and 0.1). Every gross
  wiring fault tried moves the logits by 1.0 or more in both precisions: the embedding's value projection zeroed, its
  n-gram table zeroed, its convolution zeroed, the final mixer's norm offset by one. The final mixer's `fc_up` zeroed
  moves them by 0.043, inside BF16's own error; FP32 fails it at 430 times its bound. A top-token check is not part of
  the BF16 gate: at position 15 the reference's top two logits differ by 0.0007.

  Decode under the network's replay stays on, and each step equals a called network's bit for bit. Its self-check
  runs a step twice from the same state, so the n-gram history is held and put back with the DeltaNet states:
  `NgramEmbedding` and `PerLayerEmbedding` gained the snapshot `CausalConv1d` has. With the history's restore taken
  out, replay turned itself off and every logit from position 26 on was wrong. The network's predicted memory equals
  what its build allocates.

  The converter now names the n-gram table `tf_layer_<i>.ple.ngram.weight`, the component's own name, which `../Qwen4.md`
  deferred to the network; the tiny model was converted again.
- **Not yet done in step 6.**
  - The n-gram table in its file. A decode step then needs host work before it, outside the recorded step
    (`prepareDecode`), and `LanguageModelNetwork::decode` gives a family no hook there. That is a change to the
    network base, step 7's to propose.
  - Rewind, a saved position and the log-likelihood path, which `../Qwen4.md` phase 5 extends to the per-layer
    embedding's state.
  - A network's `resetKvCache` leaves the attention refusing the next prefill, in every family. Filed in
    `Issues/Untriaged.md`; the test builds a network per prompt.
- **Not yet done: the platforms.** The shared expert's gate and `repeat` have no Metal operation; Metal and Linux are
  phase C's to finish before it is done.

**What the whole model on the cards needs.** The bank at 4.5 bits does not fit one card (4), and the split across
both cards (`../LayerSplit.md`) is designed but not built: no stage, placement or boundary exists in `Lib/Src`. The
per-layer parity needs neither, since it holds one layer at a time. The KL measurements against BF16 need the
whole model's logits; they can also run one layer at a time, or wait for the split or the expert cache (phase F).
Which is Todd's call (*open*).

**Phase D -- sparse attention in the network.** The indexer and sparse decode, then sparse prefill (`../Qwen4.md` 9,
phase 5).
*Gate:* `../Qwen4.md` phase 5's gate on the real checkpoint beyond 2,051 tokens, and the replay self-check on the full
network.

**Phase E -- routing, and the memory sizes.** Record traces (7); measure free host memory with Mila Assistant and the
master running, and the bank's size at each format.
*Gate:* none; the report and the sizes decide phase F's slots and whether an SSD tier is needed.

**Phase F -- the cache.** The supervisor on one card, the bank in pinned host memory, slots sized from phase E.
*Gate:* logits equal phase C's with every expert resident, then with the cache on (the cache changes where weights are
read from, not what is computed); decode replays. Then time per task on supervisor tasks, on the 4070 and borrowing the
5060 Ti. Todd makes the call.

**Phase G -- the product.** The precision plan and export through `Tools/ExportArtifact`; the footprint in
`MemoryStats` and `planDeployment` (the bank's host bytes, the slots, the table's file); `reasoning_effort` and
`preserve_thinking` in the protocol; the supervisor's place in Mila Assistant (`../Direction/DynamicDeployment.md`).

---

## 9. Open decisions

1. **Experts' format.** At most ~4.5 bits fits host memory (4). Three arms, each measured by KL divergence against
   BF16 (phase C's gate): Q4_0, Mila's FP4, and NVIDIA's NVFP4 experts (*decided*, Todd, 2026-12-20: "add NVFP4 to
   the spec"). Phase C runs on the formats Mila already has; the comparison follows it.
   - **NVIDIA's build** (`nvidia/Qwen4-35B-A3B-NVFP4`, posted 2026-12-14, Apache 2.0, post-training quantization with
     Model Optimizer): the routed experts at NVFP4, W4A4 (E2M1 in blocks of 16, an E4M3 scale per block, an FP32
     scale per tensor, a static input scale); the n-gram table at FP8 with one scale, Qwen's layout, alone in its
     first shard (20.48 GB); everything else BF16; 46.88 GB in all. At `reasoning_effort` `xhigh` and the thinking
     sampling, its six benchmarks match BF16 (GPQA Diamond 86.70 against 86.53, Terminal-Bench 2.1 85.67 against
     83.71) (*published*, its card, read 2026-12-20). No KL divergence is published.
   - **Why it is an arm.** Its experts were calibrated from BF16, where a Q4_0 or FP4 bank converted from Qwen's FP8
     build is quantized twice. At 4.5 bits a weight (arithmetic: 4 + 8 / 16) it is the bank size section 4 assumes.
   - **What Mila would run.** NVFP4 weights with BF16 activations (W4A16), decoded in the bank's kernels, so the
     same weights run on the 4070, the 5060 Ti and Metal. FP4 activations need Blackwell's FP4 tensor cores, so W4A4
     would run on the 5060 Ti alone; it is not proposed. W4A16 is not the configuration NVIDIA evaluated, so its card's
     scores do not carry over: the arm is measured like the others.
   - **What it needs.** NVFP4 as a weight policy, the sibling of `PerGroupFp4` that `../MixtureOfExperts.md` 7.1
     plans, its scales carried as companion tensors, and the bank's decode and grouped prefill kernels reading it:
     `Lib/Src` work, agreed before it starts. Only the expert shards (2-4, ~26.4 GB) are needed if the table equals
     Qwen's bytes.
   - Published comparisons for scale: bartowski's Q4_K_M has a mean KL divergence of 0.059 against BF16 and
     kenwaylabs' all-NVFP4 build 0.108, falling to 0.053 with attention, linear attention and the shared expert at
     FP8 (*published*, model cards, 2026-12-19).
2. **What is held at higher precision.** Every card read keeps the router and the gated residual high, most keep the
   indexer, the shared expert and attention at 8 bits or more. NVIDIA's and Qwen's own builds quantize only the routed
   experts and the n-gram table, everything else BF16; with the bank in host memory (4) that costs ~5.6 GB of device
   memory (arithmetic, section 4), so it is the first plan measured. Mila's roles are `../Qwen4.md` 10's question 6.
3. **The n-gram gather and replay** (5.1): built between replayed steps in phase B; the network's wiring is phase C's.
4. **The resident set**: fixed from traces, or promoted between tasks (6).
5. **An SSD tier for experts** (5.2), after phase E.
6. **The reference on a 32 GB machine**: layer by layer (phase A progress); open is only whether the FP8 build
   stands in for BF16 in the quality measurements.
7. **MTP.** Out of scope as for 3.8; every published speed uses it, so it is a later question for decode rate.
8. **Family placement**: `../Qwen4.md` 6 proposes a `Qwen4` family beside `Qwen`; unchanged.

---

## 10. Sources

- `Qwen/Qwen4-35B-A3B`: `config.json`, `generation_config.json`, `README.md`, the API's file list; `Qwen/Qwen4-35B-A3B-FP8`
  likewise. Read 2026-12-19.
- Model cards read 2026-12-19, for published sizes, quality and storage: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`,
  `bartowski/Qwen4-35B-A3B-GGUF`, `ggml-org/Qwen4-35B-A3B-GGUF`, `unsloth/Qwen4-35B-A3B-GGUF`,
  `RadixArk/Qwen4-35B-A3B-NVFP4`, `kenwaylabs/Qwen4-35B-A3B-NVFP4`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`.
- `nvidia/Qwen4-35B-A3B-NVFP4`: `README.md`, `config.json`, `hf_quant_config.json`, `model.safetensors.index.json`.
  Read 2026-12-20.
- Serving recipes the model card links: `recipes.vllm.ai/Qwen/Qwen4-35B-A3B`,
  `docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B`. Read as published figures; no engine's source was read
  (CLAUDE.md, *Sources*).
