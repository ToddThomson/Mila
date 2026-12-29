# Lib/Tools/Converters

Converts pretrained model weights and tokenizer assets from HuggingFace to Mila binary format.

## Structure

```
Converters/
  common.py          — shared writers and the HF -> Mila tensor name maps
  unicode_classes.py — writes the character classes the tokenizer splits by into Lib/Src; needs a Python with Unicode 16 (3.14)
  Gpt2/
    convert_weights.py
    convert_tokenizer.py
  Llama/
    convert_weights.py    — Llama 3.1 (8B) and Llama 3.2 (1B, 3B)
    convert_tokenizer.py
  Gemma/
    convert_weights.py    — Gemma 4 12B (dense) and 26B-A4B (mixture of experts)
    convert_tokenizer.py
  Qwen/
    convert_weights.py    — Qwen 3.8 27B (hybrid DeltaNet / full-attention stack)
    convert_tokenizer.py
  Qwen4/
    convert_weights.py    — Qwen 4 (qwen4_exp, qwen4_moe), BF16 or Qwen's FP8 checkpoint; a skeleton until the chassis exists
    convert_drafter.py    — the checkpoint's draft head (mtp.*) and its Q4_0 copy of lm_head, a file of its own beside the weights
    convert_image.py      — the checkpoint's vision tower (model.visual.*), a file of its own beside the weights
    hf_qwen4_vision_tower_reference.py — what that tower makes of four images in HuggingFace, for its test
    hf_qwen4_image_resize_reference.py — the grid and a hash of the pixels HuggingFace makes of drawn pictures, for Qwen 4's image preparation
    hf_qwen4_tiny_reference.py
    hf_qwen4_tiny_image_reference.py — the tiny model on a prompt with two images, after hf_qwen4_tiny_reference.py
    tiny_draft_head_reference.py
    tiny_packed_files.py
    packed_weights.py     — which tensors Q4_0 and Q8_0 pack, and the packing, for the two files above that store them
    hf_qwen4_layer_stream.py
    qwen4_phase0_gate.py
```

## Setup

Requires Python 3.10 or newer (validated on 3.14.5). PyTorch and Transformers publish
wheels per Python minor version and can lag brand-new releases — if `pip install` cannot
find a torch wheel for your interpreter, create the venv with a slightly older minor
(e.g. 3.12).

Run once from the `Converters/` root directory:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU-accelerated PyTorch is not required — conversion runs on CPU. If you prefer a CUDA wheel, substitute the appropriate index URL in `requirements.txt` for your platform and CUDA version.

All scripts are run from the `Converters/` root with the virtual environment activated. Running from the root ensures `common.py` is on the Python path without any additional configuration.

---

## GPT-2

```powershell
python Gpt2/convert_weights.py --model gpt2 --output <weights-dir>/gpt2/gpt2_small_fp32.bin
python Gpt2/convert_weights.py --model gpt2-medium --output <weights-dir>/gpt2/gpt2_medium_fp32.bin
```

| Option | Values | Default |
|---|---|---|
| `--model` | `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` | required |
| `--output` | path to write `.bin` file | required |
| `--dtype` | `float32`, `float16`, `bfloat16` | `float32` |

---

## Llama

Llama models are gated on HuggingFace. Accept Meta's license agreement and authenticate before running:

```powershell
hf auth login
```

### Supported models

| Model | Parameters |
|---|---|
| `meta-llama/Llama-3.2-1B` | 1B base |
| `meta-llama/Llama-3.2-3B` | 3B base |
| `meta-llama/Llama-3.2-1B-Instruct` | 1B instruct |
| `meta-llama/Llama-3.2-3B-Instruct` | 3B instruct |
| `meta-llama/Llama-3.1-8B` | 8B base |
| `meta-llama/Llama-3.1-8B-Instruct` | 8B instruct |

Run the tokenizer conversion first, then the weights. The tokenizer binary is shared across all Llama 3.x variants — it only needs to be converted once.

```powershell
# Tokenizer (shared across all Llama 3.x variants)
python Llama/convert_tokenizer.py --model meta-llama/Llama-3.2-3B-Instruct --output <weights-dir>/llama/llama_tokenizer.bin

# Llama 3.2
python Llama/convert_weights.py --model meta-llama/Llama-3.2-1B-Instruct --output <weights-dir>/llama/llama32_1b_instruct_bf16.bin
python Llama/convert_weights.py --model meta-llama/Llama-3.2-3B-Instruct --output <weights-dir>/llama/llama32_3b_instruct_bf16.bin

# Llama 3.1 8B — load in bf16 to stay within host RAM; ~16 GB required
python Llama/convert_weights.py --model meta-llama/Llama-3.1-8B-Instruct --output <weights-dir>/llama/llama31_8b_instruct_bf16.bin
```

| Option | Values | Default |
|---|---|---|
| `--model` | any supported model name above | required |
| `--output` | path to write `.bin` file | required |
| `--dtype` | `float32`, `bfloat16` | `bfloat16` |

> **Llama 3.1 8B note:** `tie_word_embeddings=False` — `lm_head.weight` is a separate tensor and is written directly. Llama 3.2 1B/3B tie embeddings; the converter handles both cases automatically.

---

## Gemma

Gemma 4 is Apache 2.0 and ungated — no authentication step.

> **Requires a recent transformers.** Gemma 4 is the `gemma4_unified` architecture, which older
> `transformers` releases do not recognize. Validated on **5.12.1**; upgrade if a load fails with an
> unknown/`gemma4` model type: `pip install -U "transformers>=5.12.1"`.

Targets are the Gemma 4 text chassis, dense and mixture of experts. The 5:1 sliding/global layer
interleave, decoupled `head_dim`, K=V global layers, GeGLU FFN, sandwich norm, QK-norm and the routed
feed-forward are all read from `config.json`, so the converter adapts to the geometry rather than
hardcoding it. Its image and audio tensors are skipped: each model's image input is a file of its own (`convert_image.py`).

### Supported models

| Model | Parameters |
|---|---|
| `google/gemma-4-12b` | 12B base |
| `google/gemma-4-12b-it` | 12B instruct |
| `google/gemma-4-12B-it-qat-q4_0-unquantized` | 12B instruct, quantization-aware for Q4_0 -- the source of the Q4_0 build |
| `google/gemma-4-26B-A4B` | 25.2B base, 8 of 128 experts per token (48.1 GiB checkpoint) |
| `google/gemma-4-26B-A4B-it` | 25.2B instruct, 8 of 128 experts per token (48.1 GiB checkpoint) |
| `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` | 25.2B instruct, quantization-aware for Q4_0 -- the source of the Q4_0 build (51.6 GB) |

```powershell
# Tokenizer (shared across Gemma 4 variants)
python Gemma/convert_tokenizer.py --model google/gemma-4-12b-it --output <weights-dir>/gemma/gemma_tokenizer.bin

# Gemma 4 12B
python Gemma/convert_weights.py --model google/gemma-4-12b-it --output <weights-dir>/gemma/gemma4_12b_it_bf16.bin

# Quantization-aware sources: convert, then ExportArtifact --quantization q4_0 (Specifications/Dnn/Quantization/Quantization.md, Q4_0).
# The 26B-A4B is used only in its quantization-aware form.
python Gemma/convert_weights.py --model google/gemma-4-12B-it-qat-q4_0-unquantized --output <weights-dir>/gemma/gemma4_12b_it_qat_bf16.bin
python Gemma/convert_weights.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized --output <weights-dir>/gemma/gemma4_26b_a4b_it_qat_bf16.bin

# Google's draft model for each, its output head at six bits as a package carries it, then ExportArtifact --transcode for the
# .safetensors. Without --head it is BF16 as shipped, which Tools/Drafting compares
python Gemma/convert_drafter.py --model google/gemma-4-12B-it-qat-q4_0-unquantized-assistant --head int6 --output <weights-dir>/gemma/gemma4_12b_it_qat_drafter_int6_head.bin
python Gemma/convert_drafter.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant --head int6 --output <weights-dir>/gemma/gemma4_26b_a4b_it_qat_drafter_int6_head.bin

# Each model's image input, a file of its own (BF16: 100 MB, and 1.15 GB for the 26B's vision tower), then ExportArtifact --transcode for the .safetensors
python Gemma/convert_image.py --model google/gemma-4-12B-it-qat-q4_0-unquantized --output <weights-dir>/gemma/gemma4_12b_it_qat_image_bf16.bin
python Gemma/convert_image.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized --output <weights-dir>/gemma/gemma4_26b_a4b_it_qat_image_bf16.bin
```

| Option | Values | Default |
|---|---|---|
| `--model` | any supported model name above, or a local checkpoint directory | required |
| `--output` | path to write `.bin` file | required |
| `--dtype` | `float32`, `bfloat16` | `bfloat16` |
| `--max-layers` | convert only the first N layers — a structural smoke test, **not a model** | all |

> **This converter streams.** Shards are read one tensor at a time and written through
> `MilaStreamingWeightWriter`, so host RAM never holds the model — the 26B checkpoint is 48 GiB against
> 31.8 GB of host RAM. Every checkpoint tensor is accounted for as consumed or explicitly skipped,
> declared shapes are checked against the geometry the config implies before any data is written, and
> a config the chassis cannot represent (per-layer inputs, shared KV layers, a non-periodic layer
> pattern) is refused. On a dense model the output is byte-identical to the `from_pretrained`
> converter this replaced.

**Four Gemma-specific transforms:**

1. **Embedding scale** — HF multiplies embedded hidden states by `sqrt(hidden_size)` at runtime, and so
   does Mila (`TokenEmbeddingConfig::embedding_scale`), so the table is written **raw**. With
   `tie_word_embeddings` (the Gemma 4 default) the `lm_head` blob is omitted entirely and
   `GemmaTransformer` aliases the shared table at load time.
2. **Raw RMSNorm weights** — Gemma 4's RMSNorm computes `x_norm * weight` (Gemma 3's was
   `x_norm * (1 + weight)`), and Mila runs every Gemma norm at unit offset 0, so every norm weight is
   written **raw** — byte-identical to the HF checkpoint and directly comparable against it.
3. **K=V global layers** — the 1-in-N global (full-attention) layers share K=V and have no `v_proj`, so
   their fused QKV blob is `[Q | K]` only; the sliding layers are the usual `[Q | K | V]`.
4. **Mixture of experts** — the always-on dense branch is written under `mlp`, where the routed block
   delegates it. The expert bank ships stacked and is written as-is (`gate_up_proj` gate first), the
   router's `proj.weight`, `scale` and `per_expert_scale` are written raw, and `per_expert_scale` is
   **not** folded into `down_proj`.

> **Tokenizer:** `convert_tokenizer.py` writes the Gemma vocabulary in the shared Mila tokenizer binary
> format (same layout as the Llama tokenizer). Gemma uses a SentencePiece tokenizer (262K vocab) with
> `▁` (U+2581) spaces and byte fallback, so the Mila *runtime* loader (`BpeVocabulary::loadGemma`, with a
> SentencePiece pre-tokenization) is the piece that makes it usable end-to-end. The binary does not mark
> which pieces are special, so the loader names `tokenizer.json`'s 24 added tokens itself.
> `Lib/Tests/Data/Tokenizers/Bpe/BpeTokenizer.Gemma.cpp` holds it to HuggingFace's ids on agentic text --
> indentation, runs of spaces and the tool-call delimiter `<|"|>` -- which a single-spaced sentence, the
> check the script prints, cannot catch.
> **Convert it from `google/gemma-4-12b-it`**, for every Gemma 4 model: on 2026-10-30 Google took 239 merges out of that
> repository's `tokenizer.json`, whose 210 tokens the models never learned, and the quantization-aware repositories and the
> 26B-A4B's still had them on 2026-12-27. The files are otherwise the same.

---

## Qwen

Qwen 3.8 is Apache 2.0 and ungated — no authentication step.

> **Requires a recent transformers** for the reference implementation the conversion is checked
> against (`models/qwen3_5/`). Validated on **5.12.1**.

Target is **Qwen 3.8 27B**, text only: the 64-layer stack interleaving three Gated DeltaNet layers per
full-attention layer (`full_attention_interval: 4`). The vision tower and the MTP draft head are out of
scope for this chassis and are skipped at the checkpoint index.

### Supported models

| Model | Parameters |
|---|---|
| `Qwen/Qwen3.8-27B` | 26.9B text (51.8 GiB checkpoint) |

```powershell
# Tokenizer — reads tokenizer.json only; no weights are downloaded
python Qwen/convert_tokenizer.py --model Qwen/Qwen3.8-27B --output <weights-dir>/qwen/qwen38_tokenizer.bin

# Qwen 3.8 27B — streams shard by shard; host RAM never holds more than one tensor
python Qwen/convert_weights.py --model Qwen/Qwen3.8-27B --output <weights-dir>/qwen/qwen38_27b_bf16.bin

# Structural smoke test — the first 4 layers (3 DeltaNet + 1 full attention)
python Qwen/convert_weights.py --model Qwen/Qwen3.8-27B --max-layers 4 --output <weights-dir>/qwen/qwen38_27b_l4_bf16.bin
```

| Option | Values | Default |
|---|---|---|
| `--model` | `Qwen/Qwen3.8-27B`, or a local checkpoint directory | required |
| `--output` | path to write `.bin` file | required |
| `--dtype` | `float32`, `bfloat16` | `bfloat16` |
| `--max-layers` | convert only the first N layers — a structural smoke test, **not a model** | all |

> **This converter streams, and it has to.** The checkpoint is 51.8 GiB against 31.8 GB of host RAM, so
> `from_pretrained` — which the GPT-2 and Llama converters use — cannot run at all. Shards are read through
> safetensors mmap one tensor at a time, and the output goes through `MilaStreamingWeightWriter`, whose
> index is declared from the checkpoint's own shard headers before any tensor data moves. Output is
> ~54 GB at `bfloat16`.

**Four Qwen-specific transforms**, each a contract stated in the consuming block's header:

1. **De-interleave `q_proj`.** `attn_output_gate` makes the query projection double width, and the
   checkpoint stores it interleaved per head, `[q_h0 | gate_h0 | q_h1 | gate_h1 | ...]`.
   `QwenAttentionBlock` takes `[query | gate | key | value]` with query and gate as **contiguous
   halves**, so the query half is de-interleaved before the three sources concatenate.
2. **Split `in_proj_qkv`** `[10240, 5120]` into `[q|k]` at 4096 and `[v]` at 6144. One tensor cannot
   carry two storage policies, and the precision plan puts DeltaNet q/k a half step above v.
3. **Split `conv1d.weight`** `[10240, 1, 4]` on the same boundary. Exact rather than approximate: the
   convolution is depthwise, so two convolutions over a partition of the channels compute what one over
   all of them computes.
4. **Norm weights are written RAW.** Qwen's stream norms scale by `(1 + weight)` with weights stored
   zero-centered, and Mila applies the `+1` at the kernel — so stored weights stay identical to the
   checkpoint. The DeltaNet mixer's gated norm (`linear_attn.norm`) is genuinely raw on both sides.
   **Both conventions live in one model**, and getting them the wrong way round is silent.

> **Nothing is dropped in silence.** Every checkpoint tensor is accounted for as consumed or explicitly
> skipped; an unrecognized tensor family fails the run rather than being ignored. Declared shapes are
> checked against the geometry the config implies before any data is written.

### Tokenizer

Qwen 3.8 is GPT-2 style byte-level BPE — explicit merge ranks, no byte fallback, 248,077 pieces
(248,044 learned plus 33 control tokens). `BpeVocabulary::loadQwen` reads the result on the
merge-list path; the Llama loader carries no merge list and merges by token id instead.

> **`convert_tokenizer.py` does not use `transformers`, and that is deliberate.** `transformers`
> 5.12.1 rebuilds Qwen tokenizers from `vocab.json` + `merges.txt` and replaces the checkpoint's
> pre-tokenizer with a hardcoded Qwen2-era pattern (`tokenization_qwen2.py:33`) that omits `\p{M}`.
> On Devanagari, Thai and Arabic the two disagree: the stale pattern splits combining marks away
> from their base letters and emits roughly twice the tokens. The checkpoint's pattern is the
> correct one — the vocabulary contains base+mark pieces the stale pattern can never produce — so
> the converter reads `tokenizer.json` directly. Both decode back to the same text, which is why
> this is only visible as worse output. **Anything comparing Mila against a HuggingFace reference
> must tokenize from `tokenizer.json`, not from `AutoTokenizer`.**

The checkpoint's split pattern is checked against the constant Mila carries
(`QWEN3_PRETOKENIZATION_PATTERN`) on every run, so a checkpoint revision fails the conversion
rather than silently diverging from the runtime.

| Option | Values | Default |
|---|---|---|
| `--model` | `Qwen/Qwen3.8-27B`, or a local checkpoint directory | required |
| `--output` | path to write `.bin` file | required |

### Layer-streamed reference (`qwen38_BF16/`)

`hf_qwen_layer_stream.py` produces the HuggingFace reference activations the Mila parity test
asserts against. It runs the full 64-layer BF16 stack holding **one decoder layer resident at a
time** — the whole model is 50 GiB against 31.8 GB of host RAM and a 12 GiB card, so
`from_pretrained` cannot run and the Gemma method of hooking a loaded model is unavailable.

```powershell
# Prove the driver before trusting any number it produces
python Qwen/qwen38_BF16/hf_qwen_layer_stream.py --self-test

# Full 64-layer reference
python Qwen/qwen38_BF16/hf_qwen_layer_stream.py --model Qwen/Qwen3.8-27B --output <weights-dir>/qwen/qwen38_ref.bin

# 4-layer reference, pairing with the converter's --max-layers fixture
python Qwen/qwen38_BF16/hf_qwen_layer_stream.py --model Qwen/Qwen3.8-27B --max-layers 4 --output <weights-dir>/qwen/qwen38_ref_l4.bin
```

Output is a MILA `.bin` — the format `WeightsReader` already reads — holding the
last-token hidden state after every layer, after the final norm, and the last-position logits.
The Mila side is `Lib/Tests/Dnn/Models/QwenModel.Parity.Cuda.cpp`.

> **Run `--self-test` first.** It builds a small random model, runs it both whole and streamed,
> and requires bitwise agreement, plus a negative control that drops the causal mask and must
> diverge. Every mistake a streamed driver makes is silent — `attention_mask=None` produces a
> bidirectional layer rather than a causal one, and still returns a plausible hidden state.

---

## common.py

`common.py` is shared infrastructure imported by every converter, not intended to be run directly. It
holds `MilaWeightWriter` (buffered) and `MilaStreamingWeightWriter` (declare-then-stream, for models
larger than host RAM), `ShardedCheckpoint` (the per-tensor reader the streaming converters share), plus
the HuggingFace -> Mila tensor name maps. The maps live here rather than in
each converter because the Qwen3.8 codebook packer names its quantized tensors from the same source —
the packer and the BF16 converter cannot be allowed to disagree about what fuses with what.

---

## Qwen 4

The Qwen 4 Mila ports is `Qwen/Qwen4-35B-A3B` (`Specifications/Dnn/Models/Qwen4/Qwen4-MoE.md`); its `qwen4_moe` class
runs `qwen4_exp`'s modeling code. This directory is Phase 0 of `Specifications/Dnn/Models/Qwen4/Qwen4.md` section 9 and the
tooling of `Qwen4-MoE.md` phase A: a reference and a converter that need no real weights.

> **Requires transformers 5.16.0 or newer** for `models/qwen4_exp/`, and the release that ships
> `models/qwen4_moe/` for the `a3b` variant. Validated on **5.19.0** (`moe`, `dense`) and **5.27.1** (all three).
> 5.27.1 kernelizes `from_pretrained` by default; the gate passes `use_kernels=False`, so no Hub kernels are needed.

```powershell
# The tiny reference: a random Qwen 4 model, its capture, and its conversion at FP32 and BF16
python Qwen4/hf_qwen4_tiny_reference.py --variant moe --output-dir <data-dir>/Models/Qwen4/qwen4_tiny_moe
python Qwen4/hf_qwen4_tiny_reference.py --variant dense --output-dir <data-dir>/Models/Qwen4/qwen4_tiny_dense
python Qwen4/hf_qwen4_tiny_reference.py --variant a3b --output-dir <data-dir>/Models/Qwen4/qwen4_tiny_a3b

# The Phase 0 gate: deterministic capture, every converted tensor equal to the reference's, lexical shards
# refused, a stacked expert bank converted like a per-expert one, and (a3b) the checkpoint rewritten in
# Qwen's FP8 layout converted to transformers' own expansion of it. --flash-next and --qwen4-moe-indexes also
# run the name map over those repositories' config and weight index (small downloads, no weights)
python Qwen4/qwen4_phase0_gate.py --work-dir <data-dir>/Models/Qwen4/phase0_gate --flash-next --qwen4-moe-indexes

# The tiny model with its n-gram table in an FP8 file, at both precisions, for the file-table tests of
# PerLayerEmbedding and Qwen4Transformer; the table file is the same from either. Run in qwen4_tiny_moe/
python <converters>/Qwen4/convert_weights.py --model hf_checkpoint --output qwen4_tiny_moe_fp32_table_files.bin --dtype float32 --ngram-table-files
python <converters>/Qwen4/convert_weights.py --model hf_checkpoint --output qwen4_tiny_moe_bf16_table_files.bin --dtype bfloat16 --ngram-table-files

# Two draft heads for the tiny model, a random one with the tokens it drafts and one fitted to the model's own reply,
# for the draft tests of Qwen4Transformer and Qwen4Model
python Qwen4/tiny_draft_head_reference.py --directory <data-dir>/Models/Qwen4/qwen4_tiny_moe

# The tiny model and its fitted draft head with their Q4_0 and Q8_0 weights stored packed, for the same tests on Metal,
# which reads integer weights only as stored. From the BF16 files of the steps above
python Qwen4/tiny_packed_files.py --directory <data-dir>/Models/Qwen4/qwen4_tiny_moe

# The 35B-A3B's draft head, from the hub, a checkpoint directory or one safetensors file holding its mtp.* tensors, with
# --lm-head naming a safetensors file that has the BF16 lm_head.weight when that one does not
python Qwen4/convert_drafter.py --model <snapshot> --output <weights-dir>/qwen4/qwen4_35b_a3b_drafter_bf16.bin --dtype bfloat16

# The same head stored packed, as a package carries it: --quantization names the format of the package's weights, and
# ExportArtifact --transcode makes the .safetensors
python Qwen4/convert_drafter.py --model <snapshot> --quantization q4_0-q8_0 --output <weights-dir>/qwen4/qwen4_35b_a3b_drafter_q4_0-q8_0.bin

# The real model's reference, one decoder layer resident, from the BF16 or Qwen's FP8 files; prove it first
python Qwen4/hf_qwen4_layer_stream.py --self-test --work-dir <scratch-dir>
python Qwen4/hf_qwen4_layer_stream.py --model <snapshot> --prompt-ids <ids> --output <weights-dir>/qwen4/qwen4_35b_a3b_ref.bin

# The long prompt's references, from Mila's own weights file: HuggingFace at FP32 with the input of every layer the test
# runs alone, and at BF16
python Qwen4/hf_qwen4_layer_stream.py --weights <weights-dir>/qwen4/qwen4_35b_a3b_bf16.bin --prompt-file <ids.txt> \
    --positions <positions> --input-layers 3 7 10 11 15 19 23 27 31 35 39 --dtype float32 --output <...>_long_ref_fp32.bin
python Qwen4/hf_qwen4_layer_stream.py --weights <weights-dir>/qwen4/qwen4_35b_a3b_bf16.bin --prompt-file <ids.txt> \
    --positions <positions> --output <...>_long_ref.bin
```

**The layer stream** runs the 35B-A3B on a 32 GB machine: it builds one decoder layer from the shards, runs it
on the four-stream state and frees it, and reads only the n-gram table's rows the prompt names. FP8 is expanded
by `transformers`' own `finegrained_fp8` expansion: a weights-only reference, without the FP8 activations
`transformers`' FP8 kernels use. Its self-test runs a small `qwen4_moe` model whole and streamed from checkpoint
files, from the BF16 and the FP8 layout; both must agree bitwise, and dropping sparse selection or the PLE must not.
It also reads a Mila weights file (`--weights`), so a reference can be made without the checkpoint, at chosen
positions of a long prompt, with the keys each layer selects. `--nudge <seed>` moves the embedding by one rounding step,
which gives HuggingFace's distance from itself to judge an error by.

**The tiny reference** has three variants: `moe` is `qwen4_exp` as written, `dense` puts the reference's own
SwiGLU MLP in place of every MoE block, and `a3b` is `qwen4_moe` with the 35B-A3B's n-gram padding of 512 rows.
The indexer's selection is recorded as `[query, key]` whether `transformers` returns a mask (to 5.19) or key
indices (5.27). Its capture holds three runs of one set of
weights: `chunked` (a two-chunk prefill and eight decode steps through the cache, with every component's
input and output per step), `full` (one uncached pass, logits at every position) and `dense` (the indexer's
budget lifted past the sequence, the Phase 4 reference). The capture's keys are `<step>.<component>`, for
example `prefill1.layer1.ple.ngram_ids` or `decode3.layer3.indexer.selected`.

**The converter** carries the Qwen 3.8 transforms over unchanged and adds:

1. **The n-gram table concatenates in numeric shard order**, `shard_0 .. shard_{N-1}`, then pads to
   `make_ngram_vocab_size_divisible_by`. An index lists the shards lexically, and a lexical concatenation is
   a silent permutation of the table. The converter refuses any other order.
2. **The n-gram hash constants move into the metadata** as decimal strings, `ple_layer_<i>_multipliers`,
   `_head_vocab_sizes` and `_head_offsets`: a multiplier can exceed 2^53, which a JSON number does not
   carry exactly. `ple_layer_<i>_table_rows`, a number, is the table's padded row count, which a model whose
   table is in a file of its own cannot read from the weights.
3. **The expert bank is written stacked**, passing a stacked checkpoint through and stacking a per-expert
   one. A dense feed-forward is recognized from the tensor names.
4. **Qwen's FP8 checkpoint is expanded as it is read**: each routed expert's FP8 weight times its 128 x 128
   `weight_scale_inv` blocks, and the n-gram shards times the table's single `weight_scale`, as
   `transformers` computes them. An FP8 tensor with no scale refuses.
5. **`--ngram-table-files` writes each n-gram table at FP8 to a file of its own**, beside the output:
   `ngram_table.tf_layer_<i>.safetensors`, holding `weight` [rows, width] at FP8 E4M3 and `weight_scale`, one FP32
   value, as `NgramEmbedding` reads a table from its file (`Qwen4-MoE.md` 5.1). It is written a shard at a time and
   never held whole. Qwen's FP8 build already stores the table so, and its bytes and scale are copied unchanged; a
   BF16 or FP32 table is quantized onto one scale, its absolute maximum over 448.

The Mila tensor names it writes are proposals; no Mila component reads the whole file until the chassis is built.
Without `--ngram-table-files` the n-gram table is concatenated in memory, which at the 35B-A3B's size (20.5B values)
does not fit a 32 GB machine.

