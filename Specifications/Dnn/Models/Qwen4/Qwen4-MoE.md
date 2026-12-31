# Qwen 4 35B-A3B: a General-Purpose MoE and Expert Caching

**Status:** 2026-12-25, a model of v0.21.0 (`ROADMAP.md`, *Qwen 4, a General-Purpose Model*). On CUDA phases A to F are
built, and Mila Assistant and Chat run the model by its store name; the checks still open are `BACKLOG.md`'s. Its Metal
operations are built and tested on the tiny reference; the whole model has not run on a Mac. Each statement is marked **decided**, **proposed** (not yet taken up)
or **open**. Section 8 is a record in the order it happened: a later entry replaces an earlier figure.
Every figure is *measured* (with its source), *published* (another party's number, with its page) or *arithmetic*
(with its inputs). The model's facts were read from Hugging Face on 2026-12-19.

This document owns the 35B-A3B: what the model is, how it fits the development machine, where its experts
and its n-gram table live, how the expert cache works, and the plan to build it. It does not redesign what other specs
own (section 3): the Qwen 4 architecture is `Dnn/Models/Qwen4/Qwen4.md`'s, the router and stacked bank are `../../Components/MixtureOfExperts/MixtureOfExperts.md`'s,
and the roles models take among Mila's agents are `../../../Direction/DynamicDeployment.md`'s. A decision made here that
belongs to one of them is carried to it in the same change.

---

## 1. What it is for

- **A general-purpose model** (*decided*). Qwen 4 35B-A3B is built as every family is: conversation, agentic work and
  tool calls, through Chat, MIS and Mila Assistant. It is not built for one role.
- **Its role is measured** (*open*). The master is the most responsive model for interactive use; the supervisor is
  larger and slower and runs on a schedule (`../../../Direction/DynamicDeployment.md` 13). Qwen 4 is the first candidate for
  the supervisor on the development machine, and a candidate for the master: with its Q4_0 experts split between the
  card and pinned host memory, the most used on the card, it decodes at about 55 to 109 tokens/s on the 5060 Ti by
  what it writes and how much it has read, with its draft head and Q8_0 dense layers (*measured* 2026-12-25, section 8).
- **Its place among Mila's agents** (*current thinking*, 2026-12-25, `../../../Direction/DynamicDeployment.md` 14): the
  interactive master on the 5060 Ti, with agents of a smaller dense model on the 4070. Where there is one device, it does
  scheduled work as several agents over a paged cache. Neither is built.
- **Gemma 4 26B-A4B is whole on its card where that is best, and split where it is not** (*decided* 2026-12-28; it had been
  whole always). The planner decides for each machine by the one order, context before experts (`../Gemma/Gemma4Experts.md` 3). Not built: today it
  runs only whole.
- **Rate is measured, not assumed away** (*decided*). Latency and decode rate are measured, in each role considered,
  before either is relied on.
- **Qwen 4 27B is a model of its own** (*decided* 2026-12-27): the dense model that replaces Qwen 3.8, with no official
  release yet. Nothing here waits for it (`Qwen4.md`).

---

## 2. The model

Read 2026-12-19 from `Qwen/Qwen4-35B-A3B` (created 2026-12-03, Apache 2.0, commit `c93e56b8`): its `config.json`,
`generation_config.json`, model card and file list. The official `Qwen/Qwen4-35B-A3B-FP8` has the same architecture
with 128 x 128 block-scaled FP8.

| Field | Value | Note |
|---|---|---|
| `architectures`; `model_type` | `Qwen4MoeForConditionalGeneration`; `qwen4_moe` | `Dnn/Models/Qwen4/Qwen4.md` was written from `qwen4_exp` (Flash-Next) |
| Saved by | `transformers` 5.26.0.dev0 | `qwen4_moe` is in the 5.27.1 release; its code is `qwen4_exp`'s (8, phase A) |
| Layers; width | 40; 2048 | `10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (Qwen Sparse Attention -> MoE))` |
| Sparse attention | 16 query heads, 2 KV heads, head dim 256, 64 rotary dims | Indexer: 4 heads, 1 KV head, dim 128, budget 2048 tokens, compression 4 |
| Gated DeltaNet | 16 key heads, 32 value heads, dim 128, conv kernel 4 | State in FP32 (`mamba_ssm_dtype`) |
| Experts | 256 routed, top 8, plus 1 shared; width 512 | MoE on every layer; router aux loss 0.001 |
| Gated residual | 4 streams, rank 256 | `Dnn/Models/Qwen4/Qwen4.md` 3.1 |
| N-gram embedding | ~20.5B parameters, before layer index 2 (`ple_layer_ids` [2], 1-based) | `ngram_vocab_size_base` 10,000,000; 16 heads of 128; 128 shards |
| Vocabulary; context | 248,320; 1,048,576 native | `tie_word_embeddings` false |
| MTP | 1 layer, full attention, "trained with multi-steps" | Converted to a file of its own by `convert_drafter.py`; drafts on CUDA (decision 7) |
| Vision tower | 27 layers, width 1152 | In v0.21.0 (*decided* 2026-12-27); built on CUDA, and Mila Assistant answers about a picture with it on Windows; no published package carries it yet (2.1) |
| Parameters | "35B with 3B activated, plus 20B n-gram embedding and 2B MTP" | 56,823,261,843 in the files |
| Released format | BF16 (113.6 GB); Qwen's own FP8 (60.2 GB) | No QAT. BF16 is the format it was trained in |
| FP8 build | Routed experts at FP8 E4M3, 128 x 128 block scales; the n-gram table at FP8 with one per-tensor scale; everything else BF16 | Read from its `quantization_config` and index (8, phase A) |
| Thinking | `reasoning_effort`: `xhigh`, `high` (default), `low`, `off`; `preserve_thinking` on | `enable_thinking=False` is `off` |
| Sampling | Thinking: temperature 1.0, top_p 0.95, top_k 20. Not thinking: 0.7, 0.8, 20, presence penalty 1.5 | Measured at these (CLAUDE.md, *Measurement*) |

Not on the card: a tool-calling format, and the `transformers` version it requires.

### 2.1 The vision tower (*decided* 2026-12-27, in progress since 2026-12-29)

The model accepts images, and v0.21.0 gives it image input. The path from an application to the prompt is Gemma's
(`../Gemma/Gemma4Modality.md` 5): the decoded image as the boundary, a prompt that carries media, prefix reuse by content,
and what each application offers. This section holds what is this model's. Video, which the model also accepts, is done last
in this release and only if there is time, as for Gemma (5.8 there).

Read 2026-12-27 from the published `vision_config` and `modeling_qwen4_moe.py` at `transformers` 5.27.1:

- **Patches:** 16 x 16 pixels by 2 frames, projected to 1152 with a bias, plus a learned 48 x 48 position grid resampled bilinearly to
  the image's own grid. A still image is the same frame twice, so the projection's two halves could be added into one; Mila's file keeps both, since the sum would be rounded
  to BF16 a second time, and a video's two frames differ.
- **27 blocks:** LayerNorm, attention with 16 heads of 72 and a two-dimensional rotary embedding, LayerNorm, a plain GELU MLP
  of width 4304 (the tanh form); every linear layer has a bias. Attention is bidirectional within one image, scaled by 1/sqrt(72). Of a
  head's 36 rotated pairs, value i with value i + 36, the first 18 turn by the row and the last 18 by the column.
- **Merger:** a LayerNorm over each patch, then each 2 x 2 group of patches becomes one token, through 4608 to the decoder's 2048. So one token covers
  32 x 32 pixels. Its GELU is the exact form, where the blocks' is the tanh one.
- **Size:** 333 tensors, 446,571,248 parameters (*arithmetic*, from the config): about 893 MB at BF16, about 447 MB if its
  weights run at FP8, and 30.5 MB a block.
- **Pixels** (`preprocessor_config.json`): sides rounded to 32, bicubic, values 2p - 1, and between 65,536 and 16,777,216 pixels, so 64 to
  16,384 tokens. A 2560 x 1440 screen is 3,600 tokens and a 12-megapixel photo about 11,900 (*arithmetic*). A picture whose one side is over 200 times the other is
  refused. `Qwen4::prepareImage` gives HuggingFace's processor's own bytes for fourteen drawn pictures (`Qwen4.ImagePreparation.cpp`), and takes the largest size as an
  argument, the plan's.

Where the decoder differs from Gemma's with an image:

- **Positions have three parts** (`mrope_section` [11, 11, 10], interleaved): an image token carries its time, row and
  column, and the text after an image continues from the largest position used, plus one. So a token's position is no longer
  its row in the cache, and the difference is per conversation. The execution context holds one table of them on the device, three
  numbers a cache row up to the end of the last image, and for every row past it the one amount to add to the row (`setRotaryPositions`). The
  host works them out from the conversation's images (`Qwen4RotaryPositions`) and writes them before a prefill and when a saved conversation comes back, so nothing is saved but
  the images, and a replayed decode step reads its position from device memory (`../../Compute/DecodeGraph.md`). The attention's keys and queries and the indexer's turn by them; a
  block's compressed key turns by its first token's.
- **Image tokens attend causally**, as text does. Gemma's two-way mask is not used, so a prefill chunk may end inside an image and a prefix may too.
- **The n-gram embedding reads token ids**, so at an image it sees the placeholder's id repeated.

**Where the tower's weights are** is the planner's to decide, by the rule of `../../../Deployment/Deployment.md` 2.2, as Gemma's are. This
model's figures (*arithmetic*):

| | Bytes |
|---|---|
| Whole on the device, BF16 | 893 MB, the room of 12 experts a layer |
| A block at a time, two slots | 61 MB; the merger alone is 61.4 MB, and lies over both after the last block |
| Working memory, a picture of 4,096 tokens (16,384 patches) | 189 MB (*measured* 2026-12-30), its tokens where the merger's normed patches were |
| Working memory, 16,384 tokens (65,536 patches) | about 822 MB |

Where they wait in host memory, about 0.9 GB of ordinary memory holds them, and they pass through two pinned buffers of 61 MB together. The tower computes in the decoder's workspace, the same bits as from the card. So the plan has the context, chunk and
experts of the plan for text alone: 144 experts a layer on the RTX 5060 Ti and 82 on the RTX 4070 at a context of 16,384, with pictures and without, where the whole tower on the card left 128 and 67. A small picture takes longer to read, 87 ms for 57 at 280 tokens on the
5060 Ti and 147 for 52 on the 4070, and a full screen about the same (*measured* 2026-12-30; the table is in 2.2 there).

**How large a picture may be** is the plan's too. Every plan reads one of the normal size, *decided* as 4,096 tokens, a 2560 x 1440 screen whole. Beyond that it is to read up to the model's own limit, 16,384 tokens, where the working memory
and the context leave room, which the plan says; *built* is the normal size alone, stated by the plan (`Plan::largestImageTokens`). No smaller limit is written into the model. The time a picture takes grows with the
square of its patches. The tower's 27 attentions alone take 0.86 s at 4,096 tokens and 13.3 s at 16,384 on the RTX 5060 Ti, 0.74 s and 11.2 s on the
RTX 4070 (*measured* 2026-12-28, the operation by itself, `../Gemma/Gemma4Modality.md` 5.3). The whole tower, from an image in host memory to its tokens, takes 1.14 s for a full screen's
3,600 tokens on the RTX 5060 Ti and 0.97 s on the RTX 4070, and 0.06 s and 0.05 s for 280 tokens (*measured* 2026-12-29, medians of five). On the 5060 Ti attention is 0.63 s of the screen and preparing the image on the host 0.09 s. The time to the first token is measured once the
decoder reads the tower's tokens, before a default is settled. A larger limit is paid by every
large photo: one of 12 megapixels, 11,881 tokens, takes 8.1 s on the RTX 5060 Ti (`../../../Deployment/Deployment.md` 2.2) where the normal size takes 1.1. So it is *open* whether a plan that has the room uses it by itself, or only when asked.

**In the prompt** a picture stands where it stands in the message, a person's or a tool's: `<|vision_start|>`, one `<|image_pad|>` for each of its tokens, `<|vision_end|>`, as the publisher's
`chat_template.jinja` writes it (`Qwen4.ChatProtocol.cpp`, goldens recorded from that template). The number of tokens comes from the picture's size and the plan's largest.

**What is planned on larger devices** (*planned* 2026-12-28 on made-up readings, by this family's planner; Q4_0 with Q8_0 dense layers, enough
host memory for any split, each device losing the 1,140 MiB the 5060 Ti does, the picture's working memory taken as 230 MiB. No model ran, and speed on 24 GB and above is not measured):

| Device | Text alone | Tower on the device, a 4,096-token picture | Tower a block at a time, the same picture |
|---|---|---|---|
| 12 GB | 262,144, FP8 cache, 40 experts a layer | 24 | 36 |
| 16 GB | 262,144, FP8, 102 | 86 | 96 |
| 24 GB | 262,144, FP8, 226 | 212 | 224 |
| 32 GB | 262,144, uncompressed, all 256 | 256 | 256 |
| 48 GB | the same | 256 | 256 |

Every row but the 32 and 48 GB ones is a split bank. Every plan has the draft head and the 4,096-row chunk. Windows on DEV lets a program pin
15.1 GiB, and beside that the RTX 4070 keeps 262,144 tokens with the FP8 cache, with 64 experts a layer, a 2,048-row chunk and no draft head (*planned* there 2026-12-28), with the tower
in ordinary memory as without it. The table's last two columns were planned with the picture's working memory taken from the device, before the decoder's workspace was to hold it; by its price (2.2 there) a block at a time then costs no expert.

*The ceiling on an automatic context* (section 9, decision 7) matters from 24 GB up. Without it 24 GB would plan 1,048,576 tokens and hold 88 experts in
place of 226, and 32 GB 210 in place of 256; 48 GB would hold all of them at 1,048,576 with the uncompressed cache, and give up nothing. What Mila has
measured of this model's answers ends at 262,144 (section 8), so beyond it quality, not memory, is the reason to stop. *Decided 2026-12-28:* the ceiling
becomes the depth the model's recall is measured to hold at, 90% at every planted depth with the cache it runs with, a fact kept with the model (`../../../Deployment/Deployment.md`
section 5), and a person may still ask for more. By what is measured that is 229,376 with the FP8 cache, whose weakest cell at 262,144 is 84 of 96, and 131,072 with the
uncompressed one. The ceiling stays 262,144 until it is built.

*Order* (*decided* 2026-12-29), ahead of Gemma 4 26B-A4B's experts: this model is the master, and its experts are split already, so the planner can make room for the tower and
nothing else has to be built first.

1. The tower on CUDA, whole on the card, against HuggingFace. **Built 2026-12-29**, `Qwen4VisionTower`; Metal's is not, and it has not run on Linux.
2. The decoder's three-part positions and a prompt with an image, **built 2026-12-29** on CUDA: `Qwen4Model` plans, loads and answers with the tower;
   the plan states the largest picture, the chat protocol writes one, and Mila Assistant's session answers about it on Windows. Left: the real model against HuggingFace token for token; a photograph.
3. The shared workspace, and the tower a block at a time, for this model and Gemma's (`../../../Deployment/Deployment.md` 2.2). **Built 2026-12-30** for this model on CUDA, the planner choosing the place, and the package on the local hub carries the image file; Gemma's 2026-12-31, on code both share.
4. The expert code both models share, and Gemma's split (`../Gemma/Gemma4Experts.md` 7).

*Gate:* the shared attention's accuracy at 16,384 patches, **passed** on both cards 2026-12-29: at 160 x 90, 128 x 128 and 16,384 x 1 patches its mean error from the exact answer is no larger
than what BF16's rounding costs by itself (3.6, 3.4 and 3.0e-5; `CudaVisionAttentionOp.Cuda.cpp`). At 65,536 patches, the model's limit, it has only been timed. Then the tower's output against
HuggingFace on the same pixels, **passed** on both cards 2026-12-29: over 19 made images, from one token to a full screen, Mila's distance from HuggingFace's FP32 output is 0.96 of that of HuggingFace's own
BF16 run on the RTX 5060 Ti and 1.01 of it on the RTX 4070 (`Qwen4.VisionTower.Cuda.cpp`). The images are added up because one is no yardstick: on a small image HuggingFace's own BF16 error ranges from 2.2% to 5.1%, and
half of it lies in a twentieth of the tokens. Then a prompt with images, held to HuggingFace on the tiny model with a two-layer tower (`hf_qwen4_tiny_image_reference.py`), at every length of a 32-token prompt with two
images and in every decode step, one and two tokens a step, called and replayed: at FP32 the three-part positions alone are within 2.1e-6 of HuggingFace's logits; at BF16 the images' logits are within 0.057, and
HuggingFace's own BF16 is within 0.053. The images there are drawn so that no row chooses its keys by a near tie: with another drawing one row did, by 0.014, BF16 chose the other block, and the logits were
HuggingFace's for that block.
The real model, Q4_0 with Q8_0 dense layers and its draft head, was asked on both cards about a drawn harbour of 600 tokens: it names the boat, the lighthouse and the sun, says on which side the lighthouse stands, and says the other for the picture
mirrored (`Qwen4Model.Image.Cuda.cpp`). At a context of 16,384 the first word comes after 0.75 s on the RTX 5060 Ti and 2.2 s on the RTX 4070, and the tower on the card takes the place of 16 of each layer's experts on the 5060 Ti, 128 in place of 144. One run each.
With the prompt written by the chat protocol the 5060 Ti's first word comes after 0.58 s, and the next question reuses 673 of its 704 tokens. In Mila Assistant's session, at the context each card plans by itself, the 5060 Ti keeps 262,144 tokens with the
tower as without it, and the RTX 4070 kept 208,896 in place of 262,144 (*measured* 2026-12-29, one run each).

With the tower in host memory (*measured* 2026-12-30, the deployment the library chooses on each card, one load each), text is the same 128 tokens with pictures ready as without, before a picture and after one:

| | RTX 5060 Ti: text alone, with pictures | RTX 4070 |
|---|---|---|
| Context, chunk | 262,144, 4,096, both | 262,144, 2,048, both |
| Experts a layer | 103, 102 | 63, 63 |
| Pinned memory | 12,153, 12,280 MiB | 14,585, 14,643 MiB |
| Load | 6.7, 7.3 s | 7.3, 8.1 s |
| Tokens a second, the same question asked again | 117, 116 | 72, 72 |
| First word of a reply about a picture of 600 tokens | 0.61 s | 2.3 s |

**Replies that say no picture came** (*measured* 2026-12-29, RTX 5060 Ti, default sampling, one drawn harbour and *And here is a picture. Name one thing in it.*, the same sampler seeds in each setup, one thing changed in each). Mila Assistant writes a call to
`where_and_when` and its result after every message, so a reply begins after a tool's result. The reasoning then looks for the picture there (*There's no image in the tool results*), often after naming what the picture shows:

| Setup | Replies | Said no picture came | Doubted it in the reasoning |
|---|---|---|---|
| As built | 300 | 11 | 25 |
| The call kept, the prompt's sentence about it removed | 100 | 8 | 13 |
| The call removed, the sentence kept | 200 | 0 | 1 |
| The result's words in the message itself, no call | 200 | 0 | 1 |
| No tools, so no call | 100 | 0 | 0 |
| No tools and a one-line prompt | 100 | 0 | 0 |
| As built, and *You can see the pictures the user puts in a message.* | 300 | 1 | 2 |
| No call: the app says the day and the place in a system turn before the message, the day in words (2026-12-30) | 300 | 5 | -- |
| The same, the day in figures | 300 | 1 | -- |
| As built at `0.21.0-dev+246`: the same, and the prompt's final words | 300 | 1 | -- |

None of 200 against 11 of 300 is p = 0.004 (Fisher). So the tower and the numbers after a picture are not at fault, nor is the number of words that follow it. The last row treats the sign and not the cause. *As built* in the table is `0.21.0-dev+243`. From `+246` the application places no calls (`../../../Apps/Assistant/AssistantWhatTheModelIsTold.md`). Gemma 4 12B was right about the picture in 300 of 300 replies with it. The same system turn showed that this
model reads a day written in words as another day, at BF16 too (12.2 there).
*Not done:* the real model against HuggingFace token for token, and a photograph.

---

## 3. What it reuses, and where it differs

| Spec | What it gives this model | What changes here |
|---|---|---|
| `Dnn/Models/Qwen4/Qwen4.md` | The architecture and its formulas (3.1-3.6); phases 0 and 1 built; `GatedResidual` and `NgramEmbedding` built on CUDA | Its plan targets a 27B that does not exist. This model is the Qwen 4 Mila ports; its section 2 gains this model's column and section 10's questions 1-4 are closed from section 2 above |
| `../../Components/MixtureOfExperts/MixtureOfExperts.md` | `Router` and `RouterOp` (softmax over all, select, renormalize), the stacked bank, the grouped kernels; limits: top_k at most 16, the Q4_0 grouped prefill at most 256 experts | Section 8 calls expert residency an open axis; section 6 below is its first design, and the family-neutral part is carried back to section 8 |
| `../../../Direction/DynamicDeployment.md` 13, 14 | The supervisor as a role, borrowing the master's card while the person is away, a disk tier; the master and its agents on one device and on two | 9.7 (which model) has Qwen 4 as a candidate for the supervisor and, as current thinking, the interactive master (section 1) |
| `../../../Deployment/LayerSplit.md` 2 | The dev machine's links: 5060 Ti PCIe Gen5 x8, ~24 GB/s from host; 4070 Gen4 x4 through the chipset, ~6.5 GB/s (*measured*) | -- |
| `../../../Apps/Assistant/AssistantMasterSession.md` 8.2 | Parked state in pinned host memory; disk waits for its 8.4 measurements | Unchanged |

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
- **The model on one card with a cache**: on the 4070, ~4-6 GB of expert slots after the rest, the cache and
  workspace, about 2,300-3,400 of the 10,240 experts (22-33 %); borrowing the 5060 Ti, ~8-10 GB, 4,500-5,600 (44-55 %).
- **The cost of a miss**: a token whose experts all miss moves 0.57 GB: ~24 ms over the 5060 Ti's link, ~87 ms over the
  4070's. A prefill chunk touches nearly every expert, so streaming the bank once per chunk costs ~0.75 s or ~2.8 s,
  which bounds a 2,048-token chunk near 2,700 or 730 tokens a second from the link alone.

---

## 5. Decisions on storage

### 5.1 The n-gram table runs from the SSD

**Decided:** the table runs from the SSD, stored at FP8 first; FP4 follows if its quality holds when measured.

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
- **A chunk's rows are asked for together** (built 2026-12-21). `prefetchMappedRanges`
  (`Serialization/MappedFilePrefetch.ixx`) hands the drive every row's page at once, `PrefetchVirtualMemory` on Windows
  and `madvise( MADV_WILLNEED )` a row on Linux and the Mac; one thread then copies the rows. It is advice: where the
  system declines it, the copy faults as before. A decode step's 16 rows go the same way. Touching the rows instead
  waits for the drive once a row, and on Windows each fault reads 64 KB for a 128-byte row. Measured on the 20.5 GB
  table with its file cache emptied (SN850X, 16,384 random rows, a 1,024-token chunk's):

  | | Time | Read from the drive |
  |---|---|---|
  | Faults, one thread (as first built) | 2,336 ms | 991 MB |
  | Faults, 64 threads | 164 ms | 965 MB |
  | `PrefetchVirtualMemory`, one call | 102 ms | 69 MB |
  | `ReadFile`, 32 threads | 79 ms | 69 MB |

  The threads' last 23 ms would need a pool of them, and are not taken. On Linux (WSL, ext4, 4,096 rows of a 512 MB
  file) faults took 375 ms and `MADV_WILLNEED` 29 ms; not measured on a Mac.
- **The next chunk's rows are read while the device computes this one** (built 2026-12-23). Prefetched or not, a chunk
  whose pages were not in the file cache waited for the drive with the device idle: 4.1 s of a 62,000-token prompt's
  21.0 s the first time its text was seen, and a person's prompt is nearly always new. The hash of the next chunk needs
  only its tokens and the last three before it, so once a chunk's rows are staged, `NgramEmbedding::readAhead` hashes the
  next one and a thread asks for its pages and copies its rows into a second staging buffer (8 MB at 4,096 rows). A
  first read of new text then takes 16.6 s against 16.3 warm. The first chunk of a prompt still waits for its own rows.
- **The page cache does the caching.** The OS keeps hot pages; Mila does not build a cache over the table until a
  measurement shows the page cache falls short.
- **On the Mac and Linux** the same file is memory-mapped the same way (`mmap`); on Windows, a file mapping. On the Mac
  the staging buffer is unified memory, with no copy to a device.

### 5.2 The experts live in pinned host memory, with a possible SSD tier

**Decided:** the experts live in pinned host memory. An SSD tier is possible, and the memory sizes measured decide it.

- **Pinned host memory holds the whole bank** at the chosen format (18.1 GB at 4.5 bits); the device holds a resident
  subset (section 6). Pinned memory is wired: the OS does not page it out.
- **An SSD tier only if host memory cannot hold the bank** beside Windows, the app and parked states. Measured first:
  the free host memory with Mila Assistant and the master running, and the bank's size at each format.
- **Measured: Windows will not pin the whole bank** (2026-12-20, the PC, 31.8 GB of RAM with 24.5 GB free, neither
  Mila Assistant nor the master running; raw `cudaHostAlloc` from CUDA 12's runtime).
  One allocation of 6 GiB succeeds and of 8 GiB fails; held at once, 14 GiB in 1 GiB pieces and 12 GiB in 2 GiB
  pieces. The routed experts are 32.2B weights, 18.1 GB (16.9 GiB) at Q4_0's 4.5 bits, so the whole bank does not fit
  pinned memory on this machine, before the app and the master take their share. The rest of the model is about
  5.7 GB at BF16. Under unified addressing a kernel reads `cudaMallocHost` memory at its host pointer, so reading an
  expert from pinned memory needs no change to the bank's kernels (CUDA Runtime API, *Unified Addressing*).
- **Decided: the bank is split between the card and pinned memory, each expert in one place.** The card holds the
  rest of the model and as many experts as fit; pinned memory holds the others, under the limit measured above. This
  is section 6's slots from the start, on one card, built first on Windows for the 16 GB 5060 Ti. The expert cache is
  the goal; a split across several cards is used only if one card cannot do the work. Phase F, step 1 is the design.
- **What others publish** (*published*, 2026-12-19): SGLang's experimental 16 GB recipe keeps "32 of 256 routed experts
  per layer on the GPU" with a "24 GiB host RAM budget" for the rest, at 98-99 tokens a second decode, measured on a
  96 GB card standing in for a 16 GB one; "Validation on a physical 16 GB GPU is pending". No model card read gives
  expert offload numbers on a 16 GB card.
- **On the Mac**, memory is unified: there is no copy over a link, so the "cache" is only whether the bank fits in
  memory and how much of it is wired. Measured on a Mac with enough memory, which the 16 GB test Mac is not
  (`../../Compute/Devices/Metal/MetalBackend.md`).

---

## 6. The expert cache (*proposed*)

**Measured against the best.** The comparators for MoE expert caching are llama.cpp, Strata and Basalt. Their rates on
this model and card are the bar, measured like for like; no design here comes from their source (CLAUDE.md, *Sources*).

**The goal:** most decode steps find every expert they need in the card's cache, with no read from pinned memory.
*Open:* the measure. A decode step reads 320 experts (8 in each of 40 layers),
so a step with no read from pinned memory at all needs a hit rate near 1: at 99.8% a read, half the steps (arithmetic,
0.998^320). Misses a step, against the time a miss costs, may be the measure that decides speed.

The constraint that shapes it: **a decode step must be a pure function of device memory** (CLAUDE.md, *Quantization
Pipeline*; `../../Compute/DecodeGraph.md`). A cache that reads the routing back to the host and then copies the missing experts
breaks replay, and the self-check turns replay off. So no host decision happens per token.

- **Slots and a map on the device.** Each layer has a number of device slots for experts. A device table maps each of
  the layer's 256 experts to a slot, or to its address in pinned host memory, which CUDA maps into the device's
  address space.
- **Decode reads where the expert is.** The grouped kernel reads a resident expert from its slot and a missing one
  straight from mapped pinned memory over the link. Nothing on the host runs per token, the weights never change, so
  the step replays. The cost of a miss is the link's rate (4).
- **The resident set changes outside the step** (built 2026-12-21). It starts from a ranking made from routing
  traces (section 7), and is refreshed between decode steps:
  - The decode gather kernel counts each expert it is routed to in device memory, so the step stays a pure function
    of device memory and replays.
  - Every 32 decoded tokens (`Qwen4Transformer::kExpertTradeInterval`), the counts of every bank are taken, the earlier
    ones decayed by 0.8 and the new added. Each bank then trades a host expert for a device expert while the first's
    count leads by more than 2, at most 8 a layer.
  - A trade moves the two experts' bytes in the background of the decode steps and rewrites the expert table in place, so
    a recorded step reads the new placement and the reply does not stop (6.1, decision D; `CudaExpertTrader`).
  - The placement carries from one reply to the next, and a prefill neither counts nor trades.
  - The three numbers come from replaying the traces through this rule at ten settings that varied several of them at
    once, not from timing. The interval was later replayed by itself (6.1, *The exchange's interval*).
- **Prefill streams.** A long chunk touches nearly every expert, so it copies each layer's host experts to the device
  by the copy engine, double-buffered, as `../../Quantization/KvCache/TieredKvCache.md` streams its host tier. A chunk under 512 tokens, a
  conversation's turn, copies into the same slot only the host experts it is routed to, by a kernel reading pinned
  memory (`launch_moe_stage_routed_int4`); with the most used experts on the device, that is 17 of 132 a layer at
  16 tokens. Prefill is not replayed. Built and
  measured in phase F, step 2 (8). Whether a prefill leaves the resident set alone (`--prefill bypass` in the report)
  is measured.
- **Where the format matters.** The bank's grouped kernels today run Q4_0 and FP4 (`../../Components/MixtureOfExperts/MixtureOfExperts.md` 7.6); a
  mixed resident-and-mapped read is a change to those kernels, the main new kernel work here.
- **Metal.** No link and no copy: the bank is in unified memory and the grouped kernel reads it in place. The design
  reduces to the bank fitting in memory (5.2).
- **Linux** is CUDA's design, built and tested in WSL.

### 6.1 Copies of experts in the cache's empty rows (*decided and built*, 2026-12-24)

**The idea.** The KV cache is reserved whole at load, for the longest context the plan allows, and a conversation fills
it from the first row. Until then the rest is card memory nothing reads. Copies of experts that live in host memory go
there, and leave as the conversation reaches them. A short conversation then decodes as if the plan had a short context,
and a long one still gets the long context.

It takes the place of a cache that grows (`../../Quantization/KvCache/KvCacheGrowth.md`) on CUDA: no memory is allocated, freed or mapped
after the load, no address changes, and the plan is unchanged.

**What it is worth.** A context planned shorter shows it (decision 7, *What a reserved context costs*; Q8_0 dense, FP8
cache, with the head): 72.0 tokens a second at 262,144 with 96 experts a layer on the card, 80.7 with 128, 82.5 with 136.

#### Terms

- **Permanent expert**: one whose only weights are in the bank's device stack. Today every expert on the card is one.
- **Host expert**: one whose weights are in the bank's pinned host stack.
- **Copy**: a host expert's weights, also in a slot. The host stack keeps the original, unchanged, while the copy exists.
- **Slot**: room for one copy in a cache plane, 1,769,472 bytes, the expert's four regions end to end.
- **Plane**: one KV head's rows of K or of V in one attention layer, contiguous from row 0 to the context.

#### The room (*arithmetic*)

At 262,144 tokens an FP8 plane is 64 MiB and holds 37 slots. The ten attention layers have two KV heads each and the draft head's
layer two, so 44 planes, 1,628 slots over 41 banks. A slot spans 6,912 rows of an FP8 cache and 3,456 of a BF16 one.

| Tokens held | Copies a layer | On the card with 96 permanent |
|---|---|---|
| 8,192 | 38 | 134 |
| 32,768 | 35 | 131 |
| 65,536 | 30 | 126 |
| 131,072 | 19 | 115 |
| 200,000 | 8 | 104 |
| 262,144 | 0 | 96 |

Slots are numbered from the end of their plane. Depth by depth, the slots of all planes are dealt to the banks in turn, so
every layer has the same number to within one and loses them at the same rate, about one for every 7,000 tokens.

This is the room behind one conversation. Several agents in one cache would take rows the copies use, and each would need a
claim of its own (`../../../Direction/DynamicDeployment.md` 6, 14.4).

**What is not lent.** The FP8 cache's row scales, which are small, and the indexer's keys, because a recorded decode scores
them to the cache's capacity (`CudaQsaIndexerOp::select`).

#### Decision A: the host chooses the copies (*decided*, 2026-12-24)

At each exchange the host compares a layer's busiest host experts with the least used on the card, permanent or copy, by today's
rule. Where the least used is a permanent expert the two trade. Where it is a copy, the busier expert is copied over it, one way,
and nothing is written back; an empty slot counts as never used. Both run in the background (decision D).

**The alternative was the card choosing**: in each decode step a kernel gives every missing expert the least recently used slot, and
it is copied there and then read. SGLang does this (*Paged Experts*, LMSYS, 2026-12-02; the post was read, not the source). It misses less
and was timed first, on expert reads alone, 40 layers replayed, ms a token
(*measured 2026-12-24*, `Lib/Profiling/Microbenchmarks/ExpertCopies.cu`):

| Missing, of 320 | 5060 Ti: read in place | Chosen and copied, one kernel | 4070: read in place | Chosen and copied, one kernel |
|---|---|---|---|---|
| 0 | 1.60 | 1.67 | 1.46 | 1.53 |
| 10 | 2.14 | 2.41 | 3.95 | 4.26 |
| 13 | 2.31 | 2.63 | 4.71 | 5.08 |
| 30 | 3.33 | 3.88 | 9.02 | 9.68 |

Choosing costs 0.07 ms a token with nothing missing, and a missing expert costs more to keep than to read: read in place, it
crosses the link while the layer's other experts are read; copied, it is waited for. Two kernels cost 0.02 to 0.04 ms more than one.

Both rules were then replayed over section 7's eight traces, each task on a ranking from the other seven, the changes landing three
tokens late. *Priced* with the 5060 Ti's figures: 0.056 ms a miss in place, 0.074 copied, 0.066 to choose, 0.021 a background copy:

| Copies a layer | Rule | Misses a token, of 320 | ms a token | Worst task |
|---|---|---|---|---|
| 0 | the host, every 32 tokens | 30.1 | 1.82 | 2.40 |
| 19 | the host, every 32 | 20.1 | 1.22 | 1.72 |
| 19 | the host, every 8 | 19.0 | 1.16 | 1.62 |
| 19 | the card, trades every 32 | 14.9 | 1.26 | 2.02 |
| 38 | the host, every 32 | 13.4 | 0.81 | 1.21 |
| 38 | the host, every 8 | 12.6 | 0.77 | 1.13 |
| 38 | the card, trades every 32 | 9.6 | 0.82 | 1.28 |

On the 5060 Ti the two are level and the host's worst task is better. It is also the smaller design: no new kernel in the decode step, no state of the
card's that the host must follow, and one mechanism for copies and trades. On the 4070, whose link is a quarter as fast, the card's way would be about 0.5 ms a token
ahead with 38 copies (*arithmetic*), 3% of the timed token. A gather that kept what it read as it read it might cost less than either;
it was not timed, and by arithmetic is worth 0.1 ms on the 5060 Ti.

**What the card choosing would do better: placement would depend on the tokens alone.** The host asks between two tokens whether a copy has
landed and goes on if it has not, so when an expert changes place depends on how busy the processor, the link and the card are. The reply does
not, since an expert's bytes are the same in both memories, but its speed does: two runs of one prompt may move an expert a token or
two apart, and a measurement repeats less exactly. *Concern, kept open*: the busy-machine gate below measures it, and the card choosing is looked at again
if the choice is seen to hurt.

A fixed schedule would give the host's way the same property (*not built, not timed*): each table entry changes at a token set when the
move is chosen, and the decode stream waits there for a copy that is late. Placement is then a function of the tokens, and a late copy costs a wait
where today it costs reads from host memory.

#### Decision B: an expert with a copy is never traded (*decided*, 2026-12-24)

The exchange of section 6 stays, between permanent experts and host experts, because the permanent set must still follow
the conversation as slots run out. A trade overwrites the host row of the expert it promotes, and an expert with a copy is already read from
the card, so trading it moves two experts to gain nothing. So:

- An expert with a copy is not a candidate for a trade. The host made every copy, so it knows which they are. It may be copied to
  another slot (decision C), which writes nothing to the host.
- A permanent expert has no copy, and a promoted one had none, so every copy's original is in place whenever it exists.
- A busy expert whose copy is dropped is an ordinary host expert again, and the next exchange may promote it.
- The replies do not rest on this rule. Closing a slot points its expert at the row the host's placement gives it then, on the card or in host
  memory, and not at the row it was copied from.

#### Decision C: a slot closes by position, and the least used copy goes (*decided*, 2026-12-24)

The cache reaches a plane's nearest slot first, so that slot closes. The expert in it need not leave the card: if it is busier than
the least used copy in the layer's other slots, it is copied over that one first, from its original in host memory. That is the same background
copy as any other, so there is no second kind of move.

- **At the last choice whose copies land before the slot closes**, the slot counts as closed: nothing is copied into it, and its
  expert competes for the other slots as a host expert does, with no margin to beat. It is read from its old slot until the new copy is whole.
- **For that time the expert has two copies.** The table points at one of them, and closing the old slot changes the table only where it
  still points there.
- **The host knows when**: the claim below runs 256 rows ahead of the writes, and a decode step takes at most 7.
- **A prompt gives no warning.** It may claim thousands of rows at once, and copying first would delay its first token. The experts in
  the slots it closes are dropped, and the host chooses at the first decode step after it rather than an interval later (*not replayed*).

*Replayed* over the eight traces, 96 permanent experts, a slot in every layer closing at every 13th token, the copies landing 24 tokens after
they are chosen. Extra misses a token over the 32 tokens after the close, against the same reply with no slot closing:

| Copies a layer | The nearest copy goes: mean, 95th percentile | The least used goes |
|---|---|---|
| 8 | 1.57, 3.18 | 0.53, 1.06 |
| 19 | 1.37, 2.85 | 0.37, 0.91 |
| 38 | 1.00, 2.64 | 0.22, 0.53 |

Of the 40 experts in closing slots, 28 to 30 are busy enough to be copied. Starting one or two choices earlier gains nothing in those 32 tokens and
costs misses before them, since the slot takes no new copy for longer. The sizes are small either way (*priced*, 19 copies): 0.08 against 0.02 ms a token on
the 5060 Ti and 0.34 against 0.09 on the 4070, for 32 tokens in about every 7,000. The traces hold 962 to 1,646 tokens, so the closes were placed in
them, and the slots' contents were shuffled as a long conversation would leave them.

**One call claims rows before anything writes them.** `claimCacheRows( n )` on the network says rows `[0, n)` are the
cache's. It points the experts of every slot reaching below `n` back at their host rows, and closes the slots. Stream order puts that after the
last step that read a slot and before the write. A copy still on its way into such a slot is waited for by the decode stream, not the host, and is
never pointed at. Every change to a table is queued by the host in stream order, so the host knows where each entry points: the claim uses decision D's
edit kernel, and the card tests nothing.

- **Who calls it:** `prefillFrom` for the whole prompt; `onPrepareDecode`, which runs before a decode called or
  replayed, for one token or several; and the restore of a saved conversation. Each claims 256 rows past what it
  writes, which covers the draft steps' writes past the end and makes most calls a comparison on the host.
- **The guard:** the network keeps the rows claimed, and refuses a pass that would write past them with an error. It is
  in the network and not the attention operation, since a replayed pass calls no operation.
- **When the conversation shortens** -- a new one, a shorter one restored, a prompt after a rewind -- the claim falls to the new length and
  the slots past it open, empty. A rewind alone leaves the claim where it is until the next prompt. The host fills the open slots in the background,
  the highest scores first, at most 16 a bank at each choice (*chosen by judgement, not measured*).

#### Decision D: a trade never stops the reply (*decided and built*, 2026-12-24)

Before, an exchange waited for the stream, read the counts and moved up to 8 experts a layer at once, and the reply stopped. Now the counts
come back and the weights move while the model writes, and only table entries change between two tokens. Each
layer has one spare host row (69 MiB more pinned over 41 banks, *arithmetic*), and the prefill's two staging slots, which hold a host
stack row for row, are one expert larger each (3.4 MiB of device memory together, *arithmetic*). To put host expert X in the place of permanent expert Y:

1. **Copy Y out** to the spare host row, by the copy engine. Y is still read from the card.
2. **Point the table at the spare row** for Y, on the decode stream. The copy engine waits for that point, after which no step
   reads Y's old place.
3. **Copy X in** to Y's old place. X is still read from host memory.
4. **Point the table at the card** for X. X's host row is the next spare.

A copy into a slot is the last two of these, after the table is pointed at the original of the expert the slot held. At every moment each expert
has a whole copy where the table points, so a step may fall between any two. The host asks whether a copy is done and never waits for it.

**Measured** (2026-12-24, the same bench): the library's gather kernels with 30 experts a token read across the link, padded with device reads to
about the model's own token, 320 tokens, trades every 32. ms between tokens; *today* is the exchange this replaced, call for call:

| Card | Trades every 32 tokens | No trades: mean, longest | Today | In the background, spread |
|---|---|---|---|---|
| 5060 Ti | 100 | 12.82, 12.95 | 13.48, 40.3 | 12.96, 13.2 |
| 5060 Ti | 200 | 12.82, 12.94 | 14.16, 60.0 | 13.13, 14.4 |
| 5060 Ti | 320 | 12.82, 12.95 | 14.77, 81.4 | 13.28, 15.2 |
| 4070 | 100 | 17.55, 17.7 | 19.46, 79.9 | 17.78, 18.3 |
| 4070 | 200 | 17.54, 17.7 | 21.31, 139 | 17.99, 18.8 |

The stop goes, and with 100 to 200 trades the mean token is 4 to 7% shorter on the 5060 Ti. As many one-way copies cost 0.08 and 0.15 ms a token there. Every
layer output equalled the run without trades bit for bit, and every expert kept its bytes; a trade made wrong on purpose was
caught by both. The bench is not the model: the pause and the gain in a reply are measured again when this is built.

What the bench settled:

- **Copies are spread** over the tokens to the next exchange. Started all at once, the first tokens after an exchange took up to 16 ms on the 5060 Ti.
- **An exchange is chosen only when the last has finished.** Chosen early, one expert was put in two trades and 813 of 5,120 lost their
  bytes. This is a rule of the design, with a test.
- **Layers take turns**: every layer's first trade before any layer's second, since a layer makes one at a time. 320 trades then finish in 24 tokens.

The rest:

- **A prefill** finishes the trades under way before it starts, since it copies the host stacks to the staging slots, and forgets what
  those held (`CudaExpertStaging::forget`). Trades chosen and not begun wait for the next decode, which they can, since a prompt moves no
  expert. Dropped, as first built, a chat of 8-token replies lost most of them, and its first token came 18 to 35 ms later at 64 and 256 tokens.
- **One edit writes six places**: the expert's codes and scales, gate_up and down, as a decode reads them; the same as a staged pass reads them, whose
  host experts are in the staging slot; and its row in the host stack, which a short prefill and a decode of several tokens copy from.
  The bench ran decodes of one token, which read only the first two.
- **It needs no copies in the cache**, and helps at every length, a full cache included, so it was built first.

**As built.** `CudaExpertTrader` serves every bank of the network, the draft head's with the layers'. The network hands it the banks at build and calls
it between two decode passes with the tokens the last one wrote (`Qwen4Transformer::tradeExperts`). It takes the counts of every bank with one kernel, asks whether
each copy is done, writes the finished ones' table entries with one more, and starts the next copies on two streams of its own, one
a direction. Two numbers pace it: a choice at least every 32 tokens, once the last has finished, and its copies spread over the 24 tokens that follow.

**In the model** (*measured 2026-12-24*): the 35B with Q8_0 dense layers and an FP8 cache, through the Python binding, the build before against this
one, four seeded replies of 512 tokens each, the first 48 left out. Every reply is the same token for token. ms between passes:

| Card, context | Experts a layer | Before: mean, 99th percentile, longest | Now |
|---|---|---|---|
| 5060 Ti, 262,144 | 112 | 14.47, 37.7, 68.5 | 14.23, 19.0, 22.7 |
| 4070, 65,536 | 78 | 27.34, 95.8, 195 | 24.67, 55.7, 67.1 |
| 5060 Ti, 262,144, with the head | 96 | 25.44, 73.5, 122 | 25.08, 69.3, 121 |

- **On the 5060 Ti the stop is gone.** The experts a layer on the card are as many as before, so the spare rows cost none.
- **On the 4070 the longest is a third of what it was**, and what is left is misses, not copies: with no trades at all the longest is 86 ms,
  and `code_router`'s two builds are longest near the same tokens. Without trades that card's mean is 41.67 ms, so there the trades are worth 40% of the time.
- **The first token of a next message**, 5060 Ti, the Q4_0 package with BF16 dense layers, 8-token replies, median of 5, one run now against the mean of two before:

  | New tokens | At 3K: before, now | At 60K: before, now |
  |---|---|---|
  | 16 | 109, 115 ms | 94, 96 ms |
  | 64 | 168, 168 ms | 136, 140 ms |
  | 256 | 299, 305 ms | 286, 273 ms |

  Short messages pay a few ms, most likely the wait for the copies under way (*not measured apart*).
- **With the head the longest passes are not trades.** They fall on the same tokens in both builds. Timed round by round (1,094 rounds), they are two things:
  - *Replay's self-check, once a load.* The third use of each number of rows runs the pass twice and compares (`../../Compute/DecodeGraph.md` 5.1). In the first
    reply after a load that made rounds of 64 to 122 ms at 1 to 7 rows, about 0.45 s in all. Later replies keep the recordings and do not pay it.
  - *Rounds that check many tokens.* Of the 848 rounds in later replies 18 took over 60 ms, 14 of them checking 7 rows. They read more missing experts and keep
    more tokens: 11.7 ms a kept token at 7 rows against 18.3 at 1.

#### Prefill

A prefill reads a copy where it finds one and chooses none, since a prompt is routed unlike a reply (section 7). A chunk
under 512 tokens copies fewer host experts to the staging slot; a longer one streams every host expert, as now.

#### At load

The slots are filled from the package's ranking, the highest first, from the ends of the planes: 2.9 GB, about 0.12 s at the
link's 24 GB/s (*arithmetic*). The draft head's bank has no ranking and starts from its lowest-numbered experts.
Recording its routing and ranking it is part of this work.

**The prompt's own use as a start** gains little (*replayed*, 96 permanent experts, the ranking alone against the ranking
plus half the prompt's use): 53.9 to 47.0 misses over the first 32 tokens, 42.8 to 39.4 over the first 256, 30.3 to 29.4
over 960. The prompt alone starts worse, 115.1 over the first 32. It is left out: the exchanges
follow the reply's own use from its first 32 tokens.

#### The rule everything rests on: no unwritten row is read

Slots put weights where the cache has no rows yet. *Read in the kernels, 2026-12-24*: the fused decode stages rows only
to its band's end (`Gqa.Decode.Mma.cu`); the selected decode and prefill read the rows a selection names
(`Gqa.Gather.cu`, `Gqa.Flash.Packed.cu`); the dense packed prefill fills keys past its last row with zeros and reads none of them; and the
cache's write touches the call's own rows (`Gqa.Cache.Fp8.cu`). The unfused cuBLASLt decode reads the whole capacity, so
**an attention operation lends its rows only when its prefill and its decode are both the fused kernels**, which
Qwen 4's are at BF16; at FP32 there are no copies. The first gate below
holds this rule (`CudaGqaOp.UnwrittenRows.Cuda.cpp`).

#### The host's part

- **Moving the weights is not work for the processor.** The card or its copy engine reads pinned memory at the
  link's 24 GB/s, and host threads make that no faster.
- **Its part is to schedule**: which experts trade, and when each copy starts and each entry changes (decision D).
- **Computing missed experts on the processor** (*decided against*). It saves the link and costs a hand-over in the middle of
  every layer. Published systems gain by it: Fiddler (arXiv 2402.07033) picks the device for each expert, and a
  system of October (arXiv 2610.23006) reports decode up to 39.5% faster across batch sizes. Here it can win little and
  costs much: with 38 copies the misses are 0.7 ms of a 14 ms token, all it could ever save; the hand-over cannot be
  recorded, so decode would lose replay; and two devices round differently, so a reply would depend on where an expert
  was, which IsoMoE (arXiv 2611.27604) had to write a card kernel to undo. It would be looked at again for a model whose
  misses are a large part of its token. (Abstracts read, not the papers.)
- **Bringing experts in before they are asked for.** The next layer's can be predicted from this layer's (arXiv 2603.19289
  reports up to 14% off a token against loading on demand), and SGLang's post reports 2.4% to 12.4%. *Open*, once the misses left are measured.

#### The exchange's interval

Nothing recorded why it is 32. Replayed at every interval from 1 to 96 (96 permanent experts, no copies, priced as above),
the best is 38, at 2.745 ms a token against 32's 2.757, and everything from 30 to 56 is within 0.02 ms of it. It moves between 38
and 54 when one task is left out, and with the fixed cost of a pause: 2 at none, 38 at 1 or 2 ms, 54 at 3. With no pause
there is no fixed cost, and shorter is better, by little: priced as decision A's table, every 8 tokens is 0.04 ms a token under every 32 with 38 copies
and 0.08 with none. It is chosen when decision D is built, among intervals the spread copies finish in.

#### Platforms

Windows and Linux run the same CUDA code. On a Mac the bank is in the one memory and every expert is read in place, so there is
no slower memory for a copy to save it from; the Mac has what this gives without it.

#### Steps

1. **Time it outside the library**: done, 2026-12-24 (decisions A and D).
2. **Trades that never stop the reply**, decision D, on today's exchange: built, 2026-12-24.
3. **The rows**: the gate that no unwritten row is read or written, in the library's tests: done, 2026-12-24.
4. **The slots and the claim**: built, 2026-12-24.
5. **The host's choice of copies**, decisions A, B and C: built, 2026-12-24.
6. **The draft head's ranking**: the recorder, `make_expert_ranking.py` and the load take a row for its bank, 2026-12-24. The 35B's own was recorded and
   timed the same day and gains nothing: 5060 Ti, context 262,144, twelve replies of 512 seeded tokens, the same tokens with and without it, 88.9 tokens/s
   either way with Q8_0 dense layers and 68.4 against 68.2 with BF16. The trades find the head's experts by themselves, so the package does not carry the row.
7. **Measure**: below. A full cache, and then the interval, are left.

#### Gates

- **Unwritten rows.** Every row past those held set to NaN before each call, both cache formats, Qwen 4's head size: dense
  and selected prefill, decode of one token and of several. Outputs equal a clean cache's bit for bit, and the rows past
  the call's own still hold the NaN. A NaN in a row that is held must change the output. *Met, 2026-12-24*, on the 5060 Ti and
  the 4070 (`CudaGqaOp.UnwrittenRows.Cuda.cpp`): prefills of 1 to 128 tokens, decodes of 1, 2 and 7, and the draft head's write of keys
  and values alone, with 0 to 3,000 rows held and with the cache filled to its last row, at selections of 35 and of 2,051 rows. The rows are also
  filled with large finite values, which a maximum cannot drop as it can a NaN, and a saved conversation holds and restores only its own rows.
  The test sees what reaches an output: a row read and then given no weight would pass where its values are finite, and does no harm. It
  calls the operation; replayed passes are the next gate's.
- **The tiny network, bit for bit**, with copies against without: called and replayed, with the draft head, in every order of filling, copying,
  trading, dropping and refilling a schedule of forced moves gives. For trades alone it is met: passes of one token and of several,
  and prefills short and streamed, between every two steps of a trade, on three banks and on the tiny network (`MixtureOfExperts.Cuda.cpp`,
  `Qwen4Model.Q4_0.Cuda.cpp`). Four faults made on purpose
  were each caught by at least one of these tests: the demoted expert copied over the promoted one's row, the staged entries left as they were, the host row left as it
  was, and trades chosen while others were under way.
- **An expert with two copies.** Its old slot closed before, while and after its new copy lands gives the same bits, and the table ends at
  the new slot. *Met, 2026-12-24*, on both cards: banks that share a cache's rows, copies landing early, on time and late, the rows filled with
  NaN as they are claimed (`MixtureOfExperts.Cuda.cpp`).
- **Late copies.** On the tiny network, copies held back on purpose past the close of the slot their expert is leaving: the slot closes on time, the
  expert is read from host memory until its copy lands, and the output is the same bit for bit. *Met, 2026-12-24*, on the banks of the test above
  rather than the network, where the pace of the copies can be set.
- **A busy machine.** The 35B writes the same replies with every processor core loaded as with the machine idle: the tokens are the
  same, and the longest and mean token are compared with moves and without. *Met, 2026-12-24*; the times are below, against the build
  before the copies.
- **The original is in place.** At the end of a run of forced moves, every expert's bytes equal the package's. *Met, 2026-12-24*
  (`MixtureOfExperts.Cuda.cpp`).
- **Every way in claims.** A prefill, a decode of one and of several, called and replayed, a draft step and a restore, each
  across a slot's edge; a claim left out on purpose is refused by the guard. *Met, 2026-12-24* (`Qwen4Model.Q4_0.Cuda.cpp`): both cache formats, called
  and replayed, with the draft head and without.
- **The 35B**: replay kept; logits equal with copies and without; the plan's footprint and what the device reports unchanged.
- **No pause.** The time between tokens over 1,024-token replies, with trades and with none: the longest gap with them is no
  longer than without, past what two runs of the same differ by. A step forced between each two of D's moves gives the same bits.
- **Speed**, `mila-qwen4-draft-rate` at Q8_0 and at BF16, with the head and without, at 262,144: short conversations
  against the 16,384 plan's 82.5, and at 32K, 64K, 128K and full against today's; no slower when full. The first token, and
  reading 60,000 tokens, no slower.

**Faults made on purpose in the copies**, nine, one at a time (2026-12-24). The tests catch these eight: a closed slot still read; an expert left to be
dropped with its slot; a claim one slot short; a copy written over one a queued pass still reads; rows written before a copy on its way into them has landed;
copies kept across a new load; a decode that claims nothing; a restore that claims nothing. The ninth, trading an expert that has a copy, passes, since it
costs moves and changes no output (decision B).

#### Measured with the copies built

*Measured 2026-12-24*: the 35B with Q8_0 dense layers and an FP8 cache, through the Python binding, the build before the copies against this one, four seeded
replies of 512 tokens to short prompts. Every reply is the same token for token. Tokens a second over the four, and ms between passes:

| Card, context | Experts a layer | Before: tokens/s; mean, longest | Now |
|---|---|---|---|
| 5060 Ti, 262,144 | 112 | 70.4; 14.21, 22.8 | 74.9; 13.34, 17.8 |
| 5060 Ti, 262,144, with the head | 96 | 72.9; 25.16, 121 | 81.3; 22.55, 101 |
| 4070, 65,536 | 78 | 40.6; 24.61, 66.9 | 44.6; 22.43, 64.7 |
| 5060 Ti, 262,144, every processor core loaded | 112 | 68.0; 14.70, 37.5 | 72.0; 13.89, 34.2 |
| 5060 Ti, 262,144, BF16 dense layers | 84 | 51.4; 19.45, 29.0 | 55.4; 18.03, 26.7 |
| 5060 Ti, 262,144, BF16 dense layers, with the head | 70 | 55.4; 32.52, 129 | 64.1; 28.10, 105 |

- **With the head, a context of 262,144 now writes about as fast as one planned for 16,384** (82.5, measured with another program).
- **A busy processor costs both builds about 4%**, and the longest token about doubles in both. The replies are the idle machine's.
- **The same run twice** gives 13.34 and 13.35 ms a pass, so on an idle machine the host's timing does not show in the speed.
- **The gain shrinks as the conversation fills the cache.** Q8_0 with the head, one seeded reply of 256 tokens after a prompt of each length, the same
  tokens from both builds. The prompts repeat 7,466 tokens of text, so a row compares the builds, and the rows not with each other:

  | Prompt tokens | Before: tokens/s | Now | Gain |
  |---|---|---|---|
  | 2,048 | 74.7 | 87.2 | 17% |
  | 32,768 | 78.8 | 84.1 | 7% |
  | 65,536 | 87.3 | 93.3 | 7% |
  | 131,072 | 78.3 | 82.3 | 5% |

  Reading the prompts takes as long as before, 37.5 s for the longest.
- **The first token of a next message** comes sooner. 5060 Ti, no head, 8-token replies, median of 5:

  | New tokens | Q8_0 at 3K: before, now | Q8_0 at 60K | BF16 at 3K | BF16 at 60K |
  |---|---|---|---|---|
  | 16 | 103, 89 ms | 87, 81 ms | 115, 96 ms | 97, 89 ms |
  | 64 | 146, 121 ms | 129, 115 ms | 168, 139 ms | 140, 124 ms |
  | 256 | 277, 237 ms | 253, 231 ms | 304, 261 ms | 273, 246 ms |
- **Not measured**: a full cache.

#### What it edits

`CudaExpertTrader` (the slots, the choice, the table's edits), `CudaMoeOp`, `CudaGqaOp` (the rows it lends, `LentCacheRows`),
`Qwen4Transformer` (the claim, the load), `make_expert_ranking.py` and the recorder (the head's bank). The planner does not change.

#### Questions, answered 2026-12-24

1. **Does the host choose the copies (A)?** Decided: yes, with the concern about repeatable placement noted there.
2. **Is an expert with a copy left out of trades (B)?** Decided: yes.
3. **Which copy goes when a slot closes (C)?** Decided: the least used.
4. **Is the draft head's ranking part of this?** Decided: yes, its bank gets slots like any other.

---

## 7. Measuring routing

The slots are sized from traces of the model's own work, not guessed. Branch `moe/expert-routing-trace` (not
merged) records each router's choice and replays traces through simulated caches; the report's policies (`lru`,
`lfu`, `pinned-train`, `pinned-lru`, `optimal` and others) and its link model apply here with this model's expert size.

- **Decided: no library API for a diagnostic.** The library gains only `Router` publishing `indices` beside `weights`. The recorder is
  `Lib/Tools/ExpertRouting` (`mila-expert-routing`, reading the ids through the model's observer, replay off while it
  records), with the branch's report and its tests beside it, and `make_prompts.py`, which formats the prompts with
  the checkpoint's own chat template.
- **Measured** (2026-12-20, 5060 Ti, the Q4_0 split of phase F step 1). Eight tasks of 400 to 1,084 prompt tokens, the
  replies at the thinking sampling to the 2,048-token context: 9,061 decode steps in 5.5 minutes. Fixed sets trained
  on four tasks (long reads, tool output) and scored on the other four (summary, code, planning), 148 experts a layer:

  | Experts on the card | Hit rate | Misses a step (of 320) |
  |---|---|---|
  | Lowest-numbered (today) | 58.5% | 133 |
  | Most used in prefill and decode | 90.2% | 31 |
  | Most used in decode | 92.3% | 25 |
  | Moving: LRU per layer | 97.7% | 7 |
  | Moving: half fixed, half LRU | 98.6% | 4.5 |
  | The offline optimum | 99.3% | 2.2 |

  The moving policies are the report's, scored on the second half of the replay. Decode routes unlike prefill, so a
  fixed set is chosen from decode. No set at 148 gives a decode step with no miss; at 192 a layer, a fixed set
  trained on decode gives 2.7% such steps and 31% with at most 4 misses. Half of the experts take 94% of uses, and
  37% of a token's experts repeat from the previous token. Limits: eight tasks written for the purpose, one seed,
  and replies cut at 2,048 tokens until phase D.
- **What to record:** agentic tasks (long reads, tool output, summaries), thinking at the default
  effort, the default sampling; prefill and decode labelled.
- **What the report ranks by:** time per task, prefill included, for scheduled work nobody waits on, and decode tokens a
  second for a conversation (*proposed*).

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

- **Which FP8 checkpoint is used for what.** *Decided:* Qwen's FP8 Hugging Face build is used, for its size.
  *Proposed:* the FP8 build is the conversion source and the reference for the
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
  `Dnn/Models/Qwen/Qwen3.8.md` 8 as the Gemma 26B parity gate applies it: one decoder layer resident (~0.8B parameters),
  the n-gram table never loaded, only the rows the prompt's n-gram ids name read from the shards. It reads the
  BF16 files or Qwen's FP8 build, expanding FP8 by `transformers`' own expansion, so from the FP8 build it is a
  weights-only reference. Its self-test, on an eight-layer `qwen4_moe` model read from checkpoint files, is bitwise
  against the whole model from both layouts, and dropping sparse selection or the PLE diverges. The stacked
  BF16 expert layout passes straight to the module's parameters and is not in the self-test.
- **The layer stream on the real weights** (2026-12-19, Qwen's FP8 build, BF16 compute on the 5060 Ti): all 40
  layers of a 41-token prompt in 121 s, one layer resident. The prompt is one user turn through the model's own
  template, which adds the system line "Reasoning effort is set to high" and opens a think block; the reference's
  first token is "The" at logit 29.0, the next 18.1. The reference is kept at
  `Data/Models/Qwen4/qwen4_35b_a3b/qwen4_35b_a3b_fp8_ref.bin` for phase C's per-layer check.
- **The tokenizer is not at the top of the FP8 build.** Its `tokenizer.json`, vocabulary, merges and chat template
  are in a `tokenizer-compat/` folder; the top level has a `tokenizer_config.json` and processor configs only. Phase G's
  packaging reads it from there. The tokenizer Qwen recommends is the `tiktoken.model` at the top, whose ranks are the
  vocabulary's ids: Qwen 3.8's vocabulary and split pattern, with a word the vocabulary holds whole taken as one token.
  Mila reads Qwen 3.8's converted file that way (`BpeTokenizer::loadQwen4`).

**Phase B -- the components dense attention needs.** `PerLayerEmbedding` (`Dnn/Models/Qwen4/Qwen4.md` 9, phase 2.3), with the
n-gram gather from a memory-mapped file (5.1). The indexer and sparse attention wait: below 2,051 tokens dense
attention equals sparse attention exactly (`Dnn/Models/Qwen4/Qwen4.md` 9, phase 4).
*Gate:* `Dnn/Models/Qwen4/Qwen4.md`'s phase 2 gate for `PerLayerEmbedding`, with the table read from a file.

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
  operations for `GatedResidual`, `NgramEmbedding` and `PerLayerEmbedding` are phase C's on the Mac (*the platforms*, below).

**Phase C -- the chassis, correct, with no cache.** `Qwen4Config`, the blocks over the four-stream state, the
transformer and `Qwen4Model` with `planDeployment` and `load`; the MoE feed-forward through `Router` and the bank, with
the shared expert's sigmoid gate. Split across both cards, experts at 4.5 bits, the table at FP8 on the SSD.
*Gate:* the tiny reference's logits at prefill and each decode step; on the real checkpoint, per-layer parity against
the BF16 reference at contexts of at most 2,051 tokens; KL divergence of the next-token distribution against BF16 with
the table at BF16, FP8 and FP4, everything else fixed. The reference, 113.6 GB at BF16 and 60.2 GB at FP8, more than this
machine holds, runs layer by layer (`hf_qwen4_layer_stream.py`, phase A progress).

**Build order**, each step tested before the next:

1. **`Router` with Qwen's chain.** `Router` composes Gemma's chain (an unscaled norm, a learned `scale`, a
   `per_expert_scale` on each weight); Qwen's is the bare projection, softmax over all experts, top-k, renormalized
   (`Dnn/Models/Qwen4/Qwen4.md` 3.5). `RouterConfig::withLearnedScales( false )` drops the norm and both vectors; `RouterOp`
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
   theirs beside a dense feed-forward and a single-stream residual (`Dnn/Models/Qwen4/Qwen4.md` 6). The DeltaNet gate is sigmoid.
6. **`Qwen4Transformer`**: the embedding repeated into the streams, `PerLayerEmbedding` before its layer, the
   blocks, the read-only final mixer and `lm_head`. *Gate:* the tiny reference's `dense.logits` at a whole prefill,
   at the capture's two chunks and at each decode step (8.3 of `Dnn/Models/Qwen4/Qwen4.md`), FP32 and BF16; decode under replay.
7. **`Qwen4Model`**, `planDeployment` and `load`, and the per-layer parity on the real checkpoint, one layer
   resident at a time as the reference runs. Two changes to shared code come with it:
   - **`WeightsReader` keeps the parsed model settings** and gives them out whole, so `Qwen4Config` reads its own keys
     (`full_attention_layers`, `ple_layers`, `ple_layer_<i>_*`, ...). `WeightsMetadata` is not grown for Qwen 4, and
     the families that read it are unchanged.
   - **`LanguageModelNetwork` gains `onPrepareDecode( input )`**, empty by default, which `decode()` passes to the
     replay as its prepare step, the one the draft pass already uses. It runs outside the recorded step and before
     every run of it, the self-check's two included. Qwen 4 calls each per-layer embedding's `prepareDecode` there,
     which hashes without advancing the history, so running it twice is safe. No other family changes.

*Progress* (2026-12-20). Steps 1 to 6 are built and tested in FP32 and BF16, and step 7 but for opening the model
by name, Windows only so far: steps 1 and 2 on the 5060 Ti, steps 4 to 7 on both cards.
- **Step 1.** The bare router holds `.proj` alone and binds a buffer of ones where the selection reads
  `per_expert_scale`, so `RouterOp` is unchanged. It refuses `scale` and `per_expert_scale`, and saves the projection
  alone. Its weights are the renormalized softmax of `x . W` to float rounding. Gemma's router reference at layer 5 is
  unchanged.
- **Step 2.** `SharedExpertGate` (`OperationType::SharedExpertGateOp`) matches its definition, computed on the host in
  double, to float rounding, and to one bfloat16 step in BF16.
- **Step 3, the geometry.** `Qwen4Config` (`Components/Transformers/Qwen4/`) holds the geometry with no published
  defaults, so an unset field is refused. It holds each per-layer embedding's n-gram config whole, and gives the
  residual, final-mixer, router, bank and gate configs. Tested on the tiny model's geometry.
- **Reading the geometry from the weights** is step 7's (below): `WeightsReader`'s fixed `WeightsMetadata` cannot
  carry Qwen 4's per-layer keys or its lists, so the reader keeps the parsed settings whole.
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

  The converter now names the n-gram table `tf_layer_<i>.ple.ngram.weight`, the component's own name, which `Dnn/Models/Qwen4/Qwen4.md`
  deferred to the network; the tiny model was converted again.
- **Not yet done in step 6.**
  - Rewind, a saved position and the log-likelihood path, which `Dnn/Models/Qwen4/Qwen4.md` phase 5 extends to the per-layer
    embedding's state.
  - A network's `resetKvCache` leaves the attention refusing the next prefill, in every family. Filed in
    `Issues/Vnext.md`; the test builds a network per prompt.
- **Step 7, up to the real checkpoint.**
  - *The geometry from the weights.* `WeightsReader::getModelSettings()` gives the settings the file stores, every
    key, and `Qwen4Config::fromModelSettings` reads the converter's keys from it. It refuses a file that is not
    `qwen4`, a dense feed-forward, a DeltaNet gate other than sigmoid, and a missing or mistyped key. The converter
    now also writes each table's padded row count, `ple_layer_<i>_table_rows`, which a package whose table is in a
    file of its own cannot read from the weights; the tiny model was converted again, every tensor unchanged. Read
    from the tiny model's file, the geometry is the one the tests built by hand, and the network tests now read it
    so.
  - *The table in its file, in the network.* `Qwen4Transformer` and its blocks take the table's residency as a
    template parameter. With the tables in files, `mapNgramTables( directory )` maps each layer's
    `ngram_table.tf_layer_<i>.safetensors`, and `onPrepareDecode` reads each step's rows before the step. Against
    a network holding the file's values dequantized on the device, the capture's prefill and every decode step are
    equal bit for bit at FP32 and BF16, called and replayed, and replay stays on. Mutation-checked: with
    `onPrepareDecode` doing nothing, every decode step (positions 24 to 31) differs at both precisions and the
    prefill does not.
  - *`Qwen4Model`* (`Models/Qwen4/`): `planDeployment`, `load` from a plan, a request or a fixed context length,
    and the generation loop. Where the tables are held is read from the package, not requested: on the device when
    the weights carry every table, in their files when they carry none and every file is beside them; anything
    else is refused. The routed experts load at the activation precision only (9.1 is open) and the KV cache
    uncompressed; any other request is refused by name. Every generation prefills its prompt whole from position
    0, so a generation does not pause between chunks (phase 5). Its stop tokens are the 35B-A3B's
    `generation_config`, `<|im_end|>` and `<|endoftext|>`, Qwen 3.8's ids. Tested on the tiny model's two
    packages at FP32: the plan has the requested context; the load's first token is the reference's top token
    after the prompt; each package's greedy reply, decode replayed, equals a network built and loaded by hand; a
    second generation repeats the first. These are wiring tests: with `onPrepareDecode` doing nothing they still
    pass, since the hand-built network has the same fault, and the network's gate above is what catches it.
  - *The real checkpoint, layer by layer* (2026-12-20, 5060 Ti). Qwen's FP8 build converted to BF16 in 336 s:
    971 tensors, 65.3 GiB, with the table at FP8 in its own file (written again, byte for byte the same), in
    `Data/Models/Qwen4/qwen4_35b_a3b/`. `Qwen4Model.Parity.Cuda.cpp` builds, loads and runs one layer at a time
    over the 41-token prompt of phase A, its four streams crossing the host, in 51 s. A second reference from the
    same FP8 values at FP32 (`hf_qwen4_layer_stream.py --dtype float32`, `transformers` 5.27.1) is the yardstick.
    Against it, Mila's BF16 error at every layer is within 1.06 times HuggingFace's own BF16 run's; both reach
    about 0.19 by layer 39 and 0.20 at the final mixer, so that drift is BF16's on this model, not Mila's. The
    top token is FP32's (760). Mutation-checked: without the per-layer
    embedding the ratio is 36.6 and the test fails, while the top token is still 760, so the token alone
    catches nothing. The budget of 2,048 keys covers the prompt, so dense attention is Qwen's here.
  - *That gate measured luck, and is replaced* (2026-12-23). One BF16 run's ratio was bounded at 1.25 at every layer. The
    4070 read 2.1 at layer 11, and the 5060 Ti 2.3 once the DeltaNet's prefill moved to the tensor cores. Sixteen runs of
    each kernel on the 5060 Ti, one embedding value in 64 moved by one BF16 step, say why: at layers 10 to 13 rounding
    decides between two outcomes far apart. The earlier kernel exceeds 1.25 in 14 of its 16 runs and the new one in 15,
    their medians at layer 11 are 2.5 and 2.3, and at layer 39 0.90 and 0.92. Two tests stand in its place:
    - *FP32 against FP32, every layer.* The same weights widened. 4.4e-3 at worst to layer 35, then 1.6e-2, the same on
      both cards; bounds 5e-3 and 2e-2. No jump at layer 11. The weights file's rounding to BF16 is the likely source of
      what is left, since HuggingFace's FP32 run reads the FP8 values unrounded; that was not isolated. Mutation-checked:
      5% on layer 23's `fc_qkv_proj` or on layer 20's shared expert `fc_down` exceeds them. 5% on layer 20's `A_log`
      does not (4.8e-3): a fault that small is the tiny reference's to catch.
    - *BF16, the median of eight such runs* where the layers end: final mixer 0.183 on the 5060 Ti and 0.173 on the 4070,
      HuggingFace's BF16 0.200; bound 1.25 times.
- **Not yet done in step 7.**
  - *Opening it by name* (built 2026-12-21; run from the store by Mila Assistant, Chat and the inference server). The model
    states `PromptPrefixReuse::SavedPosition`, since 30 of its 40 layers are linear attention. Its chat protocol is built (`Qwen4ChatProtocol`, 2026-12-21: the template's 17 recorded
    renderings byte for byte). The store gives the load its tables and ranking by name (`PackageFiles`).
- **The platforms. Metal is built** (2026-12-24): the n-gram and per-layer embeddings, the gated residual, the indexer, the selected
  attention's prefill and decode over both cache formats, the shared expert's gate, `repeat`, and a DeltaNet state that waits for
  the tokens that stay. The network and the draft head run at FP16 and BF16.
  - *Checked against the tiny reference*, on the M1 Pro: the checks are CUDA's own (`Qwen4TransformerChecks.h`, `Qwen4DraftHeadChecks.h`); the
    worst logit error at FP16 is 0.033, inside the bound CUDA's BF16 is held to, and each FP16 reply is CUDA's token for token. The operations were
    each tested against faults made on purpose.
  - *Timed at the 35B's shapes*, one layer, FP16, a 2,048 chunk: the selected attention takes about 92 ms at any length, where attending
    every key takes 475 at 30,720 tokens. The indexer's scores as matrix-product tiles take 13 ms at 30,720 and 0.11 s at 260,096, against
    223 ms and 1.86 s a query at a time.
  - *Not done*: **the whole 35B has not run on a Mac**, since the development Mac's 16 GB cannot hold it (5.2). Metal replays no decode step for any
    model (`BACKLOG.md`).
  - *The published draft head does not load on a Mac.* Metal loads integer weights only as stored, and the head's file holds its experts at BF16.
    The planner refuses it (`Qwen4DraftHead::requireLoadable`), so a Mac opened the model without drafts. **Decided and built, 2026-12-25 and 26:** the head is stored packed, its experts Q4_0 and, beside a
    Q8_0 target, its dense projections Q8_0 (`convert_drafter.py --quantization`), 0.8 GB where it was 2.0. Not yet loaded on a Mac at the 35B's size.

  **Linux is built and tested** (2026-12-22, WSL,
  Clang 22, the 5060 Ti): 162 Qwen 4 tests pass, the 6 that need the full weights skipped for want of them there; the
  35B with Q4_0 experts, split between card and pinned memory, scores 64 positions after 4,096 tokens as Windows does
  in every printed digit, through all six cache arms of 9.9. Replies through an app are not tried there.

**What the whole model on the cards needs.** The bank at 4.5 bits does not fit one card (4), and the split across
both cards (`../../../Deployment/LayerSplit.md`) is designed but not built: no stage, placement or boundary exists in `Lib/Src`. The
per-layer parity needs neither, since it holds one layer at a time. The KL measurements against BF16 need the
whole model's logits; they can also run one layer at a time, or wait for the split or the expert cache (phase F).
**Decided:** the expert cache on one card, the 5060 Ti; the split across cards only if it is
absolutely needed (5.2).

**Phase D -- sparse attention in the network.** The indexer and sparse decode, then sparse prefill (`Dnn/Models/Qwen4/Qwen4.md` 9,
phase 5).
*Gate:* `Dnn/Models/Qwen4/Qwen4.md` phase 5's gate on the real checkpoint beyond 2,051 tokens (passed 2026-12-23, recorded there), and
the replay self-check on the full network.

**Phase E -- routing, and the memory sizes.** Record traces (7); measure free host memory with Mila Assistant and the
master running, and the bank's size at each format.
*Gate:* none; the report and the sizes decide phase F's slots and whether an SSD tier is needed.

**Phase F, step 1 -- the split, before the traces** (decided, 5.2). Run ahead of phases D and E, so the whole model
runs on the 5060 Ti; dense attention is exact for prompts within the indexer's 2,048 (step 7).

- **Q4_0 experts.** `Qwen4Model` loads `PerGroupInt4<32>` experts, quantized on load from the BF16 weights, the rest of
  the model at BF16 (9.2's first plan). Q4_0 is the format the bank's kernels already run; 9.1's comparison is unchanged.
- **The kernels read an expert through a table.** Each projection's Q4_0 kernels (the two gather passes of decode and
  the grouped prefill) take a device table of one entry per expert, its codes' and scales' addresses, where today they
  take the stack's base and add the expert times its stride. A bank wholly on the device fills the table with exactly
  those addresses, so its arithmetic is unchanged; one code path serves both. The table is device memory written
  before the first step, so decode stays a pure function of device memory and replays.
- **The bank holds two stacks.** `MixtureOfExperts` is told, before build, which experts live on the device. Those are
  a stack in device memory; the rest a stack in pinned host memory (`host_staging_memory_resource`, so on Metal the
  same unified memory). An expert's place is its slot in one stack. A load quantizes or copies each run of experts into
  its stack. The memory statistics count the device stack as device parameters and the host stack as host parameters.
  A split bank saves the file the bank on the device would (2026-12-21): each expert's rows are read from whichever
  stack holds them and written in expert order, so the 35B exports on the 16 GB card. A checkpoint archive of a split
  bank is still refused.
- **The plan decides how many.** `Qwen4Model::planDeployment` prices the network with every expert in host memory,
  decides the context as for any model, then gives the device memory left to experts: the same number in every layer,
  whole experts, at most all of them. The plan carries the number (`expertsOnDevice`) and its footprint includes them;
  a load places them before the build. *Open:* an automatic context is decided before the experts, so on this
  card it takes memory the experts could use; a request that fixes the context avoids it.
- **Which experts.** The lowest-numbered in each layer until phase E's traces choose; the choice changes no result.
- **The plan stays within the host memory that can be pinned** (2026-12-21, by arithmetic since 2026-12-26). The system is asked what
  is left, and what a load pins is known block by block (`Deployment::Plan::pinnedHostBlocks`): the token table, each layer's
  four stacks, the draft head's, the n-gram rows' buffers, then the two staging buffers the weights are streamed through
  (`WeightsReader::getStreamStagingBytes`). `PinnableHostMemoryInfo::required` says what must be left for them. An automatic
  context is bisected on the context grid down to the longest that fits (`ContextLimit::HostMemory`); a fixed one beyond it is
  refused, `DeviceShortfall::Reason::HostMemoryDoesNotFit`, and each application says so in its own words. The longer prefill
  chunk is taken where it fits too. The design, and the trial it replaced, are in `../../../Deployment/Deployment.md` 3.7. A pinned allocation
  that still fails names itself: pinned host memory, the CUDA error and the bytes asked for.
- **What Windows shows of it** (2026-12-24, BF16 dense layers with the draft head, the PC's 31.76 GiB of RAM). Task
  Manager counts the pinned experts as the card's *shared GPU memory*: 13.75 GiB in use of the 15.9 it gives as the
  limit, half the RAM, with 14.98 GiB dedicated. No system memory stands in for the card's here; it is the split bank.
- **Where a load's 15 s go** (*measured* 2026-12-22, the PC, 5060 Ti, FP8 cache at 262,144, a CUDA trace of one load). Building
  the network 2.8 s, of which pinning the experts' memory is 1.75; the weights 11.3 s; the rest, about 1 s, is the first run and
  the app. The weights are held by the drive as they are read, one thread through the file cache: the 23.8 GB file read that
  way alone takes 8.0 s (2.97 GB/s), and four threads take 3.7 s (6.5 GB/s), through the cache or around it. Another
  3.0 s is inside the copy calls, most of it the host's experts, read into a staging buffer and then copied into their own
  pinned memory, while the drive waited: a buffer held one tensor, and a layer alternates large and small ones.
- **The weights read by several threads** (2026-12-22, built, CUDA on Windows and Linux). `ParallelFileReader` reads with four threads, 8 MiB a
  request, and each staging buffer is filled with as many of the next tensors as it holds, so the drive works through the
  copies. The staging is the same 512 MB. A tensor larger than a buffer (Qwen 4's token table and head) has its
  pages asked for together (`prefetchMappedRanges`). The reads stay in the file cache, which is as fast cold and leaves a model
  the system still holds quick to open. Seconds to load in Mila Assistant, 5060 Ti, two runs of each:

  | Model | File cached | Before | After |
  |---|---|---|---|
  | Qwen 4 35B-A3B Q4_0, 23.8 GB | no | 14.5, 13.8 | 7.6, 7.6 |
  | the same, opened again at once | in part | 14.6, 15.3 | 7.6, 7.2 |
  | Gemma 4 26B-A4B Q4_0, 14.4 GB | no | 5.7, 5.6 | 3.3, 3.3 |
  | the same, opened again at once | yes | 3.1, 3.2 | 1.7, 1.7 |

  Metal reads one tensor at a time with the file cache off (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5) and is not changed; whether several
  threads help there is not measured, nor is a hard disk or a Linux drive.
- **The sizes matter** (*measured* 2026-12-23, the PC). The system rounds each allocation up to 2 MiB and wants as much again left
  for the last large one: the load's shapes stop at 14.495 GiB where 256 MiB blocks alone reach 14.745. So the plan counts the
  load's own allocations, in their order.
- **A plan against the whole device** is held to all the host memory the system allows, not to what is left: a resident model has
  most of it, and Chat checks a reload this way before it releases the model.
- **Gate, written before the run.** A split bank equals the same bank wholly on the device bit for bit: the grouped
  prefill, a one-token decode and a several-token decode, with the device stack empty, partial and full. The tiny
  model's greedy reply with Q4_0 experts is the same split and unsplit. The bank's existing Q4_0 tests pass through the
  table. On the 5060 Ti the 35B with Q4_0 experts loads split from a plan, and its top token on step 7's prompt is the
  FP32 reference's; its logit error against FP32 is reported, not gated, since Q4_0 is not BF16. Each mutant named.
- **Measured** (2026-12-20, 0.21.0-dev+208, CUDA only). The split bank equals the bank on the device bit for bit in
  every case of the gate, from BF16 and from stored Q4_0, and predicts its footprint exactly; the tiny network's logits
  at every prefill and decode step are bit identical with 0, 3 and 8 experts a layer on the device; 120 tests on both
  cards. Mutants: a host expert read from the next row failed the bank's split tests; the plan placing half the experts
  that fit failed its plan test. The first plan of the 35B did not load: Qwen 4's 40 blocks each held their own
  activations, 9.1 GB at the plan's 1,024-row prefill chunk, so only 18 experts a layer fit and the other 16.6 GiB
  exceeded what Windows pins.
- **Shared activations.** As in Llama, Gemma and Qwen 3.8, the
  network owns one workspace (`Qwen4.Block.Workspace.ixx`) that every block takes its activations from, one block
  being live at a time; the per-layer embeddings and the indexers kept their own until 2026-12-23 (*Working memory laid
  over itself*, phase F). Both residuals of a block share its slots but their outputs. Measured (2026-12-20, 5060 Ti): the plan's activations are 0.52 GiB at the 1,024-row chunk, 148 experts a
  layer fit (14.66 GiB device, 8.07 GiB pinned), the load takes 54 s and leaves 0.13 GiB free, and the top token on
  step 7's prompt is FP32's, 760; logit error against FP32 3.4e-1, HuggingFace's BF16 1.9e-1. The tiny network's
  logits are unchanged at every step; 318 Qwen, MoE and residual tests pass on the 5060 Ti and all but one on the
  4070, a Qwen 3.8 27B test that does not fit a 12 GB card (`Issues/Vnext.md`). Mutants: the workspace left out
  of the network's price failed its footprint test; one projection writing another's slot failed every logit test;
  the attention blocks not given the workspace failed the test that every block writes the same memory. Linux
  followed on 2026-12-22 (phase C, *the platforms*); Metal's bank has no host stack yet.
- **Generating** (2026-12-20, 5060 Ti, the same plan). A greedy reply of 64 tokens to step 7's prompt reads as the
  model's own thinking ("The user wants a two-sentence summary of Rayleigh scattering ..."), decoded with the
  checkpoint's tokenizer. Replay survives its self-check and the called reply is the same token for token. Decode at
  32.0 tokens/s replayed and 36.0 called over 63 steps, first token after 1.29 s; the replayed run includes recording
  and the self-check, and which way replay goes over a longer reply is not yet measured.
- **Prefill, profiled** (2026-12-21, 5060 Ti, the plan at a 3,072 context: 130 experts a layer on the device, 126 in
  pinned host memory, 1,024-row chunks). `ProfileModel --model qwen4 --quantization q4_0 --phase prefill --seq-len
  2134`: 9.71 s at best of three, 220 tokens a second. Under Nsight Systems the grouped Q4_0 expert GEMM is 9.17 s of
  the 9.73 s of kernels, 94%; the DeltaNet's chunked rule 0.14 s, the sparse prefill attention 0.03 s, every other
  kernel 0.28 s together. The GEMM reads the host stack in place, as decode does, and it reads it more than once a
  chunk: the combine pass runs in four launches of 256 tokens, the tokens the dead gated buffer holds, each reading
  every expert's down rows again, and an expert routed more than 64 rows is read once per 64-row tile. A gated pass
  over a full chunk takes 54 ms a layer, about 3 GB/s of the host stack; over the last chunk's 86 tokens, 16 ms, about
  10 GB/s (*arithmetic*: 126 experts of 1.31 MB of gate and up rows). Section 6's *Prefill streams*, not yet built
  then, is what removes it (step 2 below): each layer's host experts copied once a chunk at the link's ~24 GB/s is 9.9 GB, 0.41 s a
  chunk, so this prompt's three chunks would take about 1.2 s of copies beside 0.45 s of other kernels (*arithmetic*,
  the link rate from `../../../Deployment/LayerSplit.md` 2), against 9.2 s today.
- **At the agentic context, beside the master** (2026-12-21, 5060 Ti, ProfileModel's decode phase: 65,408 random tokens,
  then 128 decoded at that depth, one run each, no warm-up). Both fit 65,536 with 1,024-row chunks.

  | | Gemma 4 26B-A4B Q4_0, FP8 global cache | Qwen 4 35B-A3B, Q4_0 experts split |
  |---|---|---|
  | Load | 6.4 s | 55 s |
  | Device after load | 96 MiB free | 160 MiB free; 112 experts a layer on the card, 144 in pinned memory |
  | Prefill to 64K | 20.8 s, 3,150 tokens/s | 469 s, 139 tokens/s |
  | Decode at 64K | 102 tokens/s | 32.1 tokens/s, the same as at 2K |

  Qwen 4's run was a process's first prefill, the n-gram table's rows read cold from the SSD, about 147 s of it
  (step 2 below). Qwen 4's prefill rate falls from 220 tokens/s at 2K to 139 here. Neither cause is profiled at this length: more
  experts in host memory (144 a layer against 126), and the sparse prefill attention, which past 2,051 tokens reads
  2,051 keys for every query. Streamed prefill bounds the copies at about 0.45 s a chunk, about 29 s for 64 chunks
  (*arithmetic*: 144 experts x 40 layers x ~1.8 MB at ~24 GB/s); what the attention then costs is measured once it is
  built. No quality is compared here: Gemma's recall at 64K is `../../../Tools/ContextProfile.md`'s, and Qwen 4's is *Recall at depth*
  below.

**Phase F, step 2 -- prefill streams** (built 2026-12-21; section 6). `CudaExpertStaging` holds two device slots, each
the size of one layer's host experts, and a copy stream. Before each layer's grouped GEMM the bank waits for its copy;
after it, the slot is freed and the copy of the layer two on starts in it, so a layer's copy runs while the layer
before it computes. The bank has a second address table pointing its host experts at the slot, so the kernels and
their arithmetic are the in-place read's, bit for bit. A slot that already holds a bank is not copied again. A
decode step reads host experts in place and never waits on the copy stream, so replay is untouched; a decode of several
tokens copies the ones it is routed to into the slots (decision 7).

- **Gate.** The staged bank is bit-identical to the bank held whole on the device, three banks through two slots, in
  and out of order (`Q4_0_StagedSplitBanks_BitIdenticalToTheBankOnTheDevice`); every Qwen 4 test passes with every
  prefill streamed, the 35B's split parity and its save and return among them.
- **Measured** (2026-12-21, 5060 Ti, ProfileModel). The slots take the room of 6 to 8 experts a layer.

  | Prompt, context | In place | Streamed |
  |---|---|---|
  | 16 tokens, 3,072 | 744 ms (130 experts a layer on the card) | 454 ms (124) |
  | 64 tokens, 3,072 | 1,080 ms | 462 ms |
  | 256 tokens, 3,072 | 1,767 ms | 461 ms |
  | 2,134 tokens, 3,072 | 9.71 s, 220 tokens/s | 1.26 s, 1,700 tokens/s |
  | 65,408 tokens, 65,536, cold | 469 s, 139 tokens/s (112 on the card) | 193 s, 339 tokens/s (104) |
  | 65,408 tokens, 65,536, after a warm-up | | 46.3 s, 1,413 tokens/s (104); with the merged selected prefill, 30.9 s, 2,115 tokens/s |
  | Decode at 64K | 32.1 tokens/s | 31.5 tokens/s |

  A short prompt cost one copy of every host expert, about 0.46 s, whatever its length. A chunk under 512 tokens now
  copies only the experts it is routed to (section 6). Same weights, ranking and card, 3,072-token context, five runs
  after a warm-up, the fastest (2026-12-21):

  | Prompt | Every host expert | Routed experts | llama.cpp |
  |---|---|---|---|
  | 16 random tokens | 454 ms | 193 ms | 111 ms |
  | 64 random tokens | 462 ms | 247 ms | 364 ms |
  | 256 random tokens | 461 ms | 350 ms | 428 ms |
  | 16 tokens of text | | 174 ms | |
  | 256 tokens of text | | 389 ms | |
  | 1,024 tokens of text | 469 ms | | |

  The 512-token line is from the traces' routing (*arithmetic*: a 1,024-token chunk reaches 99 of 132 host experts a
  layer, a 256-token one 70), not from a timing at 512. The routed copy reads host memory through the
  multiprocessors, slower than the copy engine and not overlapped with the layer before, so it wins only while it moves
  much less. At 16 tokens the copy is about 50 ms (*arithmetic*: 17 experts x 40 layers x 1.8 MB at 24 GB/s); the other
  130 ms are not yet profiled.
- **Gate for the routed copy.** Short and long prefills interleaved over three banks with weights of their own and two
  slots, each equal bit for bit to the bank held whole (`Q4_0_StagedSplitBanks_ShortAndLongPrefillsInterleaved`), and
  every Qwen 4 test, the 35B's split parity among them; with the copy disabled, that test and three Qwen 4 tests fail.
- **Past 64K** (2026-12-21, 5060 Ti, random tokens). At a 131,072-token context the plan holds 84 experts a layer on
  the card (124 at 3K, 104 at 64K), and a 130,048-token prompt takes 87.4 s the first time and 76.7 s after,
  1,696 tokens/s. A 262,144-token context failed at load with a bare `bad allocation`: the plan did not read the pinned
  limit, and the load pins two 256 MiB staging buffers beside the experts. With the limit read (section 6): 262,144
  would pin 15.29 GiB and the system pins 14.75 GiB, so it is refused; an automatic context up to it plans 229,376
  tokens, 56 experts a layer on the card and 14.63 GiB pinned, and loads (a 1,024-token prompt in 667 ms). An 8-bit
  KV cache is what would buy the rest.
- **Cold and warm at 64K.** The 64K rows marked cold are a process's first prefill: about 147 s of the 193 s is the
  n-gram table's rows read from the SSD the first time (5.1), which the OS file cache then holds. Profiled warm
  (nsys, 2026-12-21): 47 s, the GPU busy 44 s of it, every kernel at its 16K and 32K speed, the expert copies at
  24 GB/s throughout. The largest cost is the sparse attention's selected prefill, 20.3 s: 32.7 ms a layer and chunk
  whatever the position, about 34 GFLOP each (*arithmetic*: 1,024 queries x 2,051 keys x 16 heads x 256 x 4), so about
  1 TFLOP/s. The indexer's scoring is 5.9 s, linear in position as it should be; the expert GEMMs 5.2 s, the dense GEMMs
  4.8 s and DeltaNet 4.6 s.
- **The selected prefill, merged** (2026-12-21; the design is in `Dnn/Models/Qwen4/Qwen4.md` 9, phase 5). Neighbouring queries choose
  much the same keys, so eight share one merged list and the packed flash kernel. Warm 64K: 46.3 s to 30.9 s, the
  attention 20.3 s to 2.7 s; 16,384 tokens in 6.6 s (2,471 tokens/s); 2,134 tokens unchanged, since only the last 86
  see past the selection's width. The same random prompt before and after.
- **The link is now the limit.** Profiled again at 64K: the expert copies take 28.5 s of the 31.1 s (689 GB, 24 GB/s)
  and the kernels 26.7 s beside them, so the card waits about 4.5 s. A faster kernel no longer shortens a long prefill
  much; fewer copied bytes a token does, by a longer chunk or more experts on the card.
- **Cold, with the rows prefetched** (2026-12-21; 5.1). The table's file cache emptied, 64K in one process: 37.1 s the
  first time (1,765 tokens/s), 30.9 s the second. The 6.2 s between them is about 0.1 s a chunk, the drive's time for
  its rows. Before both changes the first took 193 s.
- **The chunk is the other lever.** The copies cost the same per chunk, so a longer chunk spreads them over more
  tokens: about 0.4 ms a token at 1,024 rows, 0.05 ms at 8,192 (*arithmetic*). A longer chunk takes device memory the
  experts would otherwise hold, and the planner chooses between them. Reported, not verified (no card or format given):
  a Strata field report on this model moved from a 5,120-token to an 8,192-token chunk path and its median prefill from
  about 1,900 to about 2,600 tokens/s over 16K to 128K prompts.
- **The chunk length, by arithmetic** (2026-12-21). A further 1,024 rows of activations take 530 MiB, 8 experts a
  layer. At 2,048 rows and 96 experts a warm 64K prefill's copies fall from 28.5 s to about 15 s, below the kernels'
  26.7 s, which then set the time; 4,096 rows would take 24 experts a layer and gain nothing more. So 2,048 is the one
  worth measuring, for a few seconds at 64K.
- **The 2,048-row chunk, measured** (2026-12-22, 5060 Ti, random tokens, warm, `ProfileModel --prefill-chunk`, at the
  network, each chunk with the experts its memory leaves room for). Seconds:

  | Prompt | 64K context, 1,024 | 64K, 2,048 | 131K context, 1,024 | 131K, 2,048 |
  |---|---|---|---|---|
  | Experts a layer on the card | 104 | 96 | 84 | 74 |
  | 200 tokens | | | 0.32 | 0.33 |
  | 1,024 | 0.46 | 0.48 | | |
  | 2,048 | 0.91 | 0.59 | | |
  | 7,558 (Mila Assistant's first prompt) | | | 3.98 | 2.40 |
  | 8,192 | 3.64 | 2.51 | | |
  | 65,408 | 30.8 | 26.7 | | |

  The answers are the same to within the noise: on section 9.2's document the KL to BF16 is 0.0342 at either chunk.
  The experts given up move to pinned host memory, whose limit sets the longest context: at 229,376 and at 196,608 the
  2,048-row network could not pin its load staging, where 1,024 rows loads at 229,376 (7,558 tokens in 4.58 s).
  **Built** (2026-12-22): the context length is decided at 1,024 rows, and 2,048 is taken only when that same context
  still fits the card and what the system will pin with 256 MiB to spare (`Qwen4Model::withLongerChunks`), so the
  longer chunk never costs context. On the 5060 Ti a 32,768-token context plans 2,048 rows with 106 experts a layer on the card, and the
  automatic one, 229,376 and held there by host memory, stays at 1,024. Mila Assistant plans the automatic context, and
  gains the longer chunk with the FP8 cache it now takes (9.9).
- **The 64K read, profiled again and shortened** (2026-12-23, 5060 Ti, 65,408 random tokens, warm, FP8 cache, 262,144
  context, `ProfileModel` at the network). At the FP8 cache's context the 64K read stood at 27.2 s with 2,048 rows and
  26.2 with 4,096. Kernels and copies overlap, and at 2,048 rows the copies are 18.7 s of it, at 4,096 about 10. The
  kernels were 26 s: the indexer's scoring 6.8, the dense GEMMs 5.4, DeltaNet 5.1, the experts 4.1, the selected
  attention 3.2. Each change measured alone, in this order, seconds:

  | | 2,048 rows | 4,096 rows | Experts a layer on the card |
  |---|---|---|---|
  | Before | 27.16 | 26.20 | 76, 58 |
  | The indexer's scoring on the tensor cores | 21.88 | 20.85 | 76, 58 |
  | The delta rule's prefill on the tensor cores | 19.00 | 17.79 | 76, 58 |
  | Working memory laid over itself | 18.76 | 17.72 | 92, 82 |

  3,072 tokens went from 1.12 and 0.94 s to 1.00 and 0.79.
  - *Scoring* (`score_tiles_kernel`): 16 queries against 16 compressed keys a tile, a head at a time, 0.64 s against 6.8. It
    chooses the same keys as the scalar kernel, which decode and FP32 keep.
  - *The delta rule* (`GatedDeltaRule.Mma.cu`): the chunked form of `Dnn/Models/Qwen/Qwen3.8.md` with its products on the tensor cores.
    They multiply BF16 and accumulate FP32, so the FP32 state, solution and triangles are each the sum of two BF16 values, about
    17 bits. 4,096 steps of 32 heads take 2.7 ms against 9.7, within 1.2e-4 of the recurrence in double precision at the published geometry.
    Qwen 3.8 runs it too; its prefill is not timed.
- **Working memory laid over itself** (built 2026-12-23). The ten indexers each held their own scores, queries, keys and
  selections, and the per-layer embedding its own activations: 1.2 and 0.24 GiB at 2,048 rows. All but what crosses
  calls (the compressed keys, the open block, the embedding's output) are now slots of the one workspace, and the slots of the
  attention, the DeltaNet, the feed-forward and the embedding, never live together, lie over one another in one arena
  (`DeviceArena::restart`). It returns 16 experts a layer at 2,048 rows and 24 at 4,096.
- **The 4,096-row chunk** (built 2026-12-23). It now leaves 82 experts a layer on the card at 262,144 tokens, more than 2,048
  rows did before, and 10 fewer than 2,048 does now. It reads 3,072 tokens in 0.79 s against 1.00, and 64K in 17.7
  against 18.8, so it is offered first; the planner falls to 2,048, then 1,024, where the context would not fit beside it or
  the system would not pin its experts with 256 MiB to spare.
- **What a written token costs** (2026-12-23, 5060 Ti, 84 experts a layer, 200 greedy tokens after 3,000; nsys). 18.0 ms at the
  median. The dense layers' BF16 products are 11.9 of the 17.4 ms of kernels and run at the card's memory speed: the head reads
  its 1,017 MB at 427 GB/s of the card's 448. The experts are 2.6 ms, DeltaNet 0.75, the router 0.4, a greedy choice 0.37. So
  what is left without storing a weight in fewer bits is small; a faster reply is a drafted one, or open decision 2's
  FP8. One lossless piece was taken: a matrix of four rows waited on each load in turn, 6.9 us and now 4.3, 0.2 ms a token.
- **What a person waits for in Mila Assistant** (2026-12-21, its round records; automatic context, 229,376). The first
  message of a chat was a 7,558-token prompt, about 4,350 of them the tools and 3,000 the system prompt's words, and 5.5 s
  to the first token. A second chat, 7,769 tokens, took 5.1 s: this family resumes only at the end of the last prompt or
  reply, since a DeltaNet state cannot go back, so a new chat shares nothing with the one before however alike they
  are. **Built** (2026-12-22, `../../Core/Generation/PromptCaching.md` 4.8): a state is kept at the end of the system prompt, and a new chat
  resumes there. Driven on `mila-session`, both models at their automatic context, the first message of the second chat:
  0.49 s to its first token on Qwen 4 against 3.8 s for the first chat, 0.09 s against 0.93 s on Gemma 26B-A4B. The
  first prompt is 4,696 tokens since the system prompt was rewritten the same day, 7,558 before.
- **The wait deep in a conversation, protocol written before the run** (2026-12-22, `Lib/Tools/ReplyLatency`,
  `mila-reply-latency`). Interactive use is judged on quality, then
  latency, then rate, and the timings above are of prompts read from empty. Here a conversation of 3,072 or 65,536
  tokens of text is on the device and a message of 16, 64 or 256 more is sent; the wait is from sending to the reply's
  first token, the median of five after a warm-up. An engine compared is given the same text, lengths and an 8-bit
  cache. One further message is divided among the components by the library's own observation (`../../Compute/Observability.md`
  6.3), the device made to finish at each, so its total is longer than the measured wait and is stated beside it: it
  says where to look, and the unwatched median says whether a change helped. First question: the 130 ms of a 16-token
  prompt that the expert copy does not explain.
- **The wait, measured** (2026-12-22, 5060 Ti, Q4_0, FP8 cache, 262,144 context, chunk 2,048, 76 experts a layer on the
  card; new text each message, median of five, milliseconds to the first token):

  | Message | 3,072 deep | 65,536 deep | 3,072 deep, 131,072 context, 96 experts |
  |---|---|---|---|
  | 16 tokens | 177 to 188 | 158 | 178 |
  | 64 tokens | 235 to 251 | 214 | 223 |
  | 256 tokens | 388 | 402 | 368 |

  Depth costs little, and 20 more experts a layer nothing at 16 tokens and about 5% at 64 and 256, inside the runs' own spread.
  *Where 16 tokens go* (nsys, unwatched, three messages): the pass takes 90 to 119 ms, of which the routed
  experts' copy 41 to 69, the expert kernels 12, DeltaNet 7.5. Then **75 to 84 ms go to keeping the position** the next message
  resumes from: 63 MB in 31 copies to pageable host memory, a synchronize after each. The copies themselves take
  2.3 ms, and the first token, already sampled, is returned only after them.
- **The position kept without holding the first token** (2026-12-22, built). The copies go to pinned host memory in order on
  the stream, and nothing waits for them before the token is returned, as Gemma's rings were already kept. Two things
  held it: a synchronize in each component's `snapshotState`, and one in the CUDA `copy` itself after every copy to the
  host, though its contract leaves that to a caller that gives a context. A wait cost
  about 0.85 ms after each of the 62 small converted copies. The
  first removed alone gained 5 ms, so the second was found by a profile. `copy` still waits when the host memory is pageable or no
  context is given. Same card and settings as the table above, the build before and the build after run one after the other, 3,072 deep:

  | Message | Before | After |
  |---|---|---|
  | 16 tokens | 190 | 116 |
  | 64 tokens | 244 | 172 |
  | 256 tokens | 399 | 325 |

  Qwen 3.8 shares the components, so it has the change; its wait is not timed. The copies take 63 MB of pinned memory a
  position, in the room of the load's two staging buffers (512 MB), which are freed before the first prompt.
- **Beside llama.cpp and Strata, one test** (2026-12-23, the 5060 Ti alone, 262,144 context, an 8-bit KV cache in each). One
  HTTP client for all: chat messages, thinking on, the publisher's sampling, no seed, two warm-up replies not counted, then
  four 512-token replies (an explanation, code, a story, an edit of a file), a 60,901-token document read and answered in 512
  tokens, and five short messages behind it. Three rounds, the order turned by one each, one engine at a time, 25 to 26 GB of
  host memory free before each. Mila `0.21.0-dev+215` through the Python binding behind a streaming shim, since the inference
  server sends a reply whole (`../../../Apps/Server/InferenceServerWire.md` phase 4); llama.cpp b13579, `--moe-cache-fit -ub 2048 -fitt 256
  -lm dio`, its published draft head at its defaults; Strata 0.1.93 at the settings it chooses. Strata drafts in every run: no
  switch turned it off. All measured, the mean of three rounds and their range:

  | Tokens a second | Mila | Mila, drafting | llama.cpp | llama.cpp, drafting | Strata, drafting |
  |---|---|---|---|---|---|
  | Explanation | 47.9 | 53.1 | 66.3 | 73.4 | 50.7 |
  | Code | 47.8 | 55.2 | 67.2 | 77.2 | 39.9 |
  | Story | 49.1 | 53.3 | 68.3 | 71.5 | 60.0 |
  | Edit of a file | 46.2 | 58.9 | 62.9 | 82.0 | 64.3 |
  | Behind 60,901 tokens | 47.0 | 59.8 | 64.1 | 74.6 | 62.9 |
  | **Writing, all five** | 47.6 (46 to 48) | 56.1 (55 to 58) | 65.8 (65 to 66) | 75.7 (75 to 76) | 55.6 (54 to 57) |
  | **Reading 60,901** | 3,723 | 3,679 | 1,423 | 1,336 | 3,504 |
  | First token, a short message behind it, ms | 278 | 300 | 493 | 634 | 296 |
  | Host memory left at the lowest, GB | 9.0 | 7.6 | 1.7 | 0.6 | 0.2 |
  | Pinned at the most, GB | 12.6 | 13.9 | 10.0 | 10.7 | 8.2 |

  *The weights are not equal*, read from each file's header:

  | | Mila | llama.cpp | Strata |
  |---|---|---|---|
  | Routed experts | Q4_0 | Q4_K | its own 4-bit format, not confirmed |
  | Output head, attention, DeltaNet, shared experts | BF16 | Q8_0 | Q8_0 |
  | Feed-forward residual pair | BF16 | BF16 | some matrices expanded to BF16 |
  | N-gram table | FP8 | IQ4_NL | IQ4_NL |
  | Draft head | BF16, its experts too | mostly Q4_0 | 4-bit |

  At `-ub 4096`, one run each, llama.cpp reads the document at 2,009 tokens/s, 1,815 drafting, and writes at 66 and 70.
  *Mila reads fastest, starts a reply first and leaves the most memory; it writes at 0.72 of llama.cpp's rate without a draft
  head and 0.74 with one, and level with Strata.* A token takes 21.0 ms against llama.cpp's 15.2. How much of that is the
  format is not measured. *The first visible word* was timed before the draft head was in use: eight short questions
  in new chats, the median 1.77 s in Mila, 0.98 in llama.cpp, 0.76 drafting, 0.85 in Strata 0.1.89.
- **Beside llama.cpp again, with the copies of 6.1 built** (night of 2026-12-24, `0.21.0-dev+221`; the client, prompts and
  settings of the test above, three rounds, 5060 Ti). Every engine is set to a context of 262,144; the tokens in use are what a
  conversation holds. The first two rows are that test's; for the others one text of 128,005 tokens and another of 250,005 are
  read whole, three 512-token replies follow, then five short messages. Strata was not run again. Tokens a second:

  | Tokens in use | | Mila, Q8_0 dense | drafting | Mila, BF16 dense | drafting | llama.cpp | drafting |
  |---|---|---|---|---|---|---|---|
  | Under 1,300 | Writing | 72.1 | 81.1 | 53.6 | 65.8 | 68.1 | 74.9 |
  | About 61,000 | Writing | 67.9 | 82.1 | 50.9 | 65.8 | 64.8 | 73.4 |
  | | Reading 60,901 | 3,718 | 3,674 | 3,720 | 3,683 | 1,462 | 1,280 |
  | | First token, a short message, ms | 217 | 233 | 238 | 259 | 506 | 640 |
  | 128,000 | Writing | 62.2 | 70.4 | | | 60.9 | 65.7 |
  | | Reading 128,005 | 3,522 | 3,484 | | | 1,369 | 1,261 |
  | | First token, a short message, ms | 310 | 337 | | | 602 | 752 |
  | 250,000 | Writing | 55.4 | 61.7 | | | 53.3 | 52.3 |
  | | Reading 250,005 | 3,203 | 3,172 | | | 1,331 | 1,200 |
  | | First token, a short message, ms | 450 | 465 | | | 753 | 773 |

  *With Q8_0 dense layers, the format nearest llama.cpp's, Mila leads at every length*: reading by about 2.5 times, writing by
  7 to 18% with the draft head and 2 to 6% without. At 250,000 the undrafted ranges overlap (54.6 to 56.3 against 51.1 to 54.9).
  With BF16 dense layers, the default then, it writes at 0.79 of llama.cpp's rate and 0.88 drafting. At `-ub 4096`, one run each,
  llama.cpp reads 60,901 at 1,822, 128,005 at 1,833 and 250,005 at 1,662, and writes as it does at 2,048 or a little slower. The
  texts differ between lengths, so a column shows roughly how an engine slows, and a row compares the engines. Nothing above
  262,144 is tested; the model was trained to 1,048,576.
- **Agents, on `0.21.0-dev+221`** (the same night, 5060 Ti, context 262,144, FP8 cache, 17 tasks on each of Hermes Agent, Codex CLI and
  Claude Code): 50 of 51 with BF16 dense layers and 50 of 51 with Q8_0, 58.7 and 50.5 minutes. The one failure is Codex's on both, one task: the
  person asked about has two accounts and no recorded leaving date, and it stopped to say so instead of taking the later one, a fair reading.
- **Agents, on `0.21.0-dev+223`** (2026-12-25, the same tasks and settings, with the drafted round's cuts of decision 7): 49 of 51 with BF16 dense
  layers and 51 of 51 with Q8_0, 100 of 102 as on `+221`, in 48.4 and 35.2 minutes. All 877 replies ended by themselves and no edit was broken. The
  two failures, each passed 8 of 8 when repeated on the same build: Hermes Agent added up the US shop's dollars as euros, in its script and in the
  script it checked it with; Claude Code changed the one of two rows that exists, where the task said to change nothing if it could not all be done.
- **Agents, on `0.21.0-dev+224`** (2026-12-25, the same tasks and settings, after the three fixes for a batch): 50 of 51 with BF16 dense layers and 51
  of 51 with Q8_0, 101 of 102, in 44.4 and 34.8 minutes. All 881 replies ended by themselves and no edit was broken. The one failure is Codex's
  of `+221`, the account with no leaving date, for the same reason. Repeated on the same build it passed 4 of 8, and the other four gave that reason
  again. `+223` passed it on both formats and was not repeated, so whether its rate differs is not known.
- **Coding through the inference server** (2026-12-23, 5060 Ti, 262,144 context, the FP8 cache, the model at its defaults). The
  three tests of `Dnn/Models/Qwen/Qwen3.8.md` section 8, the same tasks and checks; there `fp4-cb3` ran at 65,792 tokens:

  | | Qwen 4 35B-A3B | Qwen 3.8 27B `fp4-cb3` |
  |---|---|---|
  | Hermes Agent short set | 8 of 8, 14.2 min, 0 of 12 edits broken | 8 of 8, 18.1 min, 0 of 10 |
  | Codex CLI, five turns | 7 of 7 checks, 356 s, longest prompt 30,028 tokens | 7 of 7, 600 s, 23,797 |
  | Claude Code, five turns | 7 of 7 checks, 177 s, longest prompt 21,003 tokens | 7 of 7, 501 s, 29,938 |

  One run each, so the times are not a comparison of speed alone: the replies differ in length. In the first Hermes run its
  config named the effort `high`, the template's default: unasked it sends `medium`, which this template lacks, and it did
  not recognise the server's refusal. With the refusal reworded (`../../../Apps/Server/InferenceServerWire.md` 3.6) and Hermes at its own
  settings it is refused once a session, goes on without a level, and passed 8 of 8 again, 11.7 min, 0 of 11 edits broken.
  No session here is long enough to test the context.
- **In Chat, on Windows and on Linux** (2026-12-23, 5060 Ti, `mila-chat` with its file tools, the installed package, the
  model at its defaults). One conversation of three turns on each: which items of a stock list are below their reorder
  level, add a line to a notes file in its style, and a question answered from what was already read. It passed on Windows
  with the BF16 cache and the FP8 one, and under WSL with BF16: four or five calls each, every call well formed and
  asked about first, the file changed as asked, nothing read again for the last answer. Chat opens it in about 10 to 13 s
  on Windows; under WSL 52 s, its store on the Windows drive.
- **What Chat's BF16 cache costs** (the same day). It plans 262,144 tokens now, where it was refused on 2026-12-21: 14.13 GiB
  of experts pinned, 14.63 with the load's staging. It keeps the 1,024-row chunk, where the FP8 cache takes 4,096. A
  book of 240,000 characters read in 35.7 s against 16.3, one run each. Mila Assistant takes the FP8 cache by itself (9.9), and Chat since the same
  day, by the same rule (`../../../Deployment/Deployment.md` 12.11): at its defaults it reads the book in 16.2 s, twice of two.
- **The package carries the head** (2026-12-23): `qwen4_35b_a3b_drafter_bf16.safetensors` as its `drafter`; with the copy of
  `lm_head` it holds since 2026-12-24 it is 2.00 GB, and the package 46.26 GB. From the installed file the head drafts the tokens it drafts from the converter's, 384 of 384.
  Since 2026-12-26 it is stored packed (*the platforms*, above), in the one package Mila makes of this model,
  `qwen4-35b-a3b-q4_0-q8_0`, 43.3 GB, *decided* the same day. It is in the local hub only, and published nearer the 0.21 release.
- **Read in the code first** (2026-12-22, before the run above, which refuted the first: all the expert kernels take 12 ms, not
  33 to 66). *The grouped expert kernel works in tiles of 64 rows* and
  computes all 64 for a segment holding fewer. Sixteen tokens reach at most about 100 experts a layer with one or two rows each
  (*arithmetic*, even routing), so most of the work is on empty rows: about 1.6e12 operations over the layers, 33 to 66 ms at the 25
  to 50 TOPS the 64K profile implies. A shorter tile for short segments does the same arithmetic on each row, so its
  results should be equal bit for bit. *The 16 to 256-token timings above repeat one prompt*, so its n-gram rows were
  already in the file cache; a new message reads its rows from the drive, about 0.1 s per 1,024 tokens at 64K. `mila-reply-latency`
  sends new text each time.
- **Which experts stay, from the traces** (2026-12-21, section 7's eight tasks, their decode steps replayed; a
  simulation, nothing built). Misses a token, of 320, the mean over the tasks and the worst task. A ranking is the mean
  decode use of the other seven tasks, never the task it is scored on. *Refreshed* starts there, counts the experts
  the reply uses, and every 64 tokens exchanges the least used on the card for the most used off it, 3 to 4 experts a
  token on average.

  | Experts a layer | 104 (64K context) | 124 (3K context) |
  |---|---|---|
  | Lowest-numbered (today) | 188, worst 191 | 164, worst 165 |
  | The prompt's own routing, fixed | 82, worst 99 | 65, worst 81 |
  | A ranking, fixed | 50, worst 121 | 34, worst 90 |
  | A ranking, refreshed every 64 tokens | 26, worst 40 | 17, worst 27 |
  | The prompt's own routing, refreshed every 64 | 30, worst 41 | 20, worst 29 |

  A fixed ranking serves a task unlike those it was made from badly; refreshing corrects that, and nearly removes the
  need for a ranking after the first 64 tokens. One ranking over all layers in place of the same count in each gains 1
  to 2 misses, so the count stays even.
- **Ranked placement, built** (2026-12-21). `make_expert_ranking.py` (`Lib/Tools/ExpertRouting`) writes
  `expert_ranking.safetensors`, one INT32 tensor `[layers, experts]`, each layer's experts by their mean share of decode
  use over the traces, each trace counting equally. Beside the weights, `Qwen4Model::load` reads it and holds the first
  of each row on the card; without it the lowest-numbered, as before. Which experts are held changes no logit (tested
  on the tiny model and the 35B), and the load time is unchanged. Measured on the 5060 Ti with a ranking from six of
  section 7's tasks and timed on the other two (code_report, tool_listing), real text, 1,084 prompt tokens, 256 greedy
  tokens, second of two runs:

  | Decode, tokens/s | Lowest-numbered | Ranked |
  |---|---|---|
  | 3K context, 124 experts a layer | 36.1, 36.1 | 54.5, 47.2 |
  | 64K context, 104 experts a layer | 34.0, 34.0 | 51.4, 43.7 |

  The 64K rows have 64K of memory reserved but a short reply's depth; decode at 64K depth was 31.5 tokens/s before.
  The package's own ranking is made from all eight traces. llama.cpp decodes at 57 to 61 at 3K.
- **Refreshed between decode steps** (2026-12-21; section 6, *The resident set*). The same held-out ranking and
  tasks, 3K context, 124 experts a layer, one 1,024-token reply each:

  | Decode, tokens/s | code_report | tool_listing |
  |---|---|---|
  | Ranking, fixed | 52.1 | 43.0 |
  | Ranking, refreshed every 32 tokens | 51.5 | 50.7 |

  The refresh helps the task least like the traces and costs the other about 1%. Its exchanges cost time before they
  pay off: in a 256-token reply it gained nothing over the ranking. A second reply to the same prompt, starting from
  the placement the first left, decodes at 55 to 57 tokens/s at 3K and 53 to 55 at 64K. Without a ranking the first
  256 tokens decode at 39, against 36 with the lowest-numbered experts fixed. Replay is kept on the 35B. Metal reads
  every expert from unified memory, so it has nothing to refresh.
- **What a decode step costs** (2026-12-21, 5060 Ti, 124 experts a layer, 128 tokens after 2,134): 29.6 ms, 33.7
  tokens/s. Profiled over 48 tokens: the expert gathers 12.7 ms, which agrees with 164 misses at the link's 0.073 ms
  each; the dense layers' BF16 products 11.9 ms; everything else about 2.7 ms. *Arithmetic* from those: the fixed
  ranking gives about 50 tokens/s at 3K and 46 at 64K, the refreshed set about 52 and 50. Then the BF16 products are
  the largest cost. Held at FP8, as llama.cpp's Q8_0 holds them, they would read half the bytes and free more than
  2 GB for experts; that is open decision 2, measured there and set aside. The KV cache is the other device-memory lever
  (open decision 9).
- **MTP** is decode only, and whether it pays here is measured with it on and off at the same settings: its verify
  reads up to 8k experts a layer for k drafted tokens, many from host memory, and its own layer is one more bank.
- **Against llama.cpp** (2026-12-21, 5060 Ti, b13579, ggml-org's `Qwen4-35B-A3B-GGUF` Q4_K_M; llama-bench fitted to
  the card for the context, `-fitt 256`, flash attention, micro-batch 2,048, its fastest of 512 and 2,048 at 2K; F16 KV
  cache against Mila's BF16, the same bytes). Its routed experts are Q4_K, 4.5 bits as Q4_0 is, so an expert crosses
  the link in the same bytes. The rest is Q8_0 against Mila's BF16, but for the feed-forward block's residual pair and the
  indexer, which it holds at BF16 (the published file's header, read 2026-12-23); that leaves Mila fewer experts on the card.

  | | Mila, streamed | llama.cpp |
  |---|---|---|
  | 16-token prompt | 454 ms; 193 ms with the routed copy | 111 ms |
  | 64-token prompt | 462 ms; 247 ms | 364 ms |
  | 256-token prompt | 461 ms; 350 ms | 428 ms |
  | 2,134 tokens, 3K context | 1,700 tokens/s | 1,658 tokens/s |
  | 65,408 tokens, 64K context, warm | 2,115 tokens/s, 30.9 s | 1,875 tokens/s, 35 s |
  | Decode, 3K context | 32 tokens/s | 57 to 61 tokens/s |
  | Decode at 64K | 31.5 tokens/s | 54.6 tokens/s |

  Where they differ. llama.cpp computes the experts it holds in host memory on the CPU, its decode graph crossing
  between the CPU and the card 82 times a token, where Mila's card reads them over the link; a long prompt it moves to
  the card, as Mila's streamed prefill does, and at 2K the two are level. llama-bench warms up before it measures, so
  its rows compare with Mila's warm ones. A short prompt it
  computes on the CPU in about 0.1 s, where Mila copied every host expert once, 0.46 s, and now copies the ones it is
  routed to, 0.19 s at 16 tokens.
- **vLLM's published recipe** (`recipes.vllm.ai/Qwen/Qwen4-35B-A3B`, read 2026-12-21) gives settings, no rates, and
  nothing for a 16 GB card: one H100-class GPU or larger, 39.7 GB of FP8 weights resident, the 20.5 GB FP8 n-gram table
  in host memory. Its defaults, which a comparison states beside ours: an NVFP4 KV cache with FP8 indexer keys; MTP
  with 3 drafted tokens (so the MTP measurement here uses k = 3); a `qwen4` tool-call and reasoning parser, so the
  model has a tool-call format the card does not describe, read from Qwen's chat template. Its sampling and effort
  levels are section 2's. On AMD, prefill recorded in graphs of up to 8,192 tokens cut the first token of a
  1,500-token prompt by 65%.
- **Recall at depth** (2026-12-21, 5060 Ti, `ContextProfile run qwen-4-35b-a3b-q4_0 --arms fit,recall`, the
  protocol of `../../../Tools/ContextProfile.md`: greedy, 12 conversations a band, 96 trials a cell; Q4_0 experts, BF16 rest and
  BF16 cache, prefill chunk 1,024 at every band). Every band fits, up to the planned 229,376 with 56 experts a layer on
  the card. Exact recall, percent, by where the record sat:

  | Band | 0% | 25% | 50% | 75% | end | never planted |
  |---|---|---|---|---|---|---|
  | 16,384 | 100 | 100 | 98 | 100 | 100 | 0 |
  | 32,768 | 100 | 100 | 100 | 100 | 100 | 0 |
  | 65,536 | 100 | 100 | 100 | 99 | 99 | 0 |
  | 131,072 | 100 | 98 | 99 | 95 | 96 | 0 |
  | 229,376 | 100 | 98 | 97 | 96 | 90 | 0 |

  Gemma 4 26B-A4B's weakest cells at 64K are 94 and 92 of 96, and past its card at 128K 78 and 79
  (`../../../Tools/ContextProfile.md`). The weakest depth here is the most recent record at the longest band; the answer's
  log-likelihood rises with depth, from 0.001 nats a token at 16K to 0.048 at the end of 229K. A key never planted
  is never answered with a value; in the 16K probe, 7 of 8 such replies were a call to a `get_record` tool the
  conversation never declared, which the tool-call arm will have to count. Reliable depth on recall alone is
  131,072; tool-call fidelity is measured below.
- **Instruction retention, thinking off** (2026-12-21, 5060 Ti, `Qwen4InstructionRetentionCudaTests.DISABLED_Q4_0_ToThePlannedContext`,
  the protocol of `../../../Tools/ContextProfile.md` that Gemma ran: a system instruction, a PG-19 book to the length, one
  question, thinking off, greedy, a 256-token reply; two books, three instructions; the same weights and BF16 cache as
  recall; 42 minutes). Held of 6, with the cuts, replies that reached 256 tokens before an instruction judged at their
  end:

  | Length | 2,048 | 16,384 | 64,512 | 97,280 | 130,048 | 228,352 |
  |---|---|---|---|---|---|---|
  | Held | 2 | 2 | 4 | 4 | 2 | 3 |
  | Cut | 2 | 2 | 0 | 2 | 2 | 2 |

  *Begin with BANANA* held in all 12; *end with OVER* held in both replies that finished, the other 10 cut. Every
  other miss is *three words, all capitals*: always a terse answer, but lowercase at 2K and 16K and from 64K capitals
  of two or four words. No instruction fades with depth to 228,352; the misses are that rule's strictness and the
  reply budget. Gemma 26B-A4B on the same protocol: 4 of 6 at 64K, 96K and 128K (`../../../Tools/ContextProfile.md`). Not the
  model at its defaults (thinking on, the card's sampling and reply budget), so a comparison of the two on one
  protocol, not a measure of either as the Assistant runs it.
- **Instruction retention at the model's defaults** (2026-12-22, 5060 Ti,
  `DISABLED_Q4_0_ThinkingAtTheModelsDefaults`): the same prompts, instructions and books, thinking on at the
  template's default effort (`high`), the card's thinking sampling (1.0 / 20 / 0.95) seeded per prompt, one sample
  a prompt, 8,192 tokens of room; each length is the prompt alone, and the answer after the reasoning is judged. 51
  minutes.

  | Length | 2,048 | 16,384 | 64,512 | 97,280 | 130,048 | 221,120 |
  |---|---|---|---|---|---|---|
  | Held of 6 | 6 | 6 | 4 | 5 | 4 | 6 |

  31 of 36, none cut and none out of room: the reasoning took 57 to 651 tokens, a mean of about 300 at every
  length. *BANANA* held in all 12; *OVER* in 10, its two misses answers that simply ended without it (64K and
  128K, book 30312); *three capitals* in 9, its three misses four words on book 3608 ("FRANK OWEN SEEKS
  SOCIALISM"). Thinking off read 17 of 36 on the same prompts, 10 of its misses replies cut at 256 tokens.
  Gemma 26B-A4B at its defaults, the same protocol: 26 of 30 to 128K against Qwen 4's 25, thinking about four times
  as long; it does not reach 221K on this card (`../../../Tools/ContextProfile.md`).
- **Tool-call fidelity at the model's defaults** (2026-12-22, 5060 Ti, `ContextProfile run qwen-4-35b-a3b-q4_0
  --arms fit,tools --thinking`, section 4.5): four tools declared, a history of `read_document` reads filling the
  band, eight requests a conversation and three conversations a band; thinking on, the card's sampling, 8,192 tokens
  of room. 25 minutes.

  | Band | 16,384 | 32,768 | 65,536 | 131,072 | 229,376 |
  |---|---|---|---|---|---|
  | Exact of 24 | 23 | 24 | 24 | 24 | 23 |

  118 of 120, every call well formed, none out of room, the reasoning 24 to 39 tokens a request on average. Both
  misses are `read_document` for a document the history never read, answered by saying so; the arm drew that
  document from all of PG-19 until 2026-12-24, so the request was ambiguous rather than the reply wrong
  (`../../../Tools/ContextProfile.md` 4.5).
  Gemma 26B-A4B, the same arm: 120 of 120 to 128K. 24 trials a band cannot tell the two apart.

**Phase F -- the cache.** The model on one card, the bank in pinned host memory, slots sized from phase E.
*Gate:* logits equal phase C's with every expert resident, then with the cache on (the cache changes where weights are
read from, not what is computed); decode replays. Then time per task on agentic tasks and the decode rate of a
conversation, on the 4070 and on the 5060 Ti; the decision to ship, and in which roles, follows those measurements.

**Phase G -- the product.** The precision plan and export through `Tools/ExportArtifact`; the footprint in
`MemoryStats` and `planDeployment` (the bank's host bytes, the slots, the table's file); `reasoning_effort` and
`preserve_thinking` in the protocol; Chat, MIS and Mila Assistant running it by its store name, and its roles there
(`../../../Direction/DynamicDeployment.md`).

---

## 9. Open decisions

1. **Experts' format.** At most ~4.5 bits fits host memory (4). Three arms, each measured by KL divergence against
   BF16 (phase C's gate): Q4_0, Mila's FP4, and NVIDIA's NVFP4 experts (*decided*). Phase C runs on the formats Mila already has; the comparison follows it.
   - **NVIDIA's build** (`nvidia/Qwen4-35B-A3B-NVFP4`, posted 2026-12-14, Apache 2.0, post-training quantization with
     Model Optimizer): the routed experts at NVFP4, W4A4 (E2M1 in blocks of 16, an E4M3 scale per block, an FP32
     scale per tensor, a static input scale); the n-gram table at FP8 with one scale, Qwen's layout, alone in its
     first shard (20.48 GB); everything else BF16; 46.88 GB in all. The KV cache is not quantized
     (`kv_cache_quant_algo` null), and its scores were run with a BF16 KV cache and no MTP (*published*, its
     `hf_quant_config.json` and card, read 2026-12-21), like for like with Mila's runs so far. At `reasoning_effort`
     `xhigh` and the thinking sampling, its six benchmarks match BF16 (GPQA Diamond 86.70 against 86.53, Terminal-Bench 2.1 85.67 against
     83.71) (*published*, its card, read 2026-12-20). No KL divergence is published.
   - **Why it is an arm.** Its experts were calibrated from BF16, where a Q4_0 or FP4 bank converted from Qwen's FP8
     build is quantized twice. At 4.5 bits a weight (arithmetic: 4 + 8 / 16) it is the bank size section 4 assumes.
   - **What Mila would run.** NVFP4 weights with BF16 activations (W4A16), decoded in the bank's kernels, so the
     same weights run on the 4070, the 5060 Ti and Metal. FP4 activations need Blackwell's FP4 tensor cores, so W4A4
     would run on the 5060 Ti alone; it is not proposed. W4A16 is not the configuration NVIDIA evaluated, so its card's
     scores do not carry over: the arm is measured like the others.
   - **What it needs.** NVFP4 as a weight policy, the sibling of `PerGroupFp4` that `../../Components/MixtureOfExperts/MixtureOfExperts.md` 7.1
     plans, its scales carried as companion tensors, and the bank's decode and grouped prefill kernels reading it:
     `Lib/Src` work, agreed before it starts. Only the expert shards (2-4, ~26.4 GB) are needed if the table equals
     Qwen's bytes.
   - Published comparisons for scale: bartowski's Q4_K_M has a mean KL divergence of 0.059 against BF16 and
     kenwaylabs' all-NVFP4 build 0.108, falling to 0.053 with attention, linear attention and the shared expert at
     FP8 (*published*, model cards, 2026-12-19).
2. **What is held at higher precision.** Every card read keeps the router and the gated residual high, most keep the
   indexer, the shared expert and attention at 8 bits or more. NVIDIA's and Qwen's own builds quantize only the routed
   experts and the n-gram table, everything else BF16; with the bank in host memory (4) that costs ~5.6 GB of device
   memory (arithmetic, section 4), so it is the first plan measured. Mila's roles are `Dnn/Models/Qwen4/Qwen4.md` 10's question 6.
   - **The dense layers at FP8, measured** (2026-12-22, 5060 Ti, `Lib/Tools/QuantizationDivergence`). KL divergence of
     the next-token distribution from BF16's, beside Q4_0 experts. The dense weights are Qwen's BF16; the BF16 arm's
     experts are its FP8 build's expanded, so Q4_0's own figure is against those. *Replies*: 9,069 positions of eight
     replies the Q4_0 model wrote to agentic prompts, all within 2,047 tokens. *Document*: 8,191 positions of
     `../../Quantization/Quantization.md` as plain text, most of them past the 2,051 tokens where selection begins. The FP8 values equal
     the library's own bit for bit, checked at every run.

     | FP8 beside Q4_0 experts | BF16 size | Replies, KL | added | Document, KL | added |
     |---|---|---|---|---|---|
     | none | | 0.0378 | | 0.0338 | |
     | none, half the prefill chunk | | 0.0386 | 2% | 0.0339 | 0% |
     | embedding | 970 MiB | 0.0382 | 1% | 0.0338 | 0% |
     | head | 970 MiB | 0.0387 | 3% | 0.0354 | 5% |
     | shared experts | 240 MiB | 0.0390 | 3% | 0.0340 | 1% |
     | gated residuals | 640 MiB | 0.0389 | 3% | 0.0339 | 0% |
     | DeltaNet projections | 1,920 MiB | 0.0411 | 9% | 0.0362 | 7% |
     | attention projections | 520 MiB | 0.0409 | 8% | 0.0370 | 10% |
     | **all but the DeltaNet and attention projections** | 2,820 MiB | 0.0401 | 6% | 0.0360 | 7% |
     | all but the gated residuals | 4,620 MiB | 0.0457 | 21% | 0.0411 | 22% |
     | all | 5,260 MiB | 0.0450 | 19% | 0.0419 | 24% |

     The half chunk is the same arithmetic in another order, so it is the measurement's own noise. Over the eight
     replies the projections together add 0.0071 +- 0.0012 (standard error, paired by reply), worse in all eight; all
     but the projections adds 0.0025 +- 0.0010. The replies' log-likelihood is no measure here, since the Q4_0 model
     wrote them; on the document it moves by at most 0.003 nats in any arm. No arm steps up where selection begins.
   - **Q8_0 is not FP8** (2026-12-23, the same tool, texts and BF16 references; every dense weight and gated residual replaced).
     Mila's `PerChannelFp8` is E4M3, three mantissa bits, with one scale for an output row; Q8_0 is an 8-bit integer with an FP16 scale for every 32
     weights, 8.5 bits a weight. On the output head FP8 is 2.65% from BF16 (root mean square) and Q8_0 0.58%.

     | Beside Q4_0 experts, KL to BF16 | Replies | added | Document | added |
     |---|---|---|---|---|
     | none | 0.0376 | | 0.0338 | |
     | none, half the prefill chunk | 0.0380 | 1% | 0.0334 | -1% |
     | BF16 in 12 bits, plain | 0.0382 | 2% | 0.0335 | -1% |
     | Q8_0, the output head alone | 0.0376 | 0% | 0.0338 | 0% |
     | Q8_0, the gated residuals left BF16 | 0.0390 | 4% | 0.0345 | 2% |
     | Q8_0 | 0.0398 | 6% | 0.0352 | 4% |
     | FP8 | 0.0466 | 24% | 0.0414 | 22% |

     So FP8's figures say nothing of llama.cpp's or Strata's dense weights: Q8_0 adds about a fifth of what FP8 adds, a little
     over the measurement's own noise. *Not measured:* whether any of these changes a task's result.
   - **The dense format by kernel time, one row and several** (2026-12-23; kernels on their own, not in the library). Every dense
     product of a decode step, the package's own 381 matrices on the 5060 Ti and one of each shape, times its count, on the M1 Pro.
     The several rows are sequences decoded together (`../../../Direction/DynamicDeployment.md` 6), every weight read once for all of them, on the shape of `CudaDecodeRows.cu` and
     of Metal's lanes. Outputs are within 0.7% of BF16's for Q8_0 and 0.002% for the exact 12 bits. Milliseconds a step:

     | | BF16 (FP16 on Metal) | Q8_0 | 12 bits, exact | 12 bits, plain |
     |---|---|---|---|---|
     | Size, MiB | 4,290 | 2,279 | 3,390 | 3,218 |
     | 5060 Ti, 1 row | 11.81 | 7.14 | 10.39 | 9.35 |
     | 5060 Ti, 2 rows | 11.90 | 7.84 | 12.21 | 10.00 |
     | 5060 Ti, 4 rows | 11.92 | 7.88 | 12.49 | 10.02 |
     | 5060 Ti, 8 rows | 11.97 | 7.85 | 14.44 | 10.05 |
     | M1 Pro, 1 row | 26.89 | 15.25 | 24.57 | 21.52 |
     | M1 Pro, 2 rows | 26.80 | 14.99 | 24.36 | 21.69 |
     | M1 Pro, 4 rows | 27.76 | 17.84 | 31.79 | 24.31 |
     | M1 Pro, 8 rows | 36.25 | 32.80 | 58.20 | 36.11 |

     The exact 12 bits lose to BF16 from two rows on CUDA and four on Metal: each correction is a scattered read repeated for every row.
     Q8_0 is fastest at every count on both. The gated residuals gain from it only at one row on CUDA (1.51 ms against
     2.09; 2.11 against 2.22 at eight), and are the part of the model where it adds the most divergence for its size.
     *Arithmetic:* Q8_0 with the residuals at BF16 takes 7.7 ms for 11.8 at one row and frees 1.7 GiB.
   - **Built: Q8_0 beside Q4_0 experts** (`WeightQuantization::Q4_0Q8_0`, `q4_0-q8_0`; `../../Quantization/Quantization.md` *Q8_0*).
     The attention, DeltaNet and shared-expert projections and the output head are Q8_0; the gated residuals, router, indexer,
     gates and embedding stay BF16. It is made on load from the Q4_0 package, whose dense weights are BF16, or read as stored.
     **It is Qwen 4's default** (*decided* 2026-12-25): it writes 35% faster than BF16, 23% with the draft head (section 8, on `+221`),
     more experts fit on the card, and none of the tasks below shows a loss larger than chance. The default is the package a person is pointed at,
     `qwen4-35b-a3b-q4_0-q8_0`, since an installed model runs in the format it is stored in, and Python's `Qwen4Model.load`. CUDA and
     Metal run it in the model; Metal reads it only as stored. 5060 Ti, context 262,144, FP8 cache, sampled at the card's settings, two runs of each in turn:

     | | BF16 | Q8_0 |
     |---|---|---|
     | Writing, four 512-token replies, tokens/s | 47.7, 47.6 | 65.8, 66.1 |
     | Writing behind 60,901 tokens | 47.4, 46.9 | 62.5, 63.9 |
     | With the draft head, eight 256-token replies (`mila-qwen4-draft-rate`) | 59.4, 59.6 | 74.2, 74.3 |
     | First token of a short message behind 61,000 tokens, ms | 279, 277 | 237, 238 |
     | Reading 60,901 tokens, s | 16.3, 16.3 | 16.4, 16.4 |
     | Experts a layer on the card, without the head and with it | 84, 70 | 112, 96 |
     | Pinned host memory, GB | 12.5 | 10.6 |

     Tasks (2026-12-23, `ContextProfile`, FP8 cache, the same questions to both, every miss read). Tool calls are sampled at
     the model's defaults, three conversations at each of 16K, 32K, 64K, 128K and 256K; recall is greedy at 131,072, six
     conversations:

     | | BF16 | Q8_0 |
     |---|---|---|
     | Tool calls exact, thinking on | 120 of 120 | 117 of 120 |
     | Planted records, thinking on | 240 of 240 | 239 of 240 |
     | Records never planted, thinking on: another record's value given as the answer | 5 of 48 | 1 of 48 |
     | Records never planted, thinking on: the reasoning never closed | 2 of 48 | 1 of 48 |
     | Planted records, thinking off | 238 of 240 | 232 of 240 |

     - Q8_0's tool misses: two answer that they have no document of that name, the kind of request BF16 also declined twice in the
       2026-12-22 run (phase E; the arm's own ambiguity); one says it has no currency data with `convert_currency` declared.
     - Q8_0's one planted miss with thinking on gives another record's value, 'TN3T-6WH5'. A sixth BF16 reply to an absent
       record gives another's value and says whose it is; it is not counted.
     - Thinking off, all ten misses are in one conversation and none is a wrong value: Q8_0's eight repeat the
       `get_record` call that the history shows and the prompt does not declare, BF16's two are the right value cut by the
       arm's 24-token reply limit.
     - The ambiguous read requests and the 24-token limit were corrected on 2026-12-24 (`../../../Tools/ContextProfile.md` 4.3, 4.5),
       so a later run's numbers are not compared with this table's.
     - No difference here is larger than chance gives (sign tests: tool calls p = 0.25, absent records 0.22, thinking off
       0.11), and they do not all point one way. A loss of a few in a hundred would not have been seen. Code is measured by the agents' tasks
       of phase F alone, where the two are level.
     - *Run again on `0.21.0-dev+221`*, with the corrected arm: tool calls 120 and 117 of 120, planted records with thinking on 240 and 239, another
       record's value for an absent one 5 and 1 of 48, planted records with thinking off 240 and 232, all eight in one conversation where Q8_0 asked for the
       record again. Q8_0 has now said three times over these runs that it has no currency tool with `convert_currency` declared.
     - *Run again on `0.21.0-dev+223`*, the same questions, now with the draft head (`../../../Tools/ContextProfile.md`; the runs above wrote their replies without
       it): tool calls 120 and 120 of 120, planted records with thinking on 240 and 239, another record's value for an absent one 0 and 4 of 48, planted
       records with thinking off 239 and 238. The three misses with thinking off ask for the record again. Q8_0's one planted miss is the same record as
       on `+221`, planted at a quarter of the depth, and both times it gives the value of one planted at three quarters. Over both formats an absent
       record is given another's value 4 times in 96, against 6 on `+221`.
     - *Run again on `0.21.0-dev+224`*, after the three fixes for a batch (`../../../Direction/DynamicDeployment.md` 14.6): every stored reply is the
       same text as on `+223`, in all six runs. They run one conversation at a time and say nothing of a batch.
   - **FP8, set aside** (2026-12-22, *decided*; Q8_0, above, was built the day after and is the default since 2026-12-25): every dense weight stayed BF16 then. The master conversation puts quality and
     latency first. FP8 costs a little quality for decode rate, which a reader at about 50 tokens/s does not need, and
     no prefill gain is expected of it, since its weights are expanded to BF16 before the product (not measured). To
     come back to for a model that writes long replies nobody waits on, or if the card's memory runs short: the
     embedding alone frees 485 MiB, of host memory (6), within the noise.
   - **The allocation to come back to**: embedding, head, shared experts and gated residuals at FP8; the DeltaNet and
     attention projections stay BF16. The bar, chosen before the full run, was a tenth of Q4_0's own divergence: this is under it on both
     texts and everything at FP8 is twice over. *Arithmetic*: it frees 1,410 MiB, about 20 more experts a layer, and
     halves 43% of the bytes a decode step's dense products read, about 2.6 of their 11.9 ms if time follows bytes, so
     about 52 tokens/s becomes 60.
     The FP8 `Linear`, `GatedMLP` and `TokenEmbedding` exist on CUDA and Metal; what is new is a policy for these roles
     in the Qwen 4 network, its dispatch, and the package format.
   - **A user's turn is not a text to score.** The same document inside a user message reads an NLL of 4.38 at BF16
     against 1.51 as plain text, and a KL of 0.42 for Q4_0, 0.28 for the chunk alone: the model is not trained to predict
     what a user writes.
3. **The n-gram gather and replay** (5.1): built between replayed steps in phase B; the network's wiring is phase C's.
4. **The resident set**: a ranking from traces at load, then refreshed between decode steps from the reply's own
   routing (both built; section 6 and phase F step 2).
5. **An SSD tier for experts** (5.2), after phase E.
6. **The reference on a 32 GB machine**: layer by layer (phase A progress); open is only whether the FP8 build
   stands in for BF16 in the quality measurements.
7. **MTP** (*in scope, decided* 2026-12-22; *built* on CUDA 2026-12-23 and on Metal 2026-12-24).
   The loop exists for Gemma 4 (`Dnn/Models/Gemma/Gemma4Mtp.md`): draft, verify, accept,
   its sampler and its replay. What this model adds:
   - **A rejected draft has to be undone.** Gemma drops cache rows; here 30 layers carry a DeltaNet and a convolution
     state that cannot go back, 60 MiB a copy (section 4). A verify leaves that state as it was and takes in only the
     tokens that stay, so nothing is copied (below).
   - **A verify of several rows**: a multi-token decode through the DeltaNet and through a selection a row.
   - **The head**: one layer with a cache and experts of its own, 859M parameters in the checkpoint.
   - **No HuggingFace reference**: `transformers` ignores `mtp.*`. What can be held is that greedy output with drafts
     equals greedy output without.
   - **How the head is wired**, found by measurement, since nothing published runs it: each residual stream is
     `fc_hidden( norm_hidden( S_t ) ) + fc_embedding( norm_embedding( e( token t+1 ) ) )`, then the layer, its own mixer
     and the target's `lm_head`, for token t+2. A further draft reads the layer's own output streams and the draft's
     embedding. `norm_hidden` is taken a stream at a time; taken over the whole state it accepts slightly fewer (0.72
     first drafts against 0.73). On one reply, reading one stream, swapping the two inputs or leaving either out
     accepts under a quarter as many.
   - **Acceptance** (2026-12-23, `mila-qwen4-draft-recorder` and `qwen4_draft_acceptance.py`; twelve sampled replies of
     512 tokens at the published thinking sampling, eight agentic and four chat, prompts to 1,084 tokens). Accepted of K
     drafts, the mean: 0.73, 1.25, 1.64, 1.93, 2.16, 2.34 for K = 1 to 6; a tool-output listing 0.91 to 4.44, a story
     0.60 to 1.38. The head's experts at Q4_0 accept as many as at BF16. At 60,000 tokens, where the indexer
     chooses keys, only the loop's rate is measured, below.
   - **The several-token decode** (built 2026-12-23): `Qwen4Config::withDecodeTokens( n )`, 1 to 8 and 1 by default, and
     `decodeTokens`, replayed with one recording for each number of tokens. Every projection runs at decode's arithmetic
     (`Linear::decode`); the selected attention writes every token's keys and values, then attends a token at a time over
     that token's own selection, so it is the one-token decode's bit for bit.
     **Gates**: on the tiny reference, every row for 1 to 8 tokens a call at FP32, BF16 and over the FP8 cache, FP32
     within 1.5e-6 of HuggingFace's logits; replayed equal to called, and split banks equal to a bank on the device, bit
     for bit. On the 35B, 128 tokens: KL against a decode 5.8e-3, where the prefill's is 4.4e-3, and 5.2e-3
     between the two, so the three paths are about equally far apart; the same for every number of rows, called and
     replayed.
   - **Rejected tokens** (built 2026-12-23). A pass over several tokens reads the state it cannot take back -- the
     DeltaNet's, the convolution windows, the n-gram ids and the indexers' open blocks -- and does not write it; each
     layer keeps the inputs of those few rows instead, in a buffer sized by `withDecodeTokens` and counted by the plan. The
     caller says how many tokens stay as Gemma's loop does, by `rewindKvCache( position )` to where they end, or by going on
     past the last when all of them do, and the same kernels then take in those rows alone. Until then a pass from a
     position among them is refused. The network holds the count of undecided tokens, not the layers, since a
     replayed pass makes no call to them. A one-token decode advances the state in place, as before.
     **Gates**: in the DeltaNet rule, the convolution and the indexer, 0 to all of the tokens kept leave the state a decode
     of those alone leaves, bit for bit. On the tiny network, embeddings included, for 0 to 8 kept of 8, everything a saved conversation holds is byte for byte the same whichever
     tokens were rejected, called and replayed; rounds of four with 1 to 4 kept are within 1.7e-6 of HuggingFace's
     logits at FP32, and replayed equal to called bit for bit, the n-gram table on the device and in its file.
   - **A host expert is read once a pass.** The cache that lets a second token share an expert on the device does not
     serve host memory: over 2, 4 and 8 tokens on the same eight host experts one bank took 2.3, 6.3 and 14.5 ms. A pass over
     several tokens now copies each host expert it is routed to into the bank's staging slot, with the short prefill's
     kernel, and gathers from there: 0.64, 0.68 and 0.75 ms, and 1.2, 2.5 and 5.0 on different experts, where one token
     is 0.60. The slots are the prefill's. `CudaExpertStaging::lendSlots` gives them to the decode before the recorded
     pass, and the next prefill's first copy waits for whatever the decode stream has by then, since a replayed pass
     makes no call to hand them back.
   - **The cost of one verify** (the same day, `mila-qwen4-verify-cost`, 5060 Ti, context 262,144, FP8 KV cache, 84 experts a
     layer on the device, 200 tokens of one coding reply). Milliseconds a pass over 1, 2, 3, 4, 5, 6 and 8 rows: called
     23.7, 28.3, 32.2, 36.2, 39.6, 42.9, 50.9; replayed 19.3, 24.8, 29.4, 33.6, 37.0, 40.3, 49.4. About 29 choices a token are in
     host memory, 230 over eight rows and 195 of them distinct, and reading them is most of what a further row costs. A
     draft step's parts are 0.8 for the layer, with its experts split as a layer's are, and 2.4 for the output head.
     With the state left alone until the tokens are decided, a replayed pass that also takes in the tokens of the pass before
     it, which is a whole round, is 19.3, 26.1, 30.4, 34.7, 38.8, 42.8 and 52.7. Taking them in is about 0.4 of that a token:
     1.1, 1.5, 2.0, 2.4, 2.8 and 3.7 timed alone for 1, 2, 3, 4, 5 and 7 tokens. Copying the state to the host and back
     would be 12.
   - **It pays, by these prices** (arithmetic on the measurements above, the acceptance of all twelve replies against the
     round costs of one, seven rows interpolated, 3.2 ms a draft step). Undrafted 52 tokens a second; a fixed number of
     drafts gains at most a fifth, 61 at two. Stopping when the head's own probability for its guess is under 0.8, six
     drafts at most: 70; with a Q4_0 copy of the output head for the drafts, a draft step taken as 1.5 ms, about 80. Not in
     these: the device memory the head takes from the experts, sampling, and reading the head's probability back at each
     draft step. Built, it gains less; the measurement is below.
   - **The head, built** (2026-12-23): `Qwen4DraftHead`, a child of the network (`Qwen4Transformer::addDraftHead`), so it is
     planned, built, saved and rewound with it. Its cache is one row behind the target's: a prefill chunk and each pass
     hand it their last layer's streams and embeddings, the rows of a pass wait in the head until the caller says how
     many tokens stay, and only the keys and values of a kept row are written, since nothing reads the layer's output there.
     A draft step reads the last kept row, writes the cache past the end and the indexer's open block, and puts the
     block back. Its experts are split as a layer's are, starting from the lowest-numbered, and refreshed with them. It
     drafts through a Q4_0 copy of `lm_head`. The weights are a second file, which `convert_drafter.py` writes and a package
     carries as its `drafter`. The copy is in that file, packed by the converter from the BF16 weights: a target stored with
     Q8_0 dense layers has no `lm_head` it could be made from. A head's file without it is refused when the load is planned.
     **Gates**, on the tiny model against PyTorch (`tiny_draft_head_reference.py`: the published parts, the wiring above):
     at FP32 all 84 drafts equal and the first of each its probability within 0.1%, after a prefill, between
     decode steps, between rounds with rejections and after a return and a restore, called and replayed; the
     target's logits as they were.
   - **The loop** (2026-12-23): `Deployment::Request::withSpeculativeDecode( head, drafts )` and `Qwen4Model::generateWithDraft`,
     Gemma's loop and acceptance rule. The head proposes until it gives a token less than 0.8 (two bars since 2026-12-25, below), `drafts` at most; a round it
     is unsure of from the start is a one-token pass. **Gates**, with a tiny head fitted to be sure and sometimes wrong: at
     FP32 greedy replies equal the ones without the head for 1, 3 and 7 drafts a round, called and replayed, at every
     length and stop token tried, on a second turn wherever the first ended, and with another conversation at the
     pause points. With Q4_0 experts, BF16 and FP8 cache, the same but for one token, whose top two logits are closer
     than BF16 tells apart.
   - **What it gains** (2026-12-23, `mila-qwen4-draft-rate`, 5060 Ti, context 262,144, FP8 cache, six drafts, the published
     thinking sampling, seed 1, one reply of 512 tokens a prompt):

     | Reply | Without, tokens/s | With | Tokens a round |
     |---|---|---|---|
     | Tool output listed | 45.0 | 70.5 | 4.15 |
     | Code, two prompts | 46.4 | 53.6 | 2.00 |
     | Summary | 44.4 | 53.5 | 2.08 |
     | A long read | 48.8 | 52.9 | 2.08 |
     | Chat | 49.4 | 53.3 | 1.73 |
     | Story | 47.3 | 48.2 | 1.51 |
     | All seven | 46.8 | 54.4 | 2.03 |

     After 60,000 tokens, 320-token replies: code 46.2 to 50.5, tool output 41.4 to 66, one run of three 58. Sampled replies part, so a row
     compares the rate and not the text. Stopping under 0.9 gives 53.8 over all seven, and under 0.6, on 160-token
     replies, 50.6 against 0.8's 51.3.
     Greedy replies of 256 tokens to the same seven prompts part from the ones without the head after 4 to 70 tokens.
     Where they part, the text so far read as a prompt scores the two tokens 0 to 0.375 apart (`--partings`), where
     HuggingFace's own BF16 logits are 0.19 from its FP32: rounding's choice, as the tiny model at FP32 has it.
   - **What it costs the prefill** (the same day and card). 60,812 and 59,712 tokens took 17.0 and 16.2 s with the head, one run
     of three at 17.0 for the second, against 16.7 to 16.9 and 16.0. A short message in a conversation, the first token's
     wait in milliseconds, the median of 15 (`mila-reply-latency`):

     | | 84 experts a layer | The head, 70 | No head, 68 |
     |---|---|---|---|
     | 16 tokens after 3,000 | 97 | 105 | 106 |
     | 64 | 131 | 142 | 142 |
     | 256 | 272 | 294 | 299 |
     | 16 tokens after 60,000 | 86 | 90 | 93 |
     | 64 | 125 | 137 | 140 |
     | 256 | 263 | 293 | 296 |

     So the cost is 4 to 29 ms, and it is the memory: without the head and with as few experts the wait is the same, the
     head's own pass over the prompt being below what these runs tell apart. Device memory the head gives back is returned to
     the prefill and the reply both.
   - **The memory it takes**: 1.06 GB, so 70 experts a layer on the card in place of 84: about 330 MB for the cache and indexer keys at this context, 286 for the copy of `lm_head`, 124 for the bank, 107 for
     the dense weights and 54 for larger prefill slots.
   - **Why it is under the prediction**, over 1,600 of those rounds: a check of 1, 2, 3, 4, 5, 6 and 7 rows takes 20.7, 27.5,
     32.1, 39.2, 44.1, 49.9 and 60.9 ms with its sampling, where the prices above are 19.3 to 52.7 for 1 to 8, with fewer
     experts on the card and replies on a new subject each. A drafted round's first step takes 3.1 ms with taking in the
     pass before, and each further one about 1.5; 765 of the rounds drafted nothing and paid the first. Copying host
     experts to the card is a quarter of the time (a CUDA trace of the tool listing), at the link's rate.
     The next-token log-probability had one block walk the whole vocabulary, 0.83 ms a draft step, more than the output head;
     a window of a few rows is now reduced in parts, and a draft step went from 2.3 to 1.6 ms.
   - **Where a written token's time goes** (2026-12-23, 5060 Ti, context 262,144, FP8 cache; four prompts, 256-token replies,
     and a CUDA trace of the code reply).

     | A token without the head, 84 experts a layer | ms |
     |---|---|
     | BF16 dense products, 4.6 GB read | 11.8 |
     | Expert products, about 1.3 of it their bytes at the card's speed and the rest host reads | 4.6 |
     | Everything else the card computes | 2.7 |
     | Waiting while experts change places, every 32 tokens | 2.0 |
     | Waiting for the n-gram table's rows | 0.4 |
     | All | 21.8 |

     | A round with the head, 70 experts a layer, 2.04 tokens | ms, traced |
     |---|---|
     | BF16 dense products | 13.6 |
     | Copying host experts to the card | 7.2 |
     | Expert products | 5.0 |
     | Everything else the card computes | 9.3 |
     | The card idle: experts changing places 2.7, in seven pauses a reply, n-gram rows 1.3, the draft's probability read back 0.8, others | 8.9 |
     | All, 37.7 untraced | 44.0 |

   - **What a reserved context costs.** The cache is allocated whole at load, so a short conversation pays for the longest one in
     experts. Tokens a second over the four prompts:

     | Context | Without the head | With it |
     |---|---|---|
     | 262,144 | 45.7, 84 experts a layer | 51.1, 70 |
     | 65,536 | 49.8, 114 | 58.0, 104 |
     | 8,192 | 51.0, 124 | 59.4, 112 |

     With the dense layers at Q8_0 (2026-12-24, 5060 Ti, FP8 cache, twelve prompts of 35 to 1,084 tokens, 256-token replies at the
     card's sampling; with the head two runs of each in mirrored order, 0.4 apart at most, and one without):

     | Context | Without the head | With it |
     |---|---|---|
     | 262,144 | 65.2, 112 experts a layer | 72.0, 96 |
     | 65,536 | 70.4, 142 | 80.7, 128 |
     | 16,384 | 71.3, 148 | 82.5, 136 |

     The replies are the same length in every row and the card holds 14.7 to 14.8 GiB in all of them: what the cache does not
     reserve goes to experts. So a cache that grows is worth at most 15% to a short conversation with the head, 9% without, and
     a 1,084-token prompt is read about 0.1 s sooner. What growing costs, committing memory and giving experts up as the
     conversation fills, is not in these figures.

   - **The swaps made cheaper** (the same day). Each expert moved in twelve copies that changed direction every time, and the card
     waited about 18 us at each change. A layer's copies now go all one way, then all the other
     (`CudaMoeOp::exchangeExperts`): the card waits 12 to 18 ms at a refresh, 28 to 61 before, the same experts and bytes moved. Trades in the
     background have since replaced it (6.1, decision D).
     The same four prompts: 47.2 tokens a second from 45.7 without the head, 53.1 from 51.1 with it. By the recorded traces, a higher margin
     for a swap would gain another 0.1 ms a token, so the rule is unchanged.
   - **At equal formats** (*arithmetic* from the tables above and FP8's kernel price below). Dense weights at 8 bits would take about 5.6 ms off
     a token and leave room for 32 more experts a layer, about 1.8 ms: near 72 tokens a second without the head, where llama.cpp
     wrote 66 with 92% of its own at Q8_0. By that the gap in writing speed is mostly the format's; it is not measured on the model. Mila's dense weights were BF16 when this was written; at Q8_0 the comparison is section 8's (decision 2).
   - **BF16 in 12 bits, priced** (the same day; a kernel on its own, not in the library). Neighbouring weights have
     neighbouring exponents: the exponent's entropy is 2.6 to 2.9 bits in every dense role of this package. Eight weights in
     twelve bytes: a sign, the whole 7-bit mantissa and a 3-bit exponent step each, and one exponent for the eight. On normally
     distributed weights 1% change, those over 6 binades under the largest of their eight, by at most 2^-14 of it, and 99%
     of a product's outputs are the same BF16 value. Its decode product takes 0.75 to 0.77 of BF16's time on the large
     matrices on both cards, which is the bytes, and 0.87 to 0.96 on the gated residuals' small ones; FP8's bytes would take
     0.50 to 0.57. *Arithmetic*: about 2.7 ms of a token, and 1.0 GB, some 15 more experts a layer.
     Its divergence on the model (`mila-quantization-divergence`), as KL to the shipped format, beside halving the prefill chunk,
     which is BF16's own rounding, and FP8:

     | KL to Q4_0 experts, BF16 dense | Chat replies | A document | 32K document |
     |---|---|---|---|
     | Half the prefill chunk | 0.0165 | 0.0162 | 0.273 |
     | Every dense weight in 12 bits | 0.0162 | 0.0156 | 0.279 |
     | The head alone in 12 bits | 0.0000 | 0.0000 | 0.000 |
     | Every dense weight at FP8 | 0.0280 | 0.0266 | 0.366 |

     FP8 here is Mila's own format, not Q8_0 (decision 2, *Q8_0 is not FP8*). The 32K document sits in a user's turn, which the model is
     not trained to predict, so its column is weak evidence.

     *It can be exact, and is timed* (2026-12-23, 5060 Ti; the package's 381 dense matrices that a written token reads, each
     once, the median of 41). A weight that does not survive 12 bits, 1.26% of these, is zero in the packed row and kept beside it as a
     4-byte correction, its column and its BF16 value. Every packed value reads back as its own weight; 12.42 bits a weight,
     3,331 MiB for 4,290. Of the products' outputs 99.99% are BF16's own value, the rest a sum in another order.

     | ms a token | BF16 | 12 bits | 12 bits, exact | Bytes and conversion of an 8-bit format |
     |---|---|---|---|---|
     | DeltaNet | 5.16 | 3.95 | 4.22 | 2.75 |
     | Attention | 1.35 | 1.03 | 1.10 | 0.71 |
     | Gated residuals | 2.06 | 1.81 | 2.23 | 1.48 |
     | Shared experts | 0.85 | 0.67 | 0.80 | 0.69 |
     | Output head | 2.39 | 1.80 | 1.87 | 1.20 |
     | All | 11.80 | 9.26 | 10.22 | 6.83 |

     The gated residuals are small matrices and lose by it, so they would stay BF16: 10.05 ms, 1.75 less than BF16
     (*arithmetic*). The corrections cost 0.96 ms, about 0.3 of it their bytes. Not built: the format in the library, the check of
     several rows, Metal's kernel, and the prefill, which would expand the weights as it expands FP8.
   - **A drafted round, cut from 24.4 ms** (2026-12-25, 5060 Ti; Q8_0 dense layers, FP8 cache, context 262,144, 96 experts a layer on
     the card; five prompts of 45 to 60,901 tokens after two that warm up, 512-token replies at the card's sampling, seed 1, one reply a
     prompt). The parts of a round, traced, 24.7 ms: dense products 8.1, experts 2.7, experts missing from the card 2.9, everything else the
     card computes 4.8, the draft steps 2.7, the card idle 3.5. Each cut was timed alone, on top of the ones above it:

     | | Tokens/s | ms a round | Tokens a round |
     |---|---|---|---|
     | Before | 82.0 | 24.35 | 2.00 |
     | The indexer's open block is kept on the card while a draft runs; it went to the host and back | 87.8 | 22.74 | 2.00 |
     | The products of one input run in one launch: DeltaNet's projections, the gated residuals' | 91.1 | 21.93 | 2.00 |
     | DeltaNet's recurrence holds a state column in four threads (`Dnn/Models/Qwen/Qwen3.8.md`, *The chunked kernel*) | 96.1 | 19.47 | 1.87 |
     | A draft chooses among the first 81,920 ids | 101.3 | 19.04 | 1.93 |
     | The n-gram table's rows are asked for while a draft runs, and experts traded then | 103.4 | 18.67 | 1.93 |
     | Two bars for a draft, in place of one | 109.2 | 20.03 | 2.19 |

     A second seed went from 81.2 to 107.7. The first token's wait did not move: about 0.17 s for a short prompt, 0.55 at 773 tokens, 16.5 at
     60,901. The first two cuts and the fifth leave every reply as it was, token for token. The third adds the same numbers in another
     order, so sampled replies branch, and rows after it compare rates and not texts. The fourth and the last change what is drafted, and a
     round draws a random number for every row it checks, so a sampled reply takes others; a greedy reply is the one without the head
     (*The loop*, its gates).
     - **The short vocabulary.** A byte-pair vocabulary is numbered in the order its merges were learned, so common tokens come first, and
       98% of the drafts the model kept were under id 65,536. The head multiplies only those rows of its `lm_head`. Where the last 64 tokens
       hold more than eight past the limit, as a text in another script does, the draft is from the whole vocabulary. The idea is Goel et al.'s
       (*VOCABTRIM*, arXiv 2506.22694), who choose the tokens by how often the model writes them and rebuild the head for them.
     - **The two bars.** How sure the head is of a draft is the product of its tokens' probabilities. A token is checked while that is at least
       0.4, and another is drafted while it is at least 0.8: checking one more row costs less than drafting and checking one. The rules were priced
       over 2,716 rounds recorded with a bar of 0.3, seeds 1 and 3 of the same prompts: one bar of 0.8 on each token gives 106.5 tokens a second, the best
       single bar 108.4 at 0.7, and these two 112 to 115 (*arithmetic*). The rate is flat for a tenth around each.
     - **Not built.** The on-card experts' products could run beside the copies of the missing ones: at most 0.4 to 0.7 ms a round
       (*arithmetic* on the trace, a quarter to a half of the products), for both kernels split in two.
     - **A Blackwell path beside this one** (*decided* 2026-12-25, not started). Every cut above is general code: none uses what only Blackwell
       has, the tests pass on the RTX 4070 as on the 5060 Ti, and the 4070's rate was not timed. A path for Blackwell alone is built as
       well, never in place of the general one and on the same terms: no quality and no latency given up for a rate. First is a measurement of where
       its FP4 tensor cores pay. cuBLASLt multiplies NVFP4 at 329-361 TFLOP/s on the 5060 Ti against 183-197 for FP8, at 1,024 rows
       (`../../Components/MixtureOfExperts/MixtureOfExperts.md` 7.1a), so reading a prompt comes first, 16.5 s at 60,901 tokens. A round's one to seven rows are expected to wait
       on memory more than on arithmetic (not measured).
     - **On Metal** the projections of one input stay separate products, and the recurrence has its own kernel. The short vocabulary is written
       there and has not been built.
8. **Family placement**: `Dnn/Models/Qwen4/Qwen4.md` 6 proposes a `Qwen4` family beside `Qwen`; unchanged.
9. **The KV cache's format** (*decided* 2026-12-22: FP8 on request, BF16 unless asked for; NVFP4 waits for a use). vLLM's launch post says the model "is trained
   for an NVFP4 KV cache", 3.6x smaller than BF16, and gives no source for it (*published*, vLLM Team and Inferact,
   `vllm.ai/blog/2026-12-04-qwen4-35b-a3b`, read 2026-12-21). It is given no weight here: nothing of Qwen's supports it,
   and an NVFP4 default in a serving recipe is a choice for datacenter cards. Qwen's card and both `config.json` files
   name no KV format; Hugging Face's launch post sets an NVFP4 cache with FP8 indexer keys in its vLLM, SageMaker and Google
   Cloud recipes, and its SGLang recipe sets none. Qwen's own blog and technical report were not readable. The NVFP4
   builds quantize weights only: NVIDIA's and RadixArk's leave the cache unquantized, NVIDIA's scores run on a BF16
   cache, and kenwaylabs' recommends an FP8 cache without saying which cache its quality table used. None reports
   quality with a 4-bit cache (*published*, their cards and configs, read 2026-12-21).
   - **What it would buy.** 20 KiB a token becomes about 5.6 KiB (*arithmetic*: 4 bits and an E4M3 scale per 16
     values, 4.5 bits against 16), 4.4 GiB against 1.2 GiB at 229,376 tokens. The 3 GiB freed holds experts on the
     card, which also lowers what is pinned, the limit that refuses 262,144 on a BF16 cache (phase F, *Past 64K*).
   - **Divergence at depth, measured** (2026-12-22, 5060 Ti, `Lib/Tools/KvCacheDivergence`; the Q4_0 model, 65,536 tokens
     read and the text's next 512 fed one at a time, each arm against the same model on its BF16 cache). The cache stays
     BF16 in memory and its values are rounded to the format on the host: FP8 as `PerTokenKvFp8` holds them, NVFP4 as
     E2M1 codes with an E4M3 scale per 16 values and one FP32 scale per head and token.

     | Cache | Book, KL | Same top token | NLL | Specifications, KL | Same top token | NLL |
     |---|---|---|---|---|---|---|
     | BF16 | 0 | 100% | 2.182 | 0 | 100% | 1.730 |
     | BF16, read in 512s, the noise | 0.0197 +- 0.0024 | 93.4% | 2.183 | 0.0186 +- 0.0013 | 94.3% | 1.733 |
     | FP8 | 0.0197 +- 0.0021 | 93.2% | 2.171 | 0.0216 +- 0.0014 | 93.9% | 1.738 |
     | NVFP4 | 0.0257 +- 0.0026 | 91.4% | 2.170 | 0.0295 +- 0.0022 | 94.3% | 1.734 |
     | NVFP4, FP8 indexer keys | 0.0260 +- 0.0024 | 93.4% | 2.182 | 0.0265 +- 0.0016 | 93.2% | 1.735 |
     | NVFP4, indexer keys too | 0.0264 +- 0.0026 | 92.0% | 2.179 | 0.0285 +- 0.0020 | 92.4% | 1.743 |

     FP8 is within the noise on the book and 0.003 past it on the specifications, about one and a half standard errors.
     NVFP4 is past it on both, by 0.006 and 0.011, and no arm moves the log-likelihood of either text by more than
     0.013 nats. The indexer's keys cost nothing seen here, and there is little to gain
     from them: a row of 128 values for every four tokens, 3% of the cache. Two limits: a chunk is read from its own unrounded keys and rounded only when it ends, where a built
     cache rounds before it reads; and two texts at one depth are no measure of recall or of a tool call.
   - **FP8, and the indexer's keys left at BF16** (*decided*). It is the control the lead needed, its
     policy and its writes exist, and it buys what the longest context lacks (*arithmetic*, the pinned sizes from the
     plan of 2026-12-22, 68 MiB for one more expert on every layer):

     | | BF16 | FP8 | NVFP4 |
     |---|---|---|---|
     | A token, all ten layers | 20 KiB | 10.2 KiB | 5.8 KiB |
     | 229,376 tokens | 4.38 GiB | 2.22 GiB | 1.26 GiB |
     | More experts a layer on the card there | | about 32 | about 46 |
     | Pinned at 262,144, of the 15.8 GB the system allows | 16.4 GB, refused | about 13.8 GB | about 12.8 GB |

     So at FP8 262,144 tokens fit, a quarter of the model's native 1,048,576, and the 2,048-row chunk with them, about
     0.7 GB more pinned: Mila Assistant's first prompt then reads at the longer chunk. NVFP4 adds a third of that again
     for a cost the divergence can see, so it waits for a use that needs it.
   - **An automatic context stops at 262,144** (*decided* 2026-12-22, `Qwen4Model::kAutomaticContextCeiling`). The
     planner otherwise takes the longest context that fits up to the trained maximum, and with an FP8 cache that spends on
     context the memory that holds experts and the longer chunk. A request that fixes a longer context, or names a higher
     ceiling, gets it where it fits.
   - **The FP8 cache is taken where it holds more experts on the card** (*decided* 2026-12-22), at no less context than the uncompressed cache plans: two lines of the
     one order that every plan is compared by (`../../../Deployment/Deployment.md` section 5 and 12.11).
   - **FP8, built on CUDA** (2026-12-22). The write, its scales and the fused reads existed (`PerTokenKvFp8`,
     `Gqa.Cache.Fp8.cu`); reading by a selection is new.
     1. Decode: the gather (`Gqa.Gather.cu`) copies the selected rows' codes and scales as they are, and the FP8 decode
        kernel attends the copy. Widening them to BF16 rows first, as first designed, would round a value a second time
        and make decode read other values than prefill; the copy is also half the size.
     2. Prefill: the packed kernel reads an FP8 cache by merged selections (`PackedGeometry<kHeadSize, kFp8,
        kSelected>`), the tile that loads a selection's rows widening them. A head size it does not serve is refused
        when the plan is priced and at build.
     3. `Qwen4AttentionBlock`, `Qwen4Transformer` and `Qwen4Model` take the cache policy as Gemma's and Qwen 3.8's do;
        the saved state holds codes and scales, and the planner prices both. FP8 needs BF16 activations.
     4. Metal: built 2026-12-24, both selected reads, with Qwen 4's other operations there.
     5. Gates: the tiny reference's logits at the FP8 policy's own bounds, replayed decode equal to called; then on the
        real weights recall at 131,072 and 229,376, tool calls and instruction retention, each against the BF16
        tables of section 8, and prefill and decode no slower at 64K.
     6. Gates, passed (*measured* 2026-12-22, 5060 Ti, Q4_0, the protocols and settings of section 8's tables). The tiny
        reference passes at the BF16 cache's bounds. On the real weights:

        | | BF16 cache | FP8 cache |
        |---|---|---|
        | Recall of planted records, 131,072 | 468 of 480 | 465 of 480 |
        | the same, 229,376 | 461 | 465 |
        | the same, 262,144 | does not fit | 461 |
        | Tool calls exact, 65,536 to the longest band | 71 of 72, to 229,376 | 94 of 96, to 262,144 |
        | Instruction retention, thinking, to 221,120 | 31 of 36 | 32 of 36 |
        | the same, 253,888 | does not fit | 6 of 6 |
        | Prefill of 65,200 tokens, three runs | 26.8 s | 27.1 s |
        | Decode there, tokens a second | 55.2, 96 experts a layer on the card | 55.7, 108 experts |

        No difference here is larger than its sample can show. Prefill is 1% slower, with 12 more experts a layer on the card.
   - **After it, if a use needs the memory**: an NVFP4 policy, its write and the same two reads.

---

## 10. Sources

- `Qwen/Qwen4-35B-A3B`: `config.json`, `generation_config.json`, `README.md`, the API's file list; `Qwen/Qwen4-35B-A3B-FP8`
  likewise. Read 2026-12-19.
- Model cards read 2026-12-19, for published sizes, quality and storage: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`,
  `bartowski/Qwen4-35B-A3B-GGUF`, `ggml-org/Qwen4-35B-A3B-GGUF`, `unsloth/Qwen4-35B-A3B-GGUF`,
  `RadixArk/Qwen4-35B-A3B-NVFP4`, `kenwaylabs/Qwen4-35B-A3B-NVFP4`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`.
- `nvidia/Qwen4-35B-A3B-NVFP4`: `README.md`, `config.json`, `hf_quant_config.json`, `model.safetensors.index.json`.
  Read 2026-12-20.
- Launch posts: `vllm.ai/blog/2026-12-04-qwen4-35b-a3b`, `huggingface.co/blog/qwen4`. Read 2026-12-21; `qwen.ai/blog?id=qwen4-max`
  returned only its title.
- Serving recipes the model card links: `recipes.vllm.ai/Qwen/Qwen4-35B-A3B`,
  `docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B`. Read as published figures; no engine's source was read
  (CLAUDE.md, *Sources*).
