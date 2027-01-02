# Gemma 4 Modality

Image, video and audio input for Gemma 4: the 12B's image and audio paths, the 26B-A4B's vision tower, and how
an image reaches the model from every application.

*Status: design, 2026-10-04; on CUDA the 12B reads a picture from its file, through the library, `Mila::Agents` and Mila Assistant
(`0.21.0-dev+237`), and the 26B-A4B reads one through its vision tower, whose weights wait in host memory where the card has no room for them (`0.21.0-dev+251`, 4.1). Its package on the local hub carries the image file.
On Metal the 12B reads a picture from its file as HuggingFace does (`0.21.0-dev+253`); Linux's picture decoder, the 26B's tower on Metal, Chat and the inference server are left. The 12B's package on the local hub carries its image file. Everything here is built on CUDA and on
Metal. **Images are v0.21.0's**, in every application, for every model that accepts them (5.7, decided 2026-12-27). **Video
is the last work of v0.21.0**, done only if everything else is finished (5.8), and **audio is v0.22.0's** (both decided
2026-12-28). Section 1 answers the two questions that sized Gemma's image path, which closed their BACKLOG entry; the work
is `BACKLOG.md`'s "Gemma 4 12B can read images, and Mila drops the weights it reads them with", "The 26B-A4B's vision tower
runs on CUDA alone" and "No Mila model can be asked about a video", and audio's entry is in
`Issues/Vnext.md`.*

---

## 1. The Answers

Read 2026-10-04 from transformers 5.12.1 (`models/gemma4_unified/modular_gemma4_unified.py`,
`models/gemma4/modeling_gemma4.py`, `masking_utils.py`), the checkpoints' `config.json` and
`processor_config.json`, and the 12B's safetensors header.

**Positions: one per token, as for text.** An image's soft tokens take ordinary consecutive positions in
the sequence, and RoPE treats them as it treats text. The image's own two-dimensional layout is carried
inside the embedder, by a learned position table added before the projection into the decoder. There is
no multimodal RoPE.

**Attention: bidirectional within an image.** Both models set `use_bidirectional_attention: "vision"`.
Each contiguous run of image soft tokens attends to every token of that run, earlier or later; every
other token, the image's delimiters included, stays causal. The rule is an OR over the existing mask
(`blockwise_overlay`): a sliding layer keeps its window's lower bound and gains the span's upper bound.
Audio soft tokens are causal.

So the second question is no work at all, and the first is a mask change in every prefill attention path.
That change, not the embedders, is the size of the 12B's image path.

## 2. The 12B's Image Path

`Gemma4UnifiedForConditionalGeneration`: encoder-free. No vision tower; pixels are projected into the
decoder.

### 2.1 Preprocessing

From the processor (`Gemma4UnifiedImageProcessor`), defaults from `processor_config.json`:

1. **Resize**, keeping the aspect ratio, to the largest size whose sides are multiples of 48 and whose
   16-pixel patch count is at most `max_soft_tokens x 9` (`get_aspect_ratio_preserving_size`), bicubic
   with antialiasing (torchvision `resize`, `resample` 3). `max_soft_tokens` is 280 by default; the model
   accepts 70, 140, 280, 560 or 1120.
2. **Rescale** to [0, 1] (x 1/255). No mean or standard deviation: `do_normalize` is false.
3. **Patchify** into 16 x 16 patches with (x, y) grid positions, then **merge** each 3 x 3 group into one
   48 x 48 model patch of 6912 values, its position the group's grid position divided by 3
   (`patches_merge`).

An image becomes `n = (H / 48) x (W / 48)` soft tokens, **at most 280 and usually fewer**: the count
follows the resized shape.

### 2.2 The embedder

`model.vision_embedder.*` and `model.embed_vision.*`, BF16:

```
patch [6912] -> LayerNorm (patch_ln1) -> Linear 6912->3840 + bias (patch_dense) -> LayerNorm (patch_ln2)
  + pos_embedding[x, 0] + pos_embedding[y, 1]           pos_embedding [1120, 2, 3840]
  -> LayerNorm (pos_norm) -> RMSNorm, no scale -> Linear 3840->3840 (embed_vision.embedding_projection)
```

About 50M parameters, 100 MB at BF16. The output replaces the token embedding at each soft-token
position **after** the embedding's sqrt(3840) scale: soft tokens are not scaled.

### 2.3 In the prompt

The chat template emits one `<|image|>` per image; the processor expands it to
`<|image>` + n x `<|image|>` + `<image|>` (ids 255999, 258880, 258882), n known only after the resize.
The soft tokens are the `<|image|>` run; the delimiters are text.

## 3. The 12B's Audio Path

v0.22.0's; its facts are kept here. Not an encoder. `model.embed_audio.embedding_projection` [3840, 640] is the only audio tensor:

```
16 kHz mono samples, zero-padded to a multiple of 640, cut into 640-sample frames (40 ms)
  -> RMSNorm per frame, no scale -> Linear 640->3840
```

One soft token per frame, no downsampling, 750 frames (30 s) per clip
(`Gemma4UnifiedAudioFeatureExtractor`, `processor_config.json`). The prompt form is `<|audio>` +
n x `<|audio|>` + `<audio|>` (ids 256000, 258881, 258883). About 2.5M parameters.

## 4. The 26B-A4B's Vision Tower

`Gemma4ForConditionalGeneration`; no audio. Read from `transformers` and the checkpoint's own tensors, 2026-12-28.

- The same preprocessing, without the 3 x 3 merge: 16-pixel patches, `2 x (p - 0.5)` on the pixels.
- `patch_embedder`: Linear 768->1152 plus a learned (x, y) table, [2, 10240, 1152].
- 27 encoder layers, width 1152, 16 heads of 72, GeGLU 4304 (tanh GELU), an RMSNorm before and after each half. No linear layer has
  a bias. Q and K are RMS-normalized with a learned scale and V without one, and attention's scale is 1. Every patch of an image
  attends every other. Two-dimensional RoPE (theta 100): the first 36 of a head's 72 values turn by the column, the last 36 by the row.
- Pooler: 3 x 3 average by position to n soft tokens (280 by default), x sqrt(1152), then standardize
  (`std_bias`, `std_scale`).
- `embed_vision`: RMSNorm without scale, Linear 1152->2816.

The average and the standardizing are computed in FP32 to the last product: `std_bias` reaches 53,760, where BF16 steps by 256.

356 tensors with `embed_vision`'s, 1,145,588,832 bytes at BF16: about 573 million parameters, 40.4 MB a layer. About 0.57 GB if its
linear layers run at FP8. (Figures of 411 million and 820 MB, used here until 2026-12-28, had left out the GeGLU's gate.) Placement,
prompt and mask are the 12B's; the tower is the new piece, and it runs at prefill only.

**The picture's size.** The model takes 70, 140, 280, 560 or 1,120 soft tokens and starts at 280 (its card, and
`image_processing_gemma4.py`). Mila refuses 1,120 today: a run is held to the sliding window and to the prefill chunk, both 1,024 at
most (5.4). So 560 is the most it can offer until 5.4 changes. It also takes video, at 70 tokens a frame and 32 frames
(`processor_config.json`).

### 4.1 Where the tower's weights are

The rule is every family's, in `../../../Deployment/Deployment.md` 2.2. This model's figures (*arithmetic*):

| | Bytes | FP8 cache's tokens |
|---|---|---|
| Whole on the device, BF16 | 1.15 GB | 111,000 |
| Whole on the device, FP8 | about 0.57 GB | about 55,500 |
| A layer at a time, two slots | 81 MB | 7,800 |
| Working memory, 280 tokens (2,520 patches) | 29 MB; the feed-forward takes a quarter of the patches at a time, and all at once it would be 77 MB | 2,800 |
| Working memory, 1,120 tokens (10,080 patches) | 116 MB | 11,200 |

Working memory is a patch's values in attention, five of 1,152 at 2 bytes: the residual stream, the half's input, the queries, the keys and the values
(`Gemma.VisionTower.Workspace.ixx`, one block that every layer computes in). The feed-forward's two projections and their product are wider, 4,304 values each, but it treats each patch alone,
so it takes a quarter of them at a time and fits under attention's five. That costs no time (*measured* 2026-12-29: 104 ms on the RTX 5060 Ti at 260 tokens, 106 all at once), and the output is as near HuggingFace's.

**In host memory the tower costs a conversation nothing** (**built** 2026-12-31 on CUDA). It computes in the decoder's workspace, which at a 1,024-row chunk is 115 MB where the tower needs 110: 29 to compute in and 81 for two layers' weights (`VisionTowerParts`). The pooler's and the
projection's outputs lie where the layers computed. The planner tries both places and takes the device only where nothing else has less for it. On a 16 GB card it chooses host memory, with 83,968 tokens of context and a 1,024-row chunk, the plan for text alone (*measured* 2026-12-31, RTX 5060 Ti).
With the tower whole on that card, the image weights add 1,125 MiB and 512 tokens fit (*planned* 2026-12-29).

**What it costs is 6 ms a picture there** (*measured* 2026-12-31): 118 ms at 280 tokens, against 112 with the tower on the card. The same weights copied before computing would take about 48 ms at that card's 24 GB/s (`../../../Deployment/LayerSplit.md` 2); two slots hide most of it. On the RTX 4070 it is 186 against 99, which matters
once that card holds part of this model (`Gemma4Experts.md`). Loading takes half a second more, and the computer holds 1.15 GB in ordinary memory, 81 MB of it pinned besides.

### 4.2 The rate to meet

llama.cpp, build b13579, on the RTX 5060 Ti (*measured* 2026-12-28): Google's Q4_0 weights and picture files, one 960 x 624 picture in 260 tokens, a prompt of 286, no reuse, its prompt cache and
checkpoints off, 1,024-row batches. Its times are its own prompt timer's, and Mila's are a call of the library with the pixels already prepared, so neither has the picture's file opened and resized.
Medians of 7.

| | llama.cpp | Mila |
|---|---|---|
| 12B, 262,144 tokens, uncompressed cache: the picture and a question | 159 ms | 114 ms |
| 12B, text of the same length | 128 ms (315 tokens) | 110 ms |
| 26B-A4B, the tower alone | 137 ms | 111 ms from host memory, and 105 whole on the card (*measured* 2026-12-31) |
| 26B-A4B, FP8 cache, text of the same length | 89 ms (315 tokens) | 69 ms |
| 26B-A4B, FP8 cache, context planned for text, whole on the card | 53,760, with 128 MiB kept free | 83,968 (*measured* 2026-12-31; 73,728 to 75,776 before attention's and the feed-forward's activations shared their memory) |

**The 26B-A4B with pictures on this card**, in the ways llama.cpp offers:

| | Context | First token with the picture | Reply |
|---|---|---|---|
| Whole model and tower on the card | 4,096, and still short of the memory it wanted | 253 ms | -- |
| Tower on the card, some experts on the CPU | 65,536 as asked | 352 ms | 89 tokens a second, against 101 whole |
| Tower on the CPU | 53,760 | 5,130 ms | 100 tokens a second |

So each way gives up context, the rate or the wait. Mila's (`../../../Deployment/Deployment.md` 2.2) gives up 6 ms: the picture and a question, 286 tokens, take 194 ms to the first token with the tower in host memory, 188 with it whole on the card, and text of the same length 74,
medians of 7 (*measured* 2026-12-31, 512 tokens of context so that both fit, uncompressed cache; `DISABLED_FirstToken_26B`), and the context is the 83,968 of text alone.

## 5. Design

### 5.1 Where each step lives

- **Files are decoded above the model.** A PNG or JPEG becomes RGB pixels, and with audio a WAV becomes 16 kHz mono
  samples. Pictures are decoded by `Mila::Agents`, through the system's own decoders, for every application and the
  inference server alike (`../../../Agents/Messages.md` 4).
- **The library does everything the model defines.** Resize, patchify, merge, framing, the embedder, the
  placement and the mask are the model's, so they live in `Lib/Src` beside it, and every application
  gets the same result from the same pixels. The boundary type is a decoded image (width, height, RGB8)
  or a clip (16 kHz float samples).

### 5.2 The prompt

Generation takes the prompt's tokens and the media it refers to: an ordered list of images and clips,
one per placeholder. The family's protocol (`Gemma.Protocol.ixx`) expands each placeholder to its
delimited run once the item's n is known. A prompt with no media is today's path, byte for byte.

**Built on CUDA for images** (`0.21.0-dev+234`). `GenerateParams::images` borrows a list of `PreparedImage`s: the grid and
the merged patches as 8-bit pixels, which is what HuggingFace's resize leaves. `placeImages` pairs them with the prompt's runs of
`<|image|>` and refuses a count or a length that differs. A model says whether it takes them (`LanguageModel::readsImages`), and
one that does not refuses. **The protocol expands the placeholder** (`0.21.0-dev+237`): a message's picture gives its count of tokens from its width and
height alone, so a prompt is measured before anything is decoded, and `ILanguageModel::prepareImage` makes the patches from a `DecodedImage`.

**Prefix reuse keys on content, not token ids.** Every image's run is the same `<|image|>` id repeated, so
`GemmaModel`'s token-equality test (`kv_token_history_`) would call two different images equal. Reuse
compares each media item's identity as well as the tokens, and a rewind
that lands inside a run is refused: the positions before it attended to the positions after it.
The same holds for every record of what the caches contain: the prompt end and the shared prefix a network
saves, and the tokens a `ModelState` keeps for a conversation set aside (`cached_tokens`, `saved_prompt`),
each of which carries the identities of the media among its tokens. For an image the identity is its grid and pixels, compared
exactly: they are held anyway for as long as the caches may be read again, about 1.9 MB at 280 tokens, and copies share them.
`sharedWithImages` stops a reused prefix at the first image that differs, and `outsideImages` moves a rewind to before a run.

### 5.3 Components

The image path is built for every load whose package carries it, unless the program asks for text alone (`../../../Deployment/Deployment.md` 2.2, decided 2026-12-28); then it
allocates nothing and its weights stay in the file. Built so far: `Request::withImageWeights` selects the image path with its file, the plan
carries it to the load, and the families that have none refuse the request.

- `GemmaImageEmbedder` (2.2), built on CUDA and on Metal. It takes one image's patches in reading order and the grid's width and height, which
  is all their positions need. The position table is a `TokenEmbedding` of 2,240 rows, column p's vector at row 2p and row p's at
  2p + 1, so the lookup needed no new operation.
- `LayerNorm` in BF16, which the embedder runs three times: the precision the weights are published in, rather than an embedder at
  FP32 (*decided* 2026-12-28). CUDA's kernel (`LayerNorm.Bf16.cu`) is forward only, over contiguous rows, and so is Metal's
  (`LayerNorm.metal`, in FP16 and BF16).
- **The image part computes in BF16 on every device, whatever the decoder computes in** (*decided* 2026-12-31). On Metal the decoder is
  FP16, and the embedder cannot be: the product of its first `Linear`, `patch_dense`, reaches 179,120 on the harbour picture, where FP16 holds 65,504
  (*measured* 2026-12-31 from the published weights). Its soft tokens stay under 66 and are converted to FP16 as they are placed. The network
  holds the image part beside its components, which share the decoder's precision, and counts its parameters and memory with theirs.
- **Where images run is asked of the device's operations**, never written as a device's name: the embedder where prefill attention reads key bounds (5.4) and
  `LayerNorm` exists at BF16, the tower where its attention and pooling exist too. A device gains images by gaining the operations. **Whether a
  model reads images is asked of its image weights' own architecture** (`readsImageWeights`), since one family has both an embedder
  and a tower: on a Mac the 12B's `gemma_image` is read, and the 26B-A4B, whose `gemma_vision_tower` is not, is planned for text.
- `GemmaMultimodalEmbedder`: RMSNorm without scale, then a `Linear`. The 12B's image and audio paths and the
  26B's tower all end in it.
- Soft-token placement: overwrite rows of the token embedding's output with the embedder's, before
  layer 0.
- `GemmaVisionTower` (section 4), for the 26B, built on CUDA. It takes the image the 12B's embedder takes, in squares of 48 pixels, and cuts each into its nine patches, which stay together:
  attention reads a patch's place from its position alone, and the pooler averages nine rows in a row. So one preparation of an image serves both models. The image file's own architecture says
  which of the two a network is given. The table of positions, 47 MB, stays in host memory, and an image's rows are added up there.
- `VisionPoolingOp`, the end of that tower: the average of a token's patches, standardized, in FP32. **Built on CUDA** (`VisionPooling.cu`, new); Metal's is left.
- `VisionAttentionOp`, for that tower and Qwen 4's: every patch of one image attends every other, with no cache and no state. The two
  towers have the same heads, 16 of 72, and differ in the scale and in how a head's channels pair for the rotation
  (`VisionRotaryLayout`), which the config gives. **Built on CUDA at BF16** (`VisionAttention.cu`), and in Gemma's tower; Metal's
  is left. No kernel Mila had serves a head of 72. *Measured* 2026-12-28, one layer's attention with its rotation, times 27:

  | Patches | A picture of | RTX 5060 Ti | RTX 4070 |
  |---|---|---|---|
  | 2,520 | 280 Gemma tokens | 25 ms | 25 ms |
  | 10,080 | 1,120 Gemma tokens | 0.34 s | 0.30 s |
  | 16,384 | 4,096 Qwen tokens | 0.86 s | 0.74 s |
  | 65,536 | 16,384 Qwen tokens | 13.3 s | 11.2 s |

### 5.4 The mask

Every prefill attention path takes, per query row, a key upper bound: the row itself for text, the end
of its run for an image soft token. The bound is non-decreasing across a chunk, so the flash kernels'
tile skipping generalizes rather than breaking. Gemma's prefill reaches two kernels, each with a BF16 and
an FP8 cache: `Gqa.Flash.Packed` (sliding layers, head 256, the ring) and `Gqa.Flash.WideHead` (global
layers, head 512). Those carry the bound; every other prefill path -- the FA-2 ring kernel, the cuBLASLt
softmax path, FP32 -- refuses a prompt with an image run rather than attending it causally. GQA has no CPU
path. Decode is untouched: images arrive only in prefill.

**A run never crosses a prefill chunk.** A row can attend a later row only if that row's keys exist when
it runs. The chunker ends a chunk before a run that would not fit and starts the next one at it; a run
longer than the chunk is refused with the chunk it needs. At 280 tokens against chunks of hundreds or
more, this changes where a chunk ends, not how many there are. The planner's shortest chunks are below that
(`kPrefillChunkRungs`: 1024, 512, 256, 128, 64), so a plan that reads images, which is every plan not asked for text alone, takes a chunk of at least 512. Two
places cut a prompt into chunks, the network's `prefillWithImages` and `LanguageModel::prefillPausing`, and both take
their boundaries from one rule, `prefillChunkEnd`. The planner asks the network for its `shortestPrefillChunk`. The sliding ring holds
`window + chunk - 1` rows, so a run inside one chunk is always resident for its own rows.

**A run is no longer than the sliding window.** HuggingFace's mask is the sliding mask OR the run: a run
longer than the window would let its last rows see run tokens below their window. The kernels keep each
row's window lower bound, which equals that OR exactly when the run fits the window (1024 on Gemma 4,
against 280 tokens), so a longer run is refused rather than masked differently.

**The bounds travel on the execution context**, as the decode position does: the
network sets each chunk's per-row key bounds with `setPrefillKeyBounds( position_offset, bounds )`, which
checks them -- non-decreasing, each at least its own position, none past the chunk -- and an attention op
asks for the bounds of its own chunk, getting none when none are set and a refusal when they were set for
another chunk.

**Built 2026-10-04** (`0.21.0-dev+35`): the bounds on the context, both kernels, and the op's refusals, gated by
`CudaGqaOp.KeyBounds.Cuda.cpp` against exact attention. A prompt without an image prefills as before -- measured on
the 12B Q4_0 through ProfileModel against a build of `+34`, alternating two rounds of five runs: 8K +0.45%, 32K
-0.27%, inside the 1.5% the baseline itself moved between rounds (RTX 5060 Ti).

**Built on Metal 2026-12-31** (`0.21.0-dev+252`). The checks on the bounds are one class for both devices, `PrefillKeyBounds`, and the Metal context
keeps them, one int a row, in the allocation its decode position is in. Both prefills there read them: the fused kernel at head sizes 256 and 512, and
the unfused softmax, whose blocks of query positions score as many keys as their last row sees. Each is a second instance of the same kernel body,
so text runs the instances it ran before. A chunk with bounds is refused by the fused kernel at a head of 128, which no model that reads images has, and by a
key selection, as on CUDA. Gated by `GqaMetalKeyBounds` in `GroupedQueryAttention.Metal.cpp`: against exact attention, bounded is no more than 1.25 times as far as
causal, over the global cache, the ring, an FP8 cache and blocks that end inside a run; bounds that are each row's own position give the causal kernels' bits.
Text is unchanged on the M1 Pro: the 2,166 attention outputs its tests produce are the same bits as before, and the 12B Q4_0 has the same plan (262,144 tokens, chunk
1,024, 11.557 GiB) at the same rates (*measured*, 512 tokens of prompt then 128: 156.7 and 22.0 tokens a second, before it 156.5 and 21.9).

### 5.5 Weights

**The image tensors are a file of their own in the package**, with a role of its own in the manifest, as the drafter has
(`kDrafterRole`): `image`, `kImageRole` (*decided* 2026-12-28). `convert_image.py` writes it: `model.vision_embedder.` and
`model.embed_vision.`, which `convert_weights.py` skips, at BF16. The 7 GB weights file does not change, an installed 12B gains images by a
download of about 100 MB, and a build that does not read the role never opens the file: the store records a file whose role
it does not know and loads the model without it. Each vision tower is packaged the same way, and so is audio's projection,
about 5 MB, when it comes in v0.22.0; nothing of audio is in v0.21.0's packages.

They cannot go in the weights file. `GemmaTransformer::loadParameters` resolves every tensor there to a component, and
`findComponent` throws for a name the network does not have, so a build without the embedder would refuse the whole
package (read from the code 2026-12-28, not run).

The manifest declares `image` only where the package carries the file, and the handle reads it from there rather than from
the family's name (`BACKLOG.md`, Model Handle). The file arrives as a revision of the Q4_0 12B's repository,
`gemma-4-12b-it-q4_0`, the model that supersedes the FP4 package (`ModelFamilyParity.md` G6).

### 5.6 Footprint

The planner prices a selected modality like any feature: its weights, the patch staging (one image is
`n x 6912` values), and the embedder's scratch at its largest image. `PlanEqualsBuild` holds a selection.
The 26B's tower also prices the block its encoder computes in, over 2,520 patches at 280 tokens (4.1): only what the decoder's workspace is short of it, and the two pinned
buffers its weights pass through count against what the computer lets a program pin.

### 5.7 Applications

**Every application takes images, for every model it runs that accepts them** (*decided* 2026-12-27, for v0.21.0). For a
model whose manifest declares no such modality, each refuses the attachment by name.

- **`Mila::Agents`** carries media in a message, since Chat and Mila Assistant reach a model through it alone, and a
  developer's program then has it too. This replaces 2026-10-20's placing of it in v0.22.0, made when the whole
  agents API was that release's. Its design is `../../../Agents/Messages.md`, built on Windows. Decided for it (2026-12-28):
  - **The conversation keeps the image**, not its name alone: whenever the cache is lost, as when a conversation is opened
    after a restart, the model reads the conversation again and needs the image itself. It keeps the original file, not
    the resized pixels: an application can show it again, and another model resizes it in its own way.
  - **Compaction keeps an image while there is room**, since one costs at most 282 tokens; the summary describes one that
    is dropped.
  - **A tool can bring an image**, not the person alone: Mila Assistant will open one from a project's folder. So a tool's
    result can hold one, as a person's message can.
  - **A message can hold other kinds of media**, so that video and audio change no design.
- **Mila Assistant** attaches an image dropped on the window or picked (`../../../Apps/Assistant/MilaAssistant.md` 6.4),
  and shows it in the conversation.
- **Chat** attaches one to the next message: `/image <path>` (PNG and JPEG). Chat renders Gemma's prompt through the
  library's template (since `+82`), which is what expands the runs.
- **The inference server** accepts image content blocks in both wire protocols, over the Python binding, which passes
  media with the prompt.
- **No application asks for images.** A model that accepts them is loaded ready for them (5.3). Choosing among a deployment's other features stays v0.22.0's.

**Audio is v0.22.0's** (*decided* 2026-12-28; it had been this release's since the day before). The 12B is the only model Mila
publishes that takes it, its clips are at most 30 seconds, and nearly all of its work is the applications': a WAV at any rate
mixed to mono and resampled to 16 kHz, a player, Chat's `/audio`, and audio blocks in both wire protocols.

### 5.8 Video

The last work of v0.21.0, done only if everything else in it is finished (*decided* 2026-12-28); otherwise it moves on. The
12B takes a video as frames at 70 soft tokens each, with timestamps, so the resize, the embedder, the placement and the
mask are the image's at a smaller budget. *Its design is not written:* how frames are read from a file on Windows, macOS
and Linux, for all three applications; how many are taken, and the context they cost; and what Qwen 4 does differently, whose
patches span two frames (`../Qwen4/Qwen4-MoE.md` 2.1). The 26B-A4B accepts video too (section 4).

## 6. Gates

- **Embedder parity:** the image embedder's output against HuggingFace's on the same patches. **Passes on CUDA** (*measured*
  2026-12-28, both cards): against HuggingFace's FP32 output, Mila's mean difference is 0.00362, 0.00496 and 0.00421 on a 20 x 14
  grid, a 280 x 1 strip and a single patch, where HuggingFace's own BF16 run is at 0.00359, 0.00489 and 0.00421. The patches are synthetic,
  flat ones among them (`hf_gemma_image_reference.py`); the resize is not part of it. **Passes on Metal** (*measured* 2026-12-31, M1 Pro), at 0.00362, 0.00496 and 0.00418.
- **The tower's attention:** against exact attention in double, in both layouts, no further from it than 1.25 times what rounding to BF16 costs
  by itself. **Passes on CUDA** (both cards, 2026-12-28; `CudaVisionAttentionOp.Cuda.cpp`), from 1 patch to 2,520, and in Qwen 4's layout to 16,384.
- **The mask:** a run's first row changes when its last row's input changes, a text row before the run
  does not, and a run placed across a natural chunk boundary gives the output it gives inside one chunk.
- **The model:** token for token against HuggingFace on an image prompt, fed HuggingFace's preprocessed
  tensors, by the oracle the text path uses. **Passes on CUDA** (*measured* 2026-12-28, both cards;
  `hf_gemma4_12b_image_prompt_reference.py`), on a 20 x 13 picture and a question: Mila's greedy reply of 33 tokens is
  HuggingFace's FP32 reply. Along it, the logits' mean relative L2 from FP32, with the picture near the start (286 tokens) and
  after 900 tokens of a book, where a chunk of 1,024 would cut it:

  | Prompt | Mila, RTX 5060 Ti | Mila, RTX 4070 | Mila, M1 Pro | HuggingFace BF16 | HuggingFace FP32, causal over the picture |
  |---|---|---|---|---|---|
  | 286 tokens | 0.0242 | 0.0233 | 0.0238 | 0.0252 | 0.427 |
  | 1,186 tokens | 0.0193 | 0.0170 | 0.0080 | 0.0187 | 0.355 |

  The worst single position is further out on the short prompt on CUDA, 0.076 and 0.090 against HuggingFace BF16's 0.045, and 0.048 on Metal. **On Metal**
  (*measured* 2026-12-31; `GemmaModel.Image.Metal.cpp`), with the decoder in FP16, the greedy reply is HuggingFace's FP32 reply too, and so is the reply to the 960 x 640 picture
  of the preprocessing gate, from the pixels HuggingFace's processor made of it. Planned as an application plans it, with pictures the 12B has the context and chunk it has for text on all three devices,
  262,144 and 1,024, and writes the same text before a picture and after. On the M1 Pro the image weights' 119 MiB does not fit beside the uncompressed cache at that context, so the plan takes the FP8 cache, which
  decodes at 21.9 tokens a second against 22.0 (*measured* after a prompt of 512 tokens, not deeper). One picture and
  one question: it shows the path is right, not how well the model sees.
- **Preprocessing:** Mila's resize against torchvision's on the same images. **Passes, every value equal** (`hf_gemma_image_resize_reference.py`,
  `Gemma.ImagePreparation.cpp`), where a small difference had been expected. **The whole path,** a 960 x 640 PNG file decoded, resized and asked about, gives HuggingFace's FP32 reply token
  for token on both cards (`hf_gemma4_12b_image_prompt_reference.py --whole`), and the same through `Mila::Agents`.
- **Prefix reuse:** two prompts that differ only in their image never reuse each other's cache, nor do two
  conversations set aside and restored. **Passes on CUDA and on Metal** (`GemmaImageChecks.h`, one check for both): the same picture again
  reuses all but the last token, another picture under the same tokens reuses nothing from its first token on, and a conversation
  restored brings its picture with its caches.
- **The applications:** Mila Assistant, Chat and the inference server, over the binding, each answer about an
  attached image, and each refuse one by name on a model that takes none.
- **The 26B's tower:** tower parity against HuggingFace, then an image prompt token for token, at a
  context the plan states. The same picture gives the same bits with the tower on the device and passing through it a layer at a time.
  - *Tower parity passes on CUDA* (*measured* 2026-12-29; `Gemma.VisionTower.Cuda.cpp`, `hf_gemma_vision_tower_reference.py`). The soft tokens' relative L2 from HuggingFace's FP32 run, on synthetic patches:

    | Image, in soft tokens | Mila, RTX 5060 Ti | Mila, RTX 4070 | HuggingFace BF16 |
    |---|---|---|---|
    | 20 x 14 | 0.048 | 0.052 | 0.058 |
    | 90 x 1 | 0.043 | 0.044 | 0.056 |
    | 1 x 1 | 0.034 | 0.051 | 0.058 |

  - *The prompt passes on CUDA* (*measured* 2026-12-29, RTX 5060 Ti; `hf_gemma4_26b_image_prompt_reference.py`), on the 12B's picture and question. Along HuggingFace's FP32 reply of 18 tokens the logits'
    mean relative L2 from it is 0.027, where HuggingFace's BF16 run is at 0.020 and its FP32 run with causal masks over the picture at 0.065. The worst position is 0.096 against BF16's 0.042. Mila's own reply is
    HuggingFace's but for one word more, "a minimalist digital illustration", at a token where the two best are 0.37 apart and HuggingFace's BF16 run also takes the other.
  - *The two places pass on CUDA* (*measured* 2026-12-31): five pictures of 1 to 280 tokens give the same bits from either, on both cards, also after the block held something else. On the RTX 5060 Ti the model planned as an application plans it, at 83,968 tokens, gives the reply above from the picture, and
    writes text as it does loaded for text alone, before the picture and after.
- **Audio, in v0.22.0:** the same three, on the framed samples, an audio prompt and an attached clip.

## 7. Phasing

1. **The mask**, across every prefill path, on synthetic runs; no weights involved. Built on CUDA and on Metal.
2. **The 12B's image path:** converter and the package's image file, embedder, placement, the prompt with media, prefix reuse by
   content. Parity, then token for token. Built on CUDA (`0.21.0-dev+237`), the package's file through the store and the handle included, and on Metal
   (`0.21.0-dev+252`), there from the picture's file since `0.21.0-dev+253`. The package on the local hub carries the image
   file since `0.21.0-dev+253`. Left: Linux's picture decoder, without which a file is refused there by name.
3. **The applications:** images in a `Mila::Agents` message and Mila Assistant's attachments, built on Windows (`0.21.0-dev+237`) and run on macOS (`0.21.0-dev+253`); then Chat's `/image`, the
   binding and the inference server, once their decoder is contained (`../../../Agents/Messages.md` 4.4).
4. **The 26B's tower.** Committed to v0.21.0 (decided 2026-12-27; it was the first work to drain). Built on CUDA in the library (`0.21.0-dev+238`), and since `0.21.0-dev+251` with the tower in host memory,
   computing in the decoder's workspace, the planner choosing between the two (`../../../Deployment/Deployment.md` 2.2), and the image file in the package on the local hub. On Linux, in WSL on the RTX 5060 Ti, the tower gives the same bits from both places,
   and the whole model has the same plan and gives the same reply as on Windows (*measured* 2026-12-31). Left: Metal, whose build and text tests pass with the shared workspace.
5. **Video** (5.8), last of everything in v0.21.0 and only if there is time.
6. **Audio**, in v0.22.0: a framing and one `MultimodalEmbedder`, then the applications.

Qwen 4 35B-A3B's tower follows on what phases 2 and 3 build; its facts and its own work are `../Qwen4/Qwen4-MoE.md` 2.1.

## 8. Decisions

Decided 2026-10-04, as recommended:

1. **The soft-token budget** is the processor's 280 to start. A per-image choice from 70 to 1120 is
   added only when a use case needs it; more tokens for detail cost context, and a run above the chunk
   is refused (5.4).
2. **The resize** reproduces torchvision's antialiased bicubic, the reference's own; the preprocessing gate
   (section 6) measures what remains.
3. **The image decoder** is the system's: Windows Imaging Component, ImageIO on macOS, and libjpeg-turbo with libpng on
   Linux, in `Mila::Agents` (`../../../Agents/Messages.md` 4). *Decided* 2026-12-28, in place of a vendored `stb_image`,
   whose own documentation advises against it for files that are not trusted.

## 9. Non-Goals

- Audio on the 26B-A4B, which has none.
- The E2B and E4B models' audio and vision encoders.
- Generating images or audio.
