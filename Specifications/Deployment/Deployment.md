# Deployment Planning

Specification and implementation plan for deciding, once and in the library, how a model will run
on the hardware in front of it: which devices, how its blocks are placed across them, what context
length, and what prefill chunk. The decision is a value, the **plan**, that a load then executes
without deciding anything again.

**Status** (2026-12-27): phases 1 to 4 are built, in v0.21.0 (section 11), and with them installed models by name (8.1), the
allowed devices (12.8), the choice of the KV cache and of the draft model (12.11, 2.1), the memory a device holds (12.10), and
the host-memory plan for a model whose experts do not fit the card (3.7, but for step 3). Not built: one owner for each device
(12.12), and placement across devices (phase 5, after v0.22.0). Section 1 is the state this design replaced.

---

## 1. Problem Statement

*As it stood on 2026-09-16.* Every "auto" in Mila was decided somewhere different, and one of them was decided twice.

| Decision | Made in | How |
|---|---|---|
| Prefill chunk | `Lib/Src`, inside each transformer's `onBuilding` (`Gemma.ixx:623`, `Qwen.ixx:645`, `Llama.ixx:577`) | reads free device memory at build |
| The same prefill chunk, predicted | `Lib/Src`, in `getRequiredMemory` (`Gemma.ixx:347`) | reads free device memory again |
| Context length `"auto"` | Chat, `resolveAutomaticContext` (`Chat.Footprint.ixx:448`) | scans candidate lengths through `getDeploymentFootprint` |
| Whether a model fits | Chat, `Chat.ModelCatalog.ixx` | grades against one device's free memory |
| All of the above | MIS and the Python binding | nothing: the caller passes explicit values |

Three consequences:

- **The prediction and the build can disagree.** Both read live free memory, at different moments.
  On a card that drives a display the free memory moves between the two readings, so the build can
  take a different chunk rung than the prediction named (`MemoryFootprint.md` 11.3). It is one of
  two candidate causes of the open `GemmaFootprintCudaTests.GetRequiredMemory_BoundsActualConsumption`
  failure in the maintainer's environment, not yet diagnosed.
- **Users of different surfaces get different products.** A Chat user gets an automatic context
  length; a Python or MIS user must know the number.
- **Every new knob would repeat the pattern.** Splitting a model across devices (`LayerSplit.md`)
  needs a device list and a placement chosen against the footprint. Built the way context length was,
  it would be a fourth decision site, in one application.

---

## 2. What A Deployment Is

The values that decide how a model runs, and which of them a caller can choose today:

| Knob | Selectable at run time | Today |
|---|---|---|
| Devices | one device, by its index | caller; `LayerSplit.md` makes it the set the planner may use |
| Placement of blocks across devices | no | new, `LayerSplit.md`: the planner's, or fixed by the caller |
| Context length | yes, `withContextLength` | caller, or Chat's `"auto"` |
| Prefill chunk | no | the transformer, at build |
| Weight format | only for a BF16 package, by quantize-on-load to FP8 or FP4; a pre-quantized package fixes it (`requireStoredQuantizationMatches`) | caller |
| KV-cache compression | yes, `withKvCacheCompression( FP8 )`: every Llama layer, Gemma's global layers and Qwen's full-attention layers (its DeltaNet layers hold no cache), CUDA BF16 builds only (`dispatchKvCacheCompression`; Qwen's since `Qwen3.8.md` *The fp4-cb3 allocation*, the line here corrected 2026-11-25) | caller; priced, never chosen by the planner (`Quantization.md` KV decision 5). A caller whose person names no cache has `chooseDeployment` choose one per model from the planner's prices (12.11): Mila Assistant, Chat, the Python binding and the inference server do |
| Batch | fixed at 1 | not a knob |

The planner decides the first four. Weight format and KV-cache compression stay the caller's
(section 12); the planner prices the cache the caller asks for. Batch is part of the request,
never decided. If agents are decoded together, how many a device runs becomes the planner's to
decide (`Direction/DynamicDeployment.md` 4.3 and 14.3, a direction).

**The head width left the request at `0.21.0-dev+9`.** It existed only so a quality harness could
compute a sequence's log-likelihood quickly, and nothing outside `Lib/Src` and `Tests` set it; a
measurement knob on every family's public request is a diagnostic in the user's API. It is now
`withLogLikelihoodWindow` on the network configs that implement the measurement (`ModelFamilyParity.md`
8.2, G1), set by the harness that builds the network.

### 2.1 Features, selected per deployment

*Direction, decided 2026-10-04. Built: the draft model's default, and since 2026-12-28 an image path a request fixes by its
weights file (`Request::withImageWeights`; Gemma 4 on CUDA). A model with image weights is loaded with them unasked (2.2). `ModelHandle.md` 3.8 holds the
handle's half.* The table
above is incomplete: a package can carry features a deployment may or may not want -- an image path, an
audio path, a vision tower, a draft model -- and on a 16 GB card they compete with context for the same
bytes. The 26B-A4B's vision tower is 1.15 GB at BF16, more than the whole of its cache on that card (2.2).

| Knob | Selectable | Who decides |
|---|---|---|
| Images, where the package carries their weights | always on; a program can ask for text alone | the planner, for the tower's place and the largest image (2.2) |
| Audio, where the package carries it (v0.22.0) | per request | caller, or the planner within a stated floor of text context |
| Draft model | per request, where the package carries one | caller, or the planner: on at the measured K where its speedup is measured and the planned context fits with it |

*The draft model's default, decided 2026-10-06.* Every Gemma 4 package carries its drafter. Left to the
planner, the drafter is selected wherever its speedup on that model is measured (`Gemma4Mtp.md` section 5) and the
context the planner would choose without it still fits with it loaded; the plan says which it chose. An application
takes the default from the plan and never holds its own -- Chat offers a setting to turn it off.

*Built 2026-12-23*, in `chooseDeployment` (12.11), above the planner as the cache's choice is.
- **The rule.** The model is planned with the draft model its package carries and without it, with each KV cache, and the plan of most merit is taken
  (section 5). So the draft model is used where it costs no context and no prefill chunk. The experts it moves to host memory rank below it: Qwen 4's
  speedup was measured with them there.
- **The tokens a round** are the architecture's (`draftTokens`): Gemma 4 12B 3, 26B-A4B 2, Qwen 4 six at most, its head
  stopping sooner where it is unsure. `InstalledModel::speculativeDecode` gives the file and the number.
- **What the person settled** goes in as `Deployment::Preferences`: the cache, and whether a draft model may be used. Mila
  Assistant leaves both open. Chat's `draft_model` is `auto` or `off`; the Python binding's `from_store` takes
  `draft_model=True` for Gemma and Qwen 4, and the inference server `MILA_DRAFT_MODEL`.
- **On the two cards** (*measured*). The 5060 Ti runs Qwen 4 at 262,144 with its head, 70 experts a layer on the card
  in place of 84. The 4070 leaves it out: at 98,304 the plan already pins nearly all the host memory Windows allows,
  and the experts the head displaces have nowhere to go. A 12 GB card with more host memory is not measured.
- **On Gemma 4** (*measured 2026-12-27*, 5060 Ti). The 12B keeps its 262,144 with the drafter and writes 1.6 to 2.5 times
  faster. The 26B-A4B's plan takes the whole card, so the rule leaves its drafter out (`Gemma4Mtp.md` 4.7).

The rules carry over unchanged. Each feature is fixed by the caller or left to the planner like any other
value; the plan prices the selection exactly, and `PlanEqualsBuild` holds a selection as it holds the rest;
a selection that does not fit is refused naming the feature and what fits without it -- "image input needs
1.2 GB on the device; at 64K nothing fits" -- not discovered as an allocation failure; and a feature not
selected allocates nothing. The weight format remains the caller's.

**The bytes a selection spends are recovered first.** One `cudaMalloc` per weight tensor, each rounded to
the 2 MiB granule, cost a model 64 to 679 MiB. Since 2026-10-19 a block's weights are one allocation
(`MemoryFootprint.md` 11.8.1), priced so that what the planner reads stays what the build allocates, and what
rounding remains is 11 to 75 MiB a model. Gemma's keys stored once
(`RopeInAttention.md`) is the family's own lever.

### 2.2 Images, and where a vision tower's weights are

*Decided 2026-12-28. Built: Gemma 4 12B on CUDA, loaded with its image weights unasked by the model handle, `Request::withTextAlone` leaving them out (`0.21.0-dev+237`). The plan states the largest
image it reads, which is the model's normal size (`Plan::largestImageTokens`), and where the image weights are (`Plan::imageWeightsPlacement`, which a request may fix). Qwen 4's tower (since 2026-12-30) and Gemma 4
26B-A4B's (since 2026-12-31) run on CUDA from either place, the planner choosing. Gemma 4 12B has an embedder and no tower, and a request to keep that in host memory is refused by name. A published model is planned before it is installed with its image weights, from their file's header. Not built: images above the normal size, and the reasons a plan gives for both.*

**An image is input of the same standing as text.**

1. **A model that accepts images is loaded ready for them.** Its package's image weights are part of every plan, unasked. Only a program that asks for text alone gets a
   plan without them. So no image ever makes a model load again. A package that carries no image weights, as those published before v0.21.0, loads for text and says so.
2. **An image of the normal size is part of what a plan must hold,** like the shortest context a request accepts. A deployment that cannot read one is not a candidate. Where nothing fits, the refusal
   names the images, and says what fits for a program that asks for text alone.
3. **The planner decides where a tower's weights are,** on every device: on the device where there is room, otherwise in host memory. Both places give the same output.
4. **In host memory a tower takes nothing from the conversation.** It runs in the decoder's prefill workspace, which is idle until the prompt is read, so the plan keeps its
   context, prefill chunk, experts, draft model and cache. Where that workspace is smaller than a normal image needs, the difference is priced as device memory.
5. **Two things may be traded: images above the normal size, and how fast one is read.** They come last in the order of merit (section 5): first the largest image a plan can read, up to the
   model's limit, then the tower on the device. Neither is ever bought with a line above it. A request can fix either.

The plan states the largest image it reads, where the tower is, and the reason for each.

**The normal size** is a fact of the model.

| Model | Normal | Its limit |
|---|---|---|
| Gemma 4, both | 280 tokens, where the model starts | 1,120, of which Mila can offer 560 today (`../Dnn/Models/Gemma/Gemma4Modality.md` 5.4) |
| Qwen 4 35B-A3B | 4,096 tokens (*decided* 2026-12-28): a 2560 x 1440 screen whole, at 3,600; its card names no usual size | 16,384 |

**The two places.**

- **On the device**, loaded with the model.
- **In ordinary host memory**, read at the load. For an image each layer is copied to one of two pinned buffers and from there to one of two slots in the workspace, one layer computing while the next
  arrives. Only the two buffers count in the pinned budget (3.7): 61 MB for Qwen 4's tower and 81 MB for Gemma's, in place of 0.89 and 1.15 GB.
  What is not a layer takes its turn there too: each model's patch projection in the second slot before the layers; after them Gemma's pooler and projection, 6.5 MB, in the slot the last layer leaves free, and Qwen 4's merger, twice a layer's size, over both.
  The load puts each part in its slot as the components load themselves and copies back what is there, so no layout of theirs is assumed (`CudaWeightStaging`). Which part goes where is one piece of code for every tower (`VisionTowerParts`).

The decoder writes over the workspace, so the image's tokens leave it before the prompt is read. Qwen 4's are copied to ordinary host memory, and each prefill chunk takes its own from there: one image may span two chunks or be asked about again. A Gemma image
never crosses a chunk (`../Dnn/Models/Gemma/Gemma4Modality.md` 5.4), so its tokens go straight to their rows of the chunk's embeddings, which are not in the workspace.

*Not taken: the whole tower in pinned memory.* It is 1 to 5 ms faster an image, and on a machine that already pins all it may it costs the conversation (Qwen 4 on the RTX 4070, below).
A device whose memory is the machine's keeps the tower loaded: there is no second place.

**What the planner has to price.** The tower's working memory and its two slots against the workspace, *priced* from the workspaces' own lists of slots, with the working memory of the larger half of a layer:

| Model, prefill chunk | Workspace, as one block | Largest image inside it |
|---|---|---|
| Gemma 4 26B-A4B, 1,024 | 115 MB, and 34 MB of attention buffers | 280 tokens in 110 MB, with both slots |
| Gemma 4 26B-A4B, 512 | 57 MB, and 17 MB | none of the normal size: the 52 MB more are priced |
| Qwen 4, 4,096 | 728 MB, and 67 MB | about 10,700 tokens |
| Qwen 4, 2,048 | 373 MB, and 34 MB | about 5,000 tokens |
| Qwen 4, 1,024 | 187 MB | none of the normal size: it needs 250 MB, and the 63 MB more are priced |

Qwen 4's 250 MB for 4,096 tokens are the built tower's: 189 MB to compute in and 61 MB for the two slots.

Gemma's rows are the built tower's own list (*priced* 2026-12-31): 29 MB for a normal image, its feed-forward taking a quarter of the patches at a time, and 81 MB for both slots. Images of 560 and 1,120 tokens need 139 and 197 MB with both slots,
which its workspace held while attention's activations and the feed-forward's lay side by side (203 MB, below), and which are priced when larger images are offered.

So at the chunks both models plan on Mila's two cards a normal image fits, with both slots. Without sharing the workspace, Gemma 4 26B-A4B's plan on a 16 GB card drops from a 1,024-row chunk to 512 for two slots and the working memory
(*planned* 2026-12-28, at 142 MB), and with the tower whole on the card it holds 512 tokens and not 1,024 (*planned* 2026-12-29, 87 MB over with 77 MB of working memory; with 29 MB, 39 over by arithmetic).

**What each place costs in time.** Qwen 4's own tower, from an image in host memory to its tokens, the same bit for bit from both places on both cards (*measured* 2026-12-30, medians of five; `Qwen4.VisionTower.Cuda.cpp`):

| Image | RTX 5060 Ti: on the device, host memory | RTX 4070 |
|---|---|---|
| 280 tokens | 57, 87 ms | 52, 147 ms |
| 1,024 tokens | 182, 190 ms | 162, 185 ms |
| 3,600 tokens | 1,139, 1,149 ms | 974, 990 ms |

A small image waits for the copy, 893 MB whatever its size, and a large one hides it behind the computing. The tower's part of a load is 0.45 to 0.54 s in place of 0.20 to 0.22.

Gemma 4 26B-A4B's own tower, the same way (*measured* 2026-12-31, medians of seven; `Gemma.VisionTower.Cuda.cpp`). It has more to compute for each byte copied, so on the first card nearly all of the copy is hidden:

| Image | RTX 5060 Ti: on the device, host memory | RTX 4070, which does not hold the model whole |
|---|---|---|
| 260 tokens | 105, 111 ms | 92, 184 ms |
| 280 tokens | 112, 118 ms | 99, 186 ms |

The tower's part of a load is 0.62 s in place of 0.11 on the first card, and 0.74 in place of 0.20 on the second.

Before a tower was built, with the library's `Linear` and vision attention at each tower's sizes and random weights, the norms, gates and additions left out (*measured* 2026-12-28), 27 layers to the last one's output:

| Image | RTX 5060 Ti: on the device, host memory | RTX 4070 |
|---|---|---|
| Gemma 4, 280 tokens | 85, 89 ms | this model does not fit |
| Gemma 4, 560 tokens | 211, 216 ms | -- |
| Gemma 4, 1,120 tokens | 583, 589 ms | -- |
| Qwen 4, 1,024 tokens | 131, 135 ms | 113, 130 ms |
| Qwen 4, 4,096 tokens | 1,144, 1,153 ms | 954, 963 ms |

With one slot an image takes 34 to 114 ms longer than with two (*measured* with pinned weights). Qwen 4 at 11,881 tokens takes 8.1 s on the 5060 Ti in either place, measured with pinned weights.

**The workspace is free to lend.** With every activation the components publish overwritten by NaN between two turns, both Gemma 4 models and Qwen 4 wrote the same tokens as without
(*measured*, 5060 Ti, and Qwen 4 on the 4070 as well). A block's query, key and value splits are not published and were not overwritten; each pass writes them before it reads them.

**One block of memory** holds each model's workspace, so that either the decoder or the tower lies in it. In both, attention's activations and the feed-forward's lie over one another, since a block never needs the two at once: for every Gemma 4 model this gives back
99 MB (26B-A4B) and 113 MB (12B) at a 1,024-row chunk, whether it reads images or not (*measured* 2026-12-31, the same replies token for token, greedy and sampled, with and without the draft model). Gemma's 47 MB table of positions, larger than a slot, stays in host memory, where the rows an image needs are picked.

**Qwen 4 on the RTX 4070, where pinned memory is short.** Its experts already pin 14,518 of the 15,418 MiB Windows allows. The tower would fit in the 900 MiB left, but the last block pinned needs twice its size free
(3.7), so the plan pays for it. *Planned* 2026-12-28 on that card's own readings, 11,106 MiB free, the tower taken as 878 MiB and the two buffers as 60:

| The tower's weights | Context | Chunk | Experts a layer | Pinned memory left |
|---|---|---|---|---|
| none, text alone | 262,144 | 2,048 | 64 | 900 MiB |
| pinned whole | 229,376 | 1,024 | 70 | 432 MiB |
| in ordinary memory, two pinned buffers | 262,144 | 2,048 | 64 | 840 MiB |

So the two buffers are what this card needs, and the workspace at its 2,048-row chunk holds a normal image. On the 5060 Ti, which leaves 3,198 MiB unpinned, all three plans are the same.

- **The 4070 does not carry a master with this model** (*measured* 2026-12-29, eight questions on different subjects in one chat of Mila Assistant, near its start and again past 73,000 tokens, one run each, FP8 cache, no draft model). A master needs 45 tokens a second (section 5), with vision and without losing context for it:

  | | Text alone | Tower whole on the card |
  |---|---|---|
  | Context, chunk, experts a layer | 262,144, 2,048, 64 | 208,896, 1,024, 58 |
  | Near the start, tokens a second (slowest reply) | 45.7 (27.0) | 33.2 (26.5) |
  | Past 73,000 tokens | 34.7 (25.4) | 27.6 (21.5) |
  | Replies at 45 or more | 7 of 16 | 0 of 16 |
  | Reading 60,000 tokens or more | 64 s | 140 s |

  The tower in ordinary memory gives back the plan for text alone and, on a short reply, its rate (*measured* 2026-12-30, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1). The eight questions are not asked again: by the first column it is still short once a conversation is long. Three replies on one text run faster, to 80 a second, as the experts in use move to the card (`mila-reply-latency`), which is not how a master is used.
- *Open:* ordinary memory can be written to the page file on a computer short of it, and an image then waits on the drive; reading 1.15 GB took 0.36 s.

**Why no image may cost a second load** (*measured* 2026-12-28, 5060 Ti where not said, weights read from the drive and then from Windows' file cache). A saved cache goes back only into the loaded model that
saved it, so the whole conversation is read again:

| | Release and plan | Load | Read 8,192 tokens | Read 65,000 tokens |
|---|---|---|---|---|
| Gemma 4 12B | 0.1 s | 2.0, 1.0 s | 2.8 s | 35.6 s |
| Gemma 4 26B-A4B | 0.8 s | 3.1, 1.5 s | 1.5 s | 20.6 s |
| Qwen 4 | 1.7 s | 7.4, 6.9 s | 2.4 s | 18.2 s |
| Qwen 4, RTX 4070 | 1.7 s | 7.7, 7.2 s | 10.3 s | 81.0 s |

**The figures** are each model's: `../Dnn/Models/Gemma/Gemma4Modality.md` 4.1 and `../Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1. By them the tower is on the device from
24 GB for Gemma 4 26B-A4B and from 32 GB for Qwen 4, and in host memory below.

*Gates:*
- On readings from 12 to 48 GB in small steps, for both models, more memory never plans less, and every plan reads a normal image. Text passes
  (`DeploymentPlanner.DeviceSizes.Cuda.cpp`, since 2026-12-28), and with images Qwen 4 (2026-12-30) and Gemma 4 26B-A4B (2026-12-31). These check decisions. Speed on 24 GB and above is not measured.
  From 4 to 48 GiB free in steps of 512 MiB, Qwen 4's plan with images is the plan for text alone at 81 of 89 sizes (*planned* 2026-12-30). At three it has one expert a layer fewer, for a table of 2 MiB that is the tower's own. At the other five, under 7 GiB
  free, the prefill chunk is 1,024 rows or fewer, and the tower's block costs 4,096 to 16,384 tokens of context, or the plan at 4 GiB.
  From 12 to 48 GiB free, Gemma 4 26B-A4B's is the plan for text alone at 67 of the 69 sizes that hold the model (*planned* 2026-12-31). At 14.5 GiB, on a chunk of 512, it has 4,096 tokens of context fewer, and at 14 GiB, the least that holds the model with a chunk of 128, there is no plan with images.
  The tower is on the device from about 18.1 GiB free.
- On both of Mila's cards, the plan with images has the context, chunk, experts, draft model and cache of the plan for text alone, and text replies are the same tokens at the same rate. **Passed** for Qwen 4 2026-12-30, but for one expert a layer of 103 on the
  RTX 5060 Ti (`Qwen4Model.Image.Cuda.cpp`). **Passed** for Gemma 4 26B-A4B 2026-12-31 on the RTX 5060 Ti, the card that holds it: 83,968 tokens, a 1,024-row chunk and the FP8 cache with images and without, and the same tokens before a picture and after (`GemmaModel.Image.Cuda.cpp`).
- The same image gives the same bits with the tower in either place. **Passed** on both cards for Qwen 4 2026-12-30 and for Gemma 4 26B-A4B 2026-12-31.

---

## 3. Design

### 3.1 The fact the design rests on

**Pricing a deployment allocates nothing.** Construction allocates nothing (`MemoryFootprint.md`
3.1), and `getRequiredMemory( BuildContext )` is exact against the build (Gate A, `MemoryFootprint.md`
Phase 6 step 3). So every candidate deployment can be priced, many times, before anything is
committed to a device.

### 3.2 Plan, then execute

```cpp
auto planned = GemmaModel<Cuda, BF16>::planDeployment( path, request );   // decides; allocates nothing
auto model = GemmaModel<Cuda, BF16>::load( path, planned->best() );       // executes exactly this plan
```

The plan is decided once, from one reading of each device's free memory, and the load executes it.
**The load never re-derives a value the plan holds.** The structural problem in section 1
disappears; it is not handled more carefully.

### 3.3 The types

**Decided 2026-09-23 as the shape to start from.** Names and accessors may move once real callers use
them; the two structural decisions below -- a refusal instead of an infeasible plan, and the ranking on
the result instead of on a plan -- are the ones to keep.

```cpp
std::expected<Deployment::Plans, Deployment::Refusal> planDeployment( path, request );
```

- **`Deployment::Request`** — what the caller asks for. Each plannable knob is either a value or `auto`:
  the **allowed devices** (a set with no order, every device the build sees when unset; 12.8), placement
  (the planner's, or a `DevicePlacement` the caller fixes, `LayerSplit.md` 6.1), context length (a number, or `auto` between a floor and a ceiling, as
  Chat's `resolveAutomaticContext` already takes them, `Chat.Footprint.ixx:448`). Also
  the fixed inputs: weight format and **headroom** — bytes to leave free on each device.
  Headroom is a caller input: how much another process or a display needs is a fact about the user's
  machine, not a Mila constant.
- **`DeviceReading`** — one device's identity, free bytes and allocation granularity, taken once by the
  planner. **`DeviceReadings`** holds one for each device and is an input to `planDeployment` for Gemma and Qwen 4: a device it
  does not hold is read when its graph exists (section 9) and keeps that reading, so plans that are compared are priced against the
  same memory. A caller can give it readings of its own, to ask what another device would run. Llama and Qwen 3.8 still read the device for themselves.
- **`Deployment::Plan`** — one deployment that can be loaded: the resolved values (devices,
  `DevicePlacement`, context length, prefill chunk), the readings they were decided against, the
  per-device and total `MemoryStats`, and for each value the **limit** that stopped it being larger
  (section 6). A plan exists only when it can be loaded, so it has no feasibility flag and no field that is
  meaningless on a plan that does not fit. It is loadable *as of its readings*: on a card that drives a
  display, free memory can still move before the load (section 9). Also:
  - **What it was priced for.** The package facts pricing read: architecture, geometry and stored
    weight format. Not a content hash — two packages with the same geometry and format price
    identically, so a plan is valid for either, and invalid for anything else (section 7).
- **`Deployment::Plans`** — the planner's answer when anything fits: every plan it would offer, ranked by
  the objective (section 5), never empty. `best()` is `rankedPlans().front()`. Each entry is the best
  plan for one device set the planner considered — each card alone, and the cards together — so a
  caller who prefers "both cards at 65536" to "one card at 8192" loads that entry without planning
  again. Same-device trades are not entries: a caller who wants the other side of a trade fixes
  the context (section 5). The ranking lives here rather than on a plan, because a loaded model keeps
  the plan it runs (section 3.6) and must not carry plans it is not running. Until a model splits, each
  allowed device alone is one entry, so a request allowing one device has one.
- **`Deployment::Refusal`** — the planner's answer when nothing fits what the request allows: the **reason**
  as an enumerated value (section 6), one **`DeviceShortfall`** per allowed device planned (its reason, its
  reading and the priced footprint that did not fit), the present devices the request did not allow, and any
  name it gave that matches no present device. A device not allowed is described -- id, hardware name, stable
  identity -- and never read, since reading a CUDA card's free memory creates a context there that holds memory
  for the rest of the process. There is no separate exception path for "does not fit": a refusal is a returned
  value, and the caller must handle it to reach a plan.

`DeploymentFootprint` and `PrefillChunking` (`Component.MemoryStats.ixx:236`, `:263`) are the pricing of
one candidate and stay as they are. A plan is a decision among candidates. **"Footprint" names a price;
"plan" names a decision.** Neither is used for the other.

### 3.4 The plan across the lifecycle

A plan's parts are consumed at different stages, and each stage receives only its own part:

| Part | Consumed at | Carried by |
|---|---|---|
| Weight format | dispatch, before construction: it selects the transformer type (`QuantizationDispatch.ixx`) | `WeightQuantization` (existing) |
| Devices and block placement | construction: execution contexts bind once, here | `DevicePlacement` (`LayerSplit.md` section 4) |
| Context length, batch, prefill chunk | build | `BuildContext`, which gains the resolved chunk |
| Readings, footprints, limits | nothing in the graph | `Deployment::Plan`, kept by the model |

A transformer never sees a `Deployment::Plan`. `DeviceId` keeps meaning one device.

### 3.5 Alternatives rejected

**Keep "auto" in the applications.** Every application would re-implement it or go without,
and a Mila capability (splitting a model) would reach users only through whichever one implemented
it. Rejected.

**Decide inside the build, more carefully.** Takes one free-memory reading during `build()` and
threads it to the prediction. It still makes the decision after construction has bound devices, so it
cannot choose devices or placement. Rejected.

**A single `fit()` call that loads.** Hides the decision inside the load, so a caller cannot see or
report what was chosen, or price a deployment without committing to it. `fit` also means *train* in
most ML libraries, and Mila trains. Rejected in favour of plan, then execute.

cuBLASLt's matmul API is prior art for the shape rather than the problem, and this design takes three of
its ideas, not its interface: a query that returns **ranked candidates, each with its own resource cost**
(its heuristic's per-algorithm workspace size; here, `rankedPlans()` with per-device footprints); a **check**
that puts a caller's own choice through the same validation as a chosen one (here, a fully fixed request,
section 7); and **a decision valid only for the inputs it was made for** (an algorithm for its descriptors;
here, a plan for the package facts it priced). Its empty answer is kept too: when nothing qualifies there
are no plans. What it does not take: its silence about why -- `cublasLtMatmulAlgoGetHeuristic` returns a
count of zero or a coarse status, and the detail goes to a log -- which the refusal's reason replaces,
because each reason here points a person at a different lever; its opaque ranking, which the per-value
limit replaces; its null-algorithm "decide at execution" fallback, which section 7 rules out; and its
attribute-setter style, which Mila's builders already cover.

### 3.6 One path, three depths

Simple to use, powerful when needed, and consistent throughout. Each depth is the same mechanism with more
of it visible:

```cpp
// 1. Just run it: every plannable knob auto. A refusal is thrown, naming the reason and the numbers.
auto model = QwenModel<Cuda, BF16>::load( path, Deployment::Request{} );

// 2. Look first: plan, inspect, then run exactly that.
auto planned = QwenModel<Cuda, BF16>::planDeployment( path,
    Deployment::Request{}.withHeadroom( 512 * MiB ) );

if ( !planned )
    return report( planned.error().reason(), planned.error().readings(), planned.error().footprint() );

const Deployment::Plan& best = planned->best();    // e.g. 5060 Ti alone, context 4096
best.contextLimitedBy();                         // ContextLimit::FullPrefillChunk

auto model = QwenModel<Cuda, BF16>::load( path, best );

// 3. Choose among trades: take the plan the objective ranked second (Phase 5: both cards).
auto model = QwenModel<Cuda, BF16>::load( path, planned->rankedPlans()[ 1 ] );
```

`std::expected` is C++23, which Mila's public surface already requires: consumers `import Mila;`, and exported
modules already use C++23 library facilities (`std::ranges::fold_left`, `Tensor.ixx`). Calling `.value()` on a
refusal throws `std::bad_expected_access`, whose message names no reason; `load( path, request )` therefore
throws Mila's own exception carrying the reason and the numbers, and callers of `planDeployment` check first.

Three rules keep it consistent:

- **One request type for every surface.** C++, Chat, the Python binding and MIS all send a
  `Deployment::Request`; no surface has a knob the others cannot express.
- **Every load is plan, check, execute.** A request with every knob fixed is planned and checked like any
  other, so an explicit deployment and an automatic one cannot diverge (section 7).
- **A model reports the plan it runs.** A loaded model exposes its `Deployment::Plan`, so what an application
  shows is the object that ran, not a second derivation of it.

Per family the surface is two entry points, `planDeployment` and `load`, and the types of section 3.3.
Nothing else is added.

### 3.7 Opening a model: claim, read, plan, take

***Agreed 2026-12-26. Steps 1 and 2, the reading and the plan, are built; steps 3 and 4 are not.*** A device is free, loading or in use, and an opening on one that is not free is refused at
once (12.12). Host memory has no owner: it is a resource that has what a deployment needs, or does not. Nothing waits.

**What it replaces.** A plan learned how much host memory the system will lock by locking it, up to 15 GiB, and letting it go;
the load then locked it again. The answer could be stale at
once, every other program was refused meanwhile, and two plans together each found a part. It rested on a sentence that is
false, that the system reports no limit. A reading carried from plan to plan, one saved in Mila Assistant's settings, two
margins and a second trial had been built around it. All of it is gone.

Device memory has the same gap today: a program reads what is free, plans, and takes it later, and nothing tells a second
program that reads in between.

**The design.** Opening a model:

1. **Claim** the device, which is loading from then on, or be refused at once with its owner named (12.12). With several devices
   allowed, the ones that are not free are left out.
2. **Read** from the system the device's free memory and the host memory that can still be locked. Reading takes nothing, and
   Mila keeps no account of its own of either.
3. **Plan,** by arithmetic. The host memory a load locks is known exactly, block by block and in order
   (`Deployment::Plan::pinnedHostBlocks`), so it is a second budget beside the device's in the one search. An automatic context is
   the longest that this device and the host memory left hold, so it differs between two devices of different memory, and
   with what is already open. A fixed context fits or is refused.
4. **Take** all the memory the plan names, on the device and on the host, the buffers the weights are read through included, and
   keep it. It is all there, or the opening is refused, saying which memory fell short and by how much. Nothing is tried
   again: the context is the plan's, and the load never changes it.

Then the weights are read into memory already held. The device is in use until the model is closed; the system ends the claim
when a program ends, however it ends.

`planDeployment` alone claims nothing and takes nothing: its plan is what the computer would hold at that moment. `load( path,
plan )` does steps 1 and 4. Listing models is planning, so it takes no memory.

**The rule of the arithmetic** (*measured* 2026-12-26 on the PC). An allocation, rounded up to 2 MiB, is taken when twice its
size is left, and refused when it is not. So a plan's blocks fit when, for each in order, those before it and twice itself are
within the limit. It predicted the trial's answer exactly for 12 of 12 random mixes of 1 MB to 1.5 GB blocks, and
explains why 256 MiB blocks stopped at 14.75 GiB and 64 MiB ones at 14.94. No margin is needed beside it.

**Where the number comes from.**

| | The limit | This program's own use | |
|---|---|---|---|
| Windows | DXCore, `AdapterMemoryBudget`, the non-local group: 15.13 GiB of 31.76 | the same call | *measured*, 23 ms with its setup |
| Linux, WSL included | `MemAvailable` in `/proc/meminfo`, ordinary free memory standing in for what can be pinned, less 6 GiB | already taken from it | *measured* in WSL below; **Linux itself not: no such machine here** |
| macOS | one memory, so there is no second budget | | |

On Windows a card is matched to its DXCore adapter by LUID. A plan against the whole device (`withWholeDeviceMemory`) is held to all the
system allows instead of what is left. A system that says nothing leaves the device's memory to decide alone.

Built as `Device::getPinnableHostMemoryInfo`, which gives a `PinnableHostMemoryInfo`; its `required` is the rule above, what must be left for a plan's blocks.

**Host memory is one amount for the computer, whatever the number of devices** (*measured* 2026-12-26 on the PC, both cards,
64 MiB blocks):
- *One program, both cards:* 14.94 GiB locked through the first, then nothing more through the second. Its own use is reported
  whole on each adapter, so it is read from one and never added up.
- *Two programs, a card each:* they share about 16 GiB, half the computer's memory. Windows says how much of it every program
  holds, Mila's or not (DXCore, `AdapterMemoryUsageBytes`, summed over the adapters), and how much there is
  (`SharedSystemMemory`, 15.88 GiB). What is left is the difference, and never more than this program's own limit:

| Held by the program on the other card, GiB | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|
| What is left, *arithmetic* from the system's two numbers | 13.81 | 11.81 | 9.81 | 7.81 | 5.81 | 3.81 | 1.81 |
| Could be locked, the lower of two directions where both were run | 13.94 | 12.38 | 9.81 | 8.06 | 6.25 | 3.94 | 2.06 |

Two programs on *one* card do not follow this: with 10 GiB held, more than 11 was still taken. One owner a device rules that
case out between Mila's programs.

**No system has a call for the pinned memory available.** Windows gives the two numbers it follows from. Linux gives neither, and its
free memory stands in for it: with no Windows beneath, pinned memory should come out of that alone, which is an assumption until
it is measured on such a machine.

**The margin on Linux** (*measured* 2026-12-26 in WSL on the PC, 21.5 GiB given to it). WSL is Linux to Mila, and its drivers map every
CUDA call to Windows, whose limit lies below the free memory WSL reports. That free memory does fall by what another WSL
program pins, so a margin under it holds with two programs too:

| Held by the first program, GiB | 0 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| `MemAvailable` | 20.56 | 18.28 | 16.47 | 14.44 | 12.64 | 10.64 |
| Could be locked by the second | 14.75 | 14.0 | 12.0 | 10.0 | 8.0 | 6.0 |

Leaving 4 GiB is too little in all six, by 0.3 to 1.8 GiB; leaving 6 is enough in every one. It is one number for every Linux, measured on one computer, and takes much of a
small one. A WSL given far more than half the computer's memory could still plan past Windows' limit. DXCore can be asked in WSL and was, but
answers only for the program asking (0x887A0001 for the rest), so a second program planned too much; and `D3DKMTQueryStatistics`, which does say, is
reserved for the system's own use by Microsoft's documentation.

**Past what is left, nothing can be mended** (*measured* 2026-12-26 on the PC, Windows and WSL, a program on each card). A program that
passes its own limit is refused and carries on. One that passes what the two together may lock loses its card: the refused
allocation, and every call to the card after it, answer *out of memory*. Letting everything go, resetting the context, a second context
made before, a wait, and closing the first program were tried on both and did not help; only a restart of that program did. The same was
[reported on Windows in 2024](https://forums.developer.nvidia.com/t/program-stucks-on-cudaerrormemoryallocation-after-failing-a-cudamallochost/304270),
and not resolved. So the plan stays within the reading, and step 4 is no safe place to find out.

| | The first | The second |
|---|---|---|
| 8 GiB held, then more than is left asked for on the other card | carries on | loses its card |
| Each asks for 10 GiB at the same moment | loses its card | loses its card |
| Each asks for 7 GiB at the same moment | works | works |

It is not Mila's alone. llama.cpp (b13579, WSL, *measured* 2026-12-26) told to pin its weights, 3.9 GiB with about 2.9 left, was given
them, and its next call to the card answered *out of memory* and ended the program. At its default it maps the file, pins
little, and ran as usual.

- *Open:* two programs opening on two devices at the same moment both read the same amount as left, and can both lose their cards.

**A pinned block is counted once for each card its program uses** (*measured* 2026-12-29, Windows, driver 621.24). With one card in use, 3 GiB pinned lowers what is left by 3 GiB. With both, Windows
reports the block on both adapters, the reading added them, and what was left fell by 437 MiB more. Every program that plans uses every card it may read, so this was
the usual case. The count erred low: it shortened a plan, and did not let one take too much. It grew with what was held: beside a split Qwen 4, with 9,934 MiB pinned, the reading would have said nothing was left where
5,560 MiB was (*arithmetic*, from the two counters). The table above was measured with one card for each program, so it did not show this.

Since 2026-12-29 this program's own memory, which Windows gives for each adapter, is taken out of the sum and counted once. Another program's cannot be told apart, so it stays counted for each card it uses, which is
safe and may refuse a second model that would fit.

The count of all programs also lags: read at once after 3 GiB were pinned, it held 2 of them, where the program's own figure held all 3. So for a moment another program reads too much, which is the open race above.

**What it does not cover.** Programs that are not Mila's take memory as they like, so step 4 can refuse for them too. Windows and
WSL, or a container, do not see each other's claims.

**Alternatives rejected.**
- *A lock around the trial.* Built and removed 2026-12-26. It keeps the trial, and between the trial and the load the memory is
  anyone's.
- *Planning again when the memory is refused.* It is the race, met with a retry.
- *An owner for host memory.* It would refuse a deployment the computer has room for.
- *Mila's programs recording the host memory they hold, for each other to subtract.* A second account of what the system already
  counts: it misses every other program, and can differ from what is there.

**What went:** `Device::readPinnableHostBytes`, `PinnableHostMemory` and its carriers on the request, the reading and the plan,
`fitPinnedExperts` with `kPinnedMargin` and `kPinnedRoomBlock`, the reading handed on in `chooseDeployment`, and Mila
Assistant's saved `pinnable_host` with its own plan-again. **What stayed:** `ContextLimit::HostMemory` and
`HostMemoryDoesNotFit`, now decided by the arithmetic, and each app's words for them.

**Steps,** each built and tested on Windows and in WSL before the next:
1. The reading: the system's number on each platform, and the rule as a function of its own.
2. The plan: one search over both budgets; everything named above is deleted.
3. The load takes all its memory before it reads a weight.
4. The claim of 12.12.

**Gates, written before the build:**
- **H1** Planning, listing and pricing lock nothing: the program's own use is the same before and after, and no pinned
  allocation is made.
- **H2** The rule is exact: random mixes of blocks, and for Qwen 4 on each card a plan at the limit loads while the next
  context step is refused by the system as the arithmetic says.
- **H3** On a quiet machine no context, cache choice, expert count or draft model is worse than today's: 262,144 on the
  5060 Ti, 47,104 (BF16 cache) and 98,304 (FP8) on the 4070. A better one is reported.
- **H4** A load asked for while models are being listed plans the same deployment every time, 10 of 10. Today 6 of 15.
- **H5** Two programs opening on one device at the same moment, 10 times: one opens, and the other is refused at once with the
  owner's name, while the first is still loading and after. With Qwen 4 open on one device, an automatic opening on the other plans on
  the host memory left and loads, or is refused by its plan.
- **H6** Planning takes under 0.1 s; today 2.4 s, and 5.1 on the 4070.
- **H7** A program killed at each of the four steps leaves the device free to claim.

**Steps 1 and 2 against the gates** (*measured* 2026-12-26 on the PC, Windows):
- **H1** met: the program's own use is the same before and after three plans, and no plan makes a pinned allocation.
- **H2** in part: with Q8_0 dense layers on the 4070, 262,144 (FP8 cache) and 159,744 (BF16, held to host memory) both load and answer. The next step
  being refused by the system was not tried on the model; the rule itself was, above.
- **H3** met, against the build of 2026-12-23, whose own improvements since are in the difference too. BF16 dense layers, no draft head:

  | | Before | After |
  |---|---|---|
  | 5060 Ti, BF16 cache, automatic | 262,144, chunk 1,024, 56 experts a layer | 262,144, chunk 2,048, 60 |
  | 5060 Ti, FP8 cache, automatic | 262,144, chunk 4,096, 84 | 262,144, chunk 4,096, 92 |
  | 4070, BF16 cache, automatic | 55,296, chunk 1,024, 56 | 75,776, chunk 1,024, 58 |
  | 4070, FP8 cache, automatic | 110,592, chunk 1,024, 56 | 147,456, chunk 1,024, 58 |

- **H4** met: 10 of 10 loads asked for while Mila Assistant listed models planned the same full deployment.
- **H6** met: 0.02 s on the 5060 Ti and 0.035 on the 4070.
- **H5** and **H7** belong to step 4.
- *In WSL:* the package that takes 262,144 on the 4070 in Windows takes 114,688 there, held to host memory by the margin; it loads and answers.

**Open:**
- *Linux itself.* It refuses nothing until its memory is gone and then ends programs, so a plan should stay below what is
  available, and whether 6 GiB is right there needs a machine to measure on.
- *A computer with little memory free.* Windows' limit does not fall when programs use ordinary memory, so locking 14 GiB can
  push them to the page file. The trial did the same. Whether a plan should also stay within the free memory is a choice about
  the person's computer, not a measurement.

---

## 4. Pricing Without A Bound Context

The planner must price a graph for devices it has not bound to, and for more than one candidate device.
Before phase 1 pricing read the bound context in two ways:

- **Allocation granularity**: `allocationGranularity( this->getDeviceId() )` at every report and
  prediction site added by `MemoryFootprint.md` Phase 6 step 3 (about 30 files; for example
  `Rope.ixx:284`, `MixtureOfExperts.ixx:302`).
- **Free memory**: `readFreeDeviceBytes( this->getDeviceId() )` in each transformer's
  `getRequiredMemory`, `prefillChunkingFor` and `resolvePrefillChunkSize`.

**The rule: `getRequiredMemory` reads nothing from the bound context.** Granularity arrives in the
`BuildContext` it is given, and free memory is never read below the planner. That makes pricing a pure
function of configuration and `BuildContext`, which is what `MemoryFootprint.md` 4.1 already claims
("it receives exactly what `build()` receives").

Two consequences worth having:

- **One graph prices every candidate device.** The planner constructs a graph once and evaluates many
  `BuildContext`s against it.
- **A deployment can be priced for hardware that is not present**, which is `MemoryFootprint.md`'s
  original goal and is not true today, since a price needs a context on a real device.

The chunk rungs are a family trait, `kPrefillChunkRungs` on each transformer, walked by one function,
`choosePrefillChunk` (`Deployment/Planning/PrefillChunkRule.ixx`), which the planner calls; no transformer chooses its
own chunk (Phase 2). It prices the shortest rung first and returns the footprint with the chunk. No rung needs less
memory than the shortest, so a context that does not fit there fits nowhere, and an automatic search prices it once. A
family may decide its context length at a shorter chunk than its longest and take the longer one only where that context
leaves room: Qwen 4 does, at 1,024 of its 2,048 rows, since its longer chunk moves experts to host memory, the limit on
its context (`Dnn/Models/Qwen4/Qwen4-MoE.md`, *The 2,048-row chunk*).

---

## 5. The Objective

"Auto" hides decisions unless the order in which it trades one knob against another is stated. The
planner applies this order, strictly:

1. **Honour every value the caller fixed.** If they cannot all be met, there is no plan: the answer is a
   refusal naming the reason (sections 3.3 and 12.2).
2. **Fewest devices.** A model on one card beats the same model split: no crossings, and no second card
   (possibly the display) carrying part of it. Devices are only added when no single allowed device can
   hold an acceptable deployment.
3. **The plan of most merit.** Every plan that fits is compared whole, by these in order; the first that differs decides:

   1. It reaches 65,536 tokens, the depth agentic work is measured at (`kAgenticContextLength`).
   2. The longer prefill chunk, up to 1,024 rows. Short of 65,536 tokens it does not count here: the model has too little context to give any of it for speed.
   3. The longer context.
   4. The longer prefill chunk: past 1,024 rows for a family that has one, and any at all short of 65,536 tokens.
   5. The draft model in use.
   6. More experts on the device.
   7. The uncompressed KV cache.
   8. The larger image it can read (2.2; *not built*), and then a vision tower's weights on the device (`PlanMerit::image_weights_on_device`).

   Every plan compared reads an image of the normal size, where the model accepts images and the request does not ask for text alone (2.2; *not built*).

4. **Otherwise, no plan**, with the reason.

**What a master needs at least** (*decided* 2026-12-28): 65,536 tokens of context, 45 tokens a second, and to read an image of the normal size. The planner holds the first and the third. It does not
predict a rate, so the second is measured, for each model on each device.

*Decided 2026-12-28, but for one place in it:* **the order is one, `PlanMerit`, and nothing is chosen outside it.** The search over context lengths, the ranking of devices, and
the choice of cache and draft model (12.11) all compare by it. Two properties follow. A plan that fits a device also fits one with more memory, so the best
of them is never worse there. And a part that is chosen can be explained by the first line that differs.

Before that the cache was chosen first, then the draft model, each by a rule of its own, and more memory could plan less: Gemma 4 26B-A4B fell from a 1,024-row chunk
to 64 rows, and from 92,160 tokens to 66,560, and Qwen 4 moved up to 26 experts a layer to host memory (*planned*).

- **The uncompressed cache is last** because it gives the least. The FP8 cache is within 0.01 nats a token of it on Llama and Gemma 4, no recall, tool call or instruction measured on Qwen 4 tells the two
  apart, it decodes no slower, and it reads a prompt up to about 4% slower at the same chunk (`../Dnn/Quantization/Quantization.md` part III, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 9).
  So the uncompressed cache is taken where it costs nothing.
- ***Open:* context before experts.** On a small device it buys context with speed: with 8,024 MiB free Qwen 4 is planned at 262,144 tokens with 8 of its 256 experts a layer
  on the device. The order stands as it was until the rate at several splits is measured with a long conversation loaded.
- **1,024 rows** is where Gemma's, Llama's and Qwen 3.8's chunks end, and the chunk Qwen 4's context was decided at already. It is not derived from a rate.

**The shortest context planned unasked is 16,384 tokens** (`Request::kShortestAutomaticContext`, *provisional* 2026-12-28). Where that does not fit there is no plan, and the
refusal says what it needs and what is free. It is what a conversation with tools needs to go on, from what Mila's own conversations hold and not from any card:

- a standing prompt with its tools, 6,269 tokens before a word is said, the longest measured (`../Apps/Assistant/AssistantMasterSession.md`);
- a reply or a summary written whole, up to 4,581 tokens measured (`../Agents/Compaction.md` 8);
- which leaves about 5,500 of 16,384 for what is said and what tools return (*arithmetic*). At 8,192 the first two alone do not fit.

**It is the library's fallback, for a caller that says nothing, and not what an agent needs.** An application that knows what its model is for names its own floor
(`Request::withAutomaticContextLength`). Mila Assistant, whose master and agents work with tools over long conversations, and MIS, which serves agent harnesses, both name
65,536 (*decided* 2026-12-28): a model that cannot hold that is refused with what it needs and what is free, never loaded short. Chat, and a program that names no floor, take the fallback.

A shorter context is still planned for whoever fixes one, or names a lower floor in the request. A model trained for less is planned at all it has. The planner took any context from
1,024 tokens before, and short of 65,536 preferred a full chunk to all of it: Gemma 4 26B-A4B went from 65,536 tokens with 14,752 MiB free to 2,048 just below that.

**What context before the chunk costs, short of 65,536** (*measured* 2026-12-28, RTX 5060 Ti, FP8 cache, one run each, the first token of a 9,000-token prompt nothing of which was cached):
Qwen 3.8 27B FP4 24.9 s at 53,248 tokens and a chunk of 64, against 5.9 s at 36,864 and 1,024; Gemma 4 26B-A4B 4.1 s at 51,200 and 128, against 1.7 s at 75,776 and 1,024 with
560 MiB more. Later turns read only what is new, so the wait is mostly the first one's.

**Context counts only as far as the model holds it.** *Decided 2026-12-28; not built, and due before 0.21 ships.* A plan's context counts, in lines 1 and 3, only up to the model's
**measured depth**. Tokens past it count for nothing, so the memory they would take goes to the lines after: the draft model, the experts, the uncompressed cache.

- **The measured depth** is the longest length at which recall is at least 90% at every planted depth, with the KV cache the plan would run with (`../Tools/ContextProfile.md`
  section 9). So one model may have two, and the cache with the deeper one can be the better plan.
- **It is a fact kept with the model**, never with a device.
- **A model not measured stops at 65,536 tokens** in an automatic plan. So does one that passed at every length it was measured at, none of them that long.
- **A person can still ask for more**, by fixing the context or naming a ceiling.
- The family's own ceiling, Qwen 4's 262,144, goes when this is built.

What is measured today, and what an automatic plan would then stop at:

| Model | Cache | Weakest cell, by length | Measured depth | Planned today, at most |
|---|---|---|---|---|
| Qwen 4 35B-A3B Q4_0 | FP8 | 89 of 96 at 229,376; 84 at 262,144 | 229,376 | 262,144 |
| the same | uncompressed | 91 at 131,072; 86 at 229,376 | 131,072 | 262,144 |
| Gemma 4 26B-A4B Q4_0 | FP8 | 89 at 98,304; 78 at 131,072 | 98,304 | 262,144 |
| Gemma 4 12B Q4_0 | uncompressed | 92 at 131,072, the longest asked | 131,072 | 262,144 |
| Gemma 4 12B FP4 | uncompressed | 94 at 65,536; 84 at 131,072 | 65,536 | 262,144 |
| Gemma 4 12B, either | FP8 | not measured | 65,536 by the rule | 262,144 |
| Qwen 3.8 27B `cb2-3` | uncompressed | 94 at 74,752, the longest that fitted | 74,752 | 165,888 with FP8 |
| Llama 3.2 3B, Llama 3.1 8B | either | not measured | 65,536 by the rule | 131,072 |

Candidate context lengths are 1,024 apart, and the search stops once the weights alone exceed the budget.

The budget on each device is its free memory at the reading, less the requested headroom. A caller who
wants a different trade fixes that knob. Where a device's memory is the machine's, as on a Mac, this objective and
this budget are in question: 12.10, a direction, not decided.

**Memory a plan has left may buy prefill speed, and never costs context or chunk** (decided 2026-11-10;
built at `0.21.0-dev+133`). Once the rules above have fixed the context and the chunk, a second rule of
the chunk's kind picks the prefill score rows (`choosePrefillScoreRows`,
`Deployment/Planning/PrefillScoreRowsRule.ixx`): the largest rung of 1024 down to 32, no larger than the
chunk, that the same budget holds with as much again left over, or none: a block that took the last of a
Mac's memory did not run (`Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md` fact 14), and until what that run needs is
priced a block must fit twice. A network says whether any of its layers
wants a block (`wantsPrefillScoreRows`), and one that wants none is given none. The planner runs the rule
once, for the plan it returns, so no plan's context or chunk changes; a request that fixes its context is
given a block from what that context leaves, as it is given its chunk. The plan records the rows
(`Deployment::Plan::prefillScoreRows`) and its build context carries them
(`BuildContext::getPrefillScoreRows`), so a load builds what was priced. Its first use is Gemma's global
layers on Metal. Design and evidence: `Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md` sections 7 and 8.

---

## 6. The Plan Record

Two concepts, two words. A **limit** is on a plan: for each resolved value, what stopped it being larger.
A **reason** is on a refusal: why there is no plan. Both are enumerated values, not text. With the readings
and the footprints, that is enough for any application to explain the outcome in its own voice. The library
never phrases it.

| Enum | Value | Meaning |
|---|---|---|
| `ContextLimit` (`plan.contextLimitedBy()`) | `FixedByCaller` | the request fixed it |
| | `TrainedMaximum` | the model's trained maximum, or the request's ceiling, or the family's own where the request names none (Qwen 4, 262,144 of 1,048,576) |
| | `FullPrefillChunk` | a longer context would reduce the chunk (section 5) |
| | `DeviceMemory` | a longer context fits at no chunk |
| | `HostMemory` | a longer context leaves more in host memory than can be pinned (section 3.7) |
| `PrefillChunkLimit` (`plan.prefillChunkLimitedBy()`) | `LargestTheContextPermits` | memory did not reduce it |
| | `DeviceMemory` | a larger rung does not fit |
| `Deployment::Refusal::Reason` | `NoAllowedDeviceFits` | every allowed device was planned and none holds the request |
| | `AllowedDeviceAbsent` | a device the request named is not present; nothing is planned |
| | `NoDeviceToPlanOn` | the request named none and the build sees no device the model runs on |
| `DeviceShortfall::Reason` | `WeightsExceedDevice` | the weights alone exceed the device |
| | `FixedContextDoesNotFit` | the context the request fixed fits at no chunk |
| | `NothingAboveTheFloorFits` | no automatic context at or above the floor fits, the request's or the shortest planned unasked (section 5) |
| | `DeviceDoesNotReportMemory` | an automatic context has no memory reading to be chosen against; where the device could not be read at all, `reading().unreadable_reason` says why, in the words of what failed |
| | `HostMemoryDoesNotFit` | what the deployment and its load would pin exceeds what can be pinned (section 3.7): `hostBytesNeeded()` against `hostBytesAvailable()`, what is left now, or all the system allows where the request is against the whole device (`withWholeDeviceMemory`) |

A plan never carries "even the smallest chunk does not fit", which Phase 2's `fits_available_memory == false`
expresses: under section 12.2 that deployment is a refusal. Phase 5 adds limits for devices and placement
(for example, split because no single device fits). The planner learns each limit as it scans: the scan stops
at the trained maximum, at the step that would reduce the chunk, or at the step that does not fit, and the
chunk's limit is `choosePrefillChunk`'s `isMemoryConstrained()`.

The chunk is not a request knob: the planner always chooses it. A caller building a transformer directly
fixes it with `BuildContext::withPrefillSize`.

This is not a diagnostic addition to `Lib/Src`. It is the answer to the question every application already
asks and currently answers for itself.

---

## 7. The Load Executes The Plan

- **Check.** `load( path, plan )` first compares the package's facts with the ones the plan was
  priced for, and refuses a mismatch naming both. There is no feasibility to check: a plan exists only
  when it can be loaded (section 3.3). It never substitutes a value of its own: no fallback chunk, no
  default device.
- **Execute.** It dispatches on the plan's weight format, constructs with the plan's `DevicePlacement`,
  builds with the plan's `BuildContext` (context length and resolved chunk), loads, and keeps the plan.
- **`load( path, request )`** is `planDeployment`, then the same check and execute on `best()`. A refusal
  is thrown as Mila's own exception, carrying the reason and naming the numbers.
- **A fully fixed request is not a second path.** Every knob set explicitly, including a single device, is
  still planned and checked; the planner's job reduces to pricing it. `load( path, config,
  device )` becomes exactly that request.
- **The build uses the chunk it is given.** `resolvePrefillChunkSize` is deleted from `onBuilding`; a
  `BuildContext` without a resolved chunk is a programming error, not an invitation to decide.
- If free memory fell between planning and loading, the load fails cleanly on allocation
  (`0.20.0-rc.1+11`). It does not re-plan.

The anti-pattern this section rules out is already in the tree at a smaller scale: when cuBLASLt's
heuristic returns no algorithm, `CublasLtPlan.ixx:333-337` logs "will use default at execution" and
continues, deciding again at execution. Recorded in `Issues/Vnext.md`.

---

## 8. Entry Points And Apps

- **Library.** `planDeployment( path, request )` per family, beside `load` and
  `getDeploymentFootprint`. The family comes from the package; a family-neutral entry point that reads
  it from the metadata is an open question (section 12).
- **Chat.** `"auto"` for `context_length` and the devices Chat may use both become fields of one request. An explicit
  value that does not fit is refused, naming the refusal's reason, no longer attempted with a warning
  (section 12.2); `--help` and `ChatConfiguration.md` §6 change with Phase 3. `resolveAutomaticContext`
  and the fit grading in `Chat.ModelCatalog.ixx` are replaced by reading the plans, and `/model list`
  renders plans made against the device's whole memory, so a resident model does not count against the others (8.1).
- **Python binding.** `from_store( name, context_length="auto", devices=... )`: the same request, every
  device allowed when `devices` is unset. The QuickStart samples and `getting-started.md` change with it.
- **MIS.** Its settings (`config.py`) take `auto` for context and the allowed devices, and pass them
  through the binding. MIS gains the automatic context it has never had.

**Nothing has to be called first** (decided 2026-12-27). `DeviceRegistry` finds the computer's devices when it is first asked
about one, so a program, C++ or Python, plans and loads with no call before it. `Mila::initialize` chooses where the log goes and
the seed of the random numbers, and nothing else; until it is called a log record is discarded. Before, `initialize` alone
found the devices, and a program without it was told that its GPU reports no memory. The registrars import the registry's
interface, so the registry reaches them from its implementation unit (`Registry/Implementation/DeviceRegistry.cpp`), the one kind
of module unit that can import them back. A device that cannot be read is refused with the reason, and one that is not there with the
devices that are (`DeviceReading::unreadable_reason`). The test suite's `main` does not call `initialize`, which keeps this true.

### 8.1 Installed models

**Decided 2026-10-12: an installed model is looked up, planned and loaded by its store name through one
library path, in `Mila::Deployment`.** Every app must give its user model access, so what a name means is the
library's answer, not each app's. Before this, Chat, the binding and MIS each mapped a record's `architecture` to a
family and its `variant` to a weight format, and the three copies disagreed about which variants load.

- **`InstalledModel`** looks a name up in the store (case-folded, as the store keys it) and returns the typed facts
  an app needs before it loads anything: the name as the store spells it, the family, the stored weight format,
  whether it is an instruct model, its licence and the attribution that licence requires, its weights and
  tokenizer paths, and whether every file it names is present. An unknown name is no value; a model whose files are
  missing is returned with that said, so the app that owns the message can tell its user how to repair it.
- **The weights are the authority.** The family and the stored format a load uses are read from the weights header,
  as every family's load already does; the record's `weight_quantization` is parsed (the inverse of
  `weightQuantizationName`) only to answer before the header is opened -- in a listing. `variant` is display text:
  nothing keys on it. It stays in the manifest and the record, because weights a user already has must keep
  installing (`ModelDistribution.md` *Compatibility*).
- **A request that names no weight format loads the package's own** (12.6, built here). A format the caller names
  is checked against the stored one by `requireStoredQuantizationMatches`, which is the only statement of the
  quantize-on-load rules.
- **A family-neutral `planDeployment( installed, request )`** dispatches on the family (12.4: added beside the
  per-family entry points, which stay). The load stays per family: every app that loads holds the family's own
  type -- Chat for Gemma's drafter and streaming, the binding for each family's protocol -- so a load returning
  the shared base would have no caller. An app switches on `InstalledModel::family()`, the library's enum, and
  passes the plan.
- **The tokenizer** is loaded through the same dispatch.
- **Capabilities and modalities** come from the manifest (`ModelDistribution.md` *Capabilities and modalities*),
  reported by `InstalledModel`, and each can be turned off: modalities and the drafter by the request (section
  2.1), thinking and tool calls by the generation settings.
- **FP32 is refused.** FP32 is GPT-2's precision; no instruct or agentic model is published at it, and an
  installed-model load is a BF16 instantiation. The load refuses it, at the first parameter whose type is not the
  instantiation's (`Component::loadParameterFromBlob`); the planner does not look at the type, so it would plan one.
- **A listing asks the planner** (12.5): a request may plan against the device's whole memory rather than its free
  memory, so a model already resident does not count against the others. `/model list`, `mila-store` and MIS all
  render that answer, and Chat's own context ladder is deleted.

What stays with each app: its own refusals of models it does not serve (Chat and MIS serve instruct models only),
its wording, and its own state, such as the model Chat last loaded.

**Measured quality in the plan** -- the reliable depth as the automatic context's ceiling, and models ranked for a
use case -- is proposed in `Deployment/ModelSelection.md` (round 1, not decided).

---

## 9. Traps

- **One reading per device, per plan.** A second reading anywhere below the planner reintroduces the
  disagreement this design exists to remove. Negative N1 (section 10) guards it.
- **Read after the graph exists.** Constructing a graph creates its execution context, which holds
  device memory, and the build reads free memory with that context alive. A reading taken before
  construction sees more than any build will find. Measured in Phase 1: moving Gemma's reading ahead
  of construction moved Chat's auto context on the RTX 4070 from 121856 to 122880, deterministically,
  with Gate A and G3 both still passing -- only G2 saw it. The planner reads after it constructs.
- **The display card.** Its free memory moves on its own. The plan is exact against its reading; the
  load can still fail if the desktop takes memory in between, and fails cleanly.
- **Search cost.** Contexts x chunk rungs x device sets x split points. Construction allocates nothing
  but creates execution contexts; the planner constructs one graph per candidate weight format and
  varies only `BuildContext` and placement.
- **Behaviour Chat users rely on.** Chat's `"auto"` is a published surface. Phase 3 must reproduce its
  choices exactly on the measured models before deleting it (G2).

---

## 10. Validation

All gates run in the maintainer's environment (`x64-profile`, both GPUs visible), and each is forced to
fail once. Bounds are written here before any run.

- **G1. Plan equals build, per device.** For every model and card in the matrix below, and every chunk
  rung the planner can pick: the plan's per-device `MemoryStats` equal what the built network reports,
  category by category (Gate A, from one reading). Gate B's residual bound per device is carried over
  from `MemoryFootprint.md` unchanged.
- **G2. Chat's choices are preserved.** Before Phase 3, record what Chat's `"auto"` picks (context
  length, chunk, `bounded_by_prefill`) for Gemma 4 12B FP4, Llama 3.1 8B FP4, Qwen 3.8 27B FP4 and cb2-3,
  on each card that holds them, pinned by UUID, with the free memory each run saw. After Phase 3, the
  planner given those readings picks the same values, and its context limit is `FullPrefillChunk`
  exactly where the table says "held back for a full chunk".
- **G3. Pricing does not read the bound context.** The same graph priced with two different granularities
  in `BuildContext` gives two different, individually correct predictions.
- **G4. A fixed request agrees with the planner.** For each plan G1 builds, a request fixing every knob to
  that plan's values yields an identical plan: same values and footprints, with each fixed value's limit
  `FixedByCaller`. A request fixing a context the planner refused yields the same refusal reason.
- **G5. Every ranked plan is a real plan.** For a model that fits one card, each entry of `rankedPlans()`
  loads and passes G1 on its own device set.
  **Recorded 2026-09-23 at `0.21.0-dev+3`** (`x64-claude-verify`, Release, both GPUs visible, card chosen
  with `--device`, `mila-chat -p --output-format json`, whose `context_measurement` carries these fields).
  Free memory is the scan's own reading; the planner is given it after Phase 3 and must pick the same row.

  | Model | Card (UUID) | Free bytes | Context | Chunk | Unconstrained chunk | Held back for a full chunk |
  |---|---|---|---|---|---|---|
  | gemma-4-12b-it-fp4 | 4070 `GPU-11770557` | 11645485056 | 121856 | 1024 | 1024 | yes |
  | llama-3.1-8b-instruct-fp4 | 4070 `GPU-11770557` | 11645485056 | 13312 | 512 | 512 | yes |
  | qwen3.8-27b-fp4 | 4070 `GPU-11770557` | -- | -- | -- | -- | -- |
  | qwen3.8-27b-cb2-3 | 4070 `GPU-11770557` | 11645485056 | 3072 | 1024 | 1024 | yes |
  | gemma-4-12b-it-fp4 | 5060 Ti `GPU-9a81c7d1` | 15908995072 | 131072 | 1024 | 1024 | no |
  | llama-3.1-8b-instruct-fp4 | 5060 Ti `GPU-9a81c7d1` | 15908995072 | 33792 | 512 | 512 | yes |
  | qwen3.8-27b-fp4 | 5060 Ti `GPU-9a81c7d1` | 15908995072 | 4096 | 1024 | 1024 | yes |
  | qwen3.8-27b-cb2-3 | 5060 Ti `GPU-9a81c7d1` | 15908995072 | 64512 | 1024 | 1024 | yes |

  The Llama rows describe the footprint of that time. Once Llama prefilled through flash
  (`ModelFamilyParity.md` 8.4, L4) its full-context score buffers left the footprint, and the same readings
  plan 19456 and 50176; once its blocks shared one activation slot set and its top rung rose to 1024 (the same
  pass), 38912 and 69632 at chunk 1024. Qwen's rows below 16384 moved for the same reason when its flash threshold went:
  qwen3.8-27b-fp4 on the 5060 Ti plans 10240, and qwen3.8-27b-cb2-3 on the 4070 plans 8192.
  When a block's weights became one allocation (`MemoryFootprint.md` 11.8.1, 2026-10-19) Qwen's rows rose
  again: FP4 on the 5060 Ti to 18432, cb2-3 to 19456 on the 4070 and 84992 on the 5060 Ti. Gemma's and
  Llama's did not move. `DeploymentPlanner.G2.Cuda.cpp` holds the new figures. On 2026-12-28 the rule itself moved three rows, each short of 65,536 tokens, where context now
  comes before the chunk (section 5): Llama on the 4070 to 41984 at chunk 512, FP4 on the 5060 Ti to 27648 and cb2-3 on the 4070 to 28672, both at chunk 64.

  Qwen FP4 on the 4070 has no plan: the scan found no fitting context, fell back to 4096, and Chat
  attempted the load anyway and failed on allocation (exit 5, weights 13.20 GB against 10.85 GB). After
  Phase 3 that row is a refusal with reason `WeightsExceedDevice`, not a failed load.

  **The free bytes above were read before the scan constructed a graph; the planner reads after
  (section 9).** Construction holds 4 MiB on both cards, the cuBLASLt workspace. Given the recorded
  reading unchanged, the planner puts Gemma on the 4070 at 122880, one step above the table: 122880 at a
  1024-row chunk needs 11644619776 bytes, 865 KB under the recorded reading and 3.2 MB over the reading
  less those 4 MiB. Chat's old scan budgeted against the first reading and chose chunks against the
  second, so the table reflects both. G2 therefore gives the planner the recorded reading less what
  construction measurably holds, and every row matches.

- **Negatives.** N1: the transformer re-reads free memory during build — G1 fails on the display card
  when free memory is changed between plan and build. N2: the context ranked over the prefill chunk — G2 fails. N3:
  granularity taken from the bound context — G3 fails. N4: a plan priced for Gemma 4 12B passed with
  Llama 3.1 8B's package — the load refuses before constructing anything. (An N5 for an infeasible plan
  passed to `load` was retired on 2026-09-23: under section 3.3 no such plan can exist.)

---

## 11. Phasing

**Phase 1 — pricing without a bound context.** Granularity through `BuildContext`; free-memory reads leave
`getRequiredMemory`. No behaviour change. *Exit:* Gate A exact on every existing footprint test; G3.
*Met at `0.21.0-dev+4`:* `BuildContext` carries granularity and free memory and a prediction without them
throws; each model entry point takes one reading after construction. G3 is
`GemmaRequiredMemoryCudaTests.PricesAtTheGranularityTheContextCarries`, forced to fail by N3 (one component
reading its own device) while every Gate A case still passed. G2 re-run: all eight rows identical.

**Phase 2 — the build executes a chunk it is given.** `BuildContext` carries the resolved chunk;
`resolvePrefillChunkSize` leaves `onBuilding`; the rung walk moves to one planner-owned function reading one
reading. *Exit:* G1 on the single-device matrix; N1. Re-run the open display-card footprint failure and
record whether it clears.
*Met at `0.21.0-dev+5`:* `BuildContext` carries the chunk and no longer carries free memory; an inference
context without a chunk is refused by both `getRequiredMemory` and `build`. The rung walk is `choosePrefillChunk`
(`Deployment/Planning/PrefillChunkRule.ixx`), called by `load` and `getDeploymentFootprint` against the one reading each takes
after construction. G1 is `PlanEqualsBuildCudaTests` (the four models, every rung whose predicted total fits the
free memory read) and `PrefillChunkRuleCudaTests.*_EveryRungBuildsWhatItPrices` (a synthetic geometry per family,
every rung): prediction equals build in every category on both cards. Qwen FP4 on the RTX 4070 has no rung, its
weights exceeding the card; rung 1024 is not a pick for Qwen FP4 at 8192 on the RTX 5060 Ti or cb2-3 at 4096 on
the RTX 4070. N1 is `PrefillChunkRuleCudaTests.*_TheBuildExecutesThePlannedChunk`: a plan made against a reading
that admits only rung 512, on a device with room for 1024. Forced once by reading free memory in Gemma's
`onBuilding` again: N1 failed with the build at the largest rung, and G1 failed at every rung below it, synthetic
and real. The display-card failure clears: `GemmaFootprintCudaTests.PredictedFitDecidesWhetherTheModelLoads`
(the successor of `GetRequiredMemory_BoundsActualConsumption`) and Llama's passed on the RTX 4070 with predicted
equal to reported. G2 re-run: all eight rows identical, free bytes included.

**Phase 3 — `planDeployment` on one device.** The request, the ranked plans with their limits, and the
refusal with its reason; Chat's `"auto"`
context and fit grading move into it and are deleted from Chat. *Exit:* G2 and N2; Chat piped sessions for
every family.
*Met at `0.21.0-dev+6`:* the types of section 3.3 are `Deployment/`, one per file, and the decision is
one function, `planOnDevice`, which every family's `planDeployment` calls after constructing its graph and
taking its one reading. `load( path, config, device )` is now the fully fixed request, so it refuses a context
that does not fit rather than attempting it. G2 is `DeploymentPlannerG2CudaTests` (all eight rows, both cards'
readings checked on either card, G4 on each) and the same eight through `mila-chat -p --output-format json`
on both cards: identical choices, free bytes 4 MiB lower than recorded (section 10), and the Qwen FP4 row on
the RTX 4070 a refusal naming its 13.20 GB of weights against 10.84 GB free, where Chat used to fail on
allocation. `DeploymentPlannerCudaTests.*_AgreesWithTheObjectiveAtEveryBudget` holds the planner against an
oracle that prices every candidate, at every budget where the answer can change. N2 forced once by taking the
first memory fit: every G2 model and both oracle tests failed -- Llama on the RTX 4070 went to 30720 at a
128-row chunk instead of 13312 at 512. N4 is `DeploymentLoadCudaTests.APlanIsRefusedForAPackageItWasNotPricedFor`.
Chat piped sessions: Gemma, Llama, Qwen FP4 and cb2-3 answered under `auto`, Gemma at a fixed 8192, and a fixed
131072 for Llama was refused before allocating. Suite: 2010 pass on the RTX 4070, 2012 on the RTX 5060 Ti.
The `/model list` column still priced capacity then; it has read the planner's answer since 8.1 was built.

**Phase 4 — the binding and MIS.** `context_length="auto"` for Python and MIS; samples and documents
updated. *Exit:* a QuickStart Python session and an MIS request each run with `auto`.
*Met at `0.21.0-dev+7`:* every session's `load` and `from_store` sends a `Deployment::Request`, `context_length`
defaulting to `"auto"`, and reports the resolved length as `context_length`; a refusal reaches Python as a
`RuntimeError` in the binding's words. MIS's `MILA_CONTEXT_LENGTH` defaults to `auto` (the committed `.env` too),
and its prompt bound and both `/v1/models` cards read the length the load resolved. On the RTX 4070: the Python
QuickStart and the C++ QuickStart (built against this tree) both loaded Gemma 4 12B FP4 at 121856, the G2 row,
and answered; MIS started at 121856 and served a chat completion; Llama 3.1 8B at a fixed 131072 and Qwen 3.8 27B
FP4 were refused before allocating. A second load in one process chooses one step lower (120832) and every load
after that the same, a one-time cost of the process's first load rather than a leak. MIS suite: 65 pass.

**Phase 5 — devices.** The allowed devices and placement: `LayerSplit.md` Phases 4 and 5 land here as a
new dimension of the planner, not beside it. *The allowed devices are built (12.8); placement is not.*

---

## 12. Open Decisions

1. **Does the planner ever choose the weight format? DECIDED 2026-09-23: no, for this spec's
   phases** — the caller fixes it; a format that fits nowhere is a refusal. For a BF16 package, FP8 against
   FP4 is a quality trade, not only a memory one.

   **Direction beyond these phases:** a caller names only the base model — "Gemma 4
   12B" — and Mila chooses among that model's published pre-quantized packages in the store, then plans the
   deployment on the user's hardware. That makes the package itself a plannable knob, chosen by the same
   objective with the variants' footprints as candidates, and it needs a statement of how a quality
   difference between variants is ranked against memory. Not designed here; it builds on Phase 3 and on
   `ModelDistribution.md`'s store.
2. **A fixed value that does not fit. DECIDED 2026-09-16: refused.** There is no plan; the planner returns
   a refusal and `load( path, request )` throws it, whichever depth the caller used (sections 3.3 and 7).
   This changed a published Chat behaviour: an explicit `context_length` was honoured with a warning in v0.20, and is
   refused since phase 3, naming the reason.
6. **The library's default request. DECIDED 2026-09-16:** every plannable knob `auto`, weight format the
   package's own, headroom zero. Apps may pin any of it — Chat's device default is `LayerSplit.md` 12.3.
   The package's own weight format was not built until `0.21.0-dev+61` (section 8.1): until then the request
   defaulted to reference weights, so every caller restated the stored format.
7. **Names and the result shape. DECIDED 2026-09-23**, as the shape to start from and expected to
   move once real callers use it: `planDeployment` returns `std::expected<Deployment::Plans, Deployment::Refusal>`
   (section 3.3). Replaced: an always-returned plan marked `feasible` (it let `load` be handed a plan it
   cannot run, and "feasible" overpromises on a display card), `alternatives` on the plan (a loaded model
   would carry plans it is not running; "alternatives" also left unsaid whether the choice was among them)
   -- now `rankedPlans()` on the result, best included -- and `bindingConstraint`, split into a limit per
   value (`contextLimitedBy`, `prefillChunkLimitedBy`) and a refusal's `reason` (section 6).
   `availablePlans` was declined: "available" already names free device memory throughout Mila.
3. **Headroom defaults. DECIDED 2026-09-23: zero in the library; the applications choose.** The
   alternative was Chat, MIS and the binding sharing one non-zero default. Chat removed its own stacked margins in `MemoryFootprint.md` Phase 6 step 4 because the
   prediction already counts what Mila allocates.
4. **A family-neutral `planDeployment`. DECIDED 2026-09-23: one per family, for now.** Chat's
   catalog already dispatches on family, and so does the binding. A family-neutral entry point reading the
   family from the package can be added later beside the per-family ones without changing them.
   **Added 2026-10-12, section 8.1:** every app loading by store name re-derived the family switch, and
   the copies drifted.
5. **Planning for hardware that is not present.** Section 4 makes it possible. Whether the request can
   carry described devices instead of readings is a later decision. **Partly decided 2026-10-12 (section 8.1):**
   a request may plan against a present device's whole memory instead of its free memory, which is what a model
   listing needs. Hardware that is not present stays open, and so does `DeviceReading`'s name.
8. **The planner chooses within what the user allows. DECIDED 2026-11-07.** The request carries the
   devices the planner may use -- one device (`cuda:0`), every device of a type (`cuda`), or several --
   as a set with no order, and every device the build sees when it names none. The planner chooses devices,
   order and placement within it; a caller who wants a particular placement fixes it (`LayerSplit.md` 6.1
   and 12.2). The user sets the allowed devices up once in an application's settings, which pass them on
   each request; the library stores nothing. A refusal names what the allowed devices could not hold, and
   which present devices were not allowed, so "nothing fits on what you allowed" is never reported as
   "nothing fits on this machine". Open: whether a device can be excluded rather than listed (a display
   card).

   **Built at `0.21.0-dev+127`** as `AllowedDevices` on the request (`withAllowedDevices`, `AllowedDevices::parse`
   for the text forms) and `planOnAllowedDevices`, which every family's `planDeployment` calls. Each allowed device
   is planned alone; plans rank by section 5's order across devices, and equal ones keep device
   order, the order a request with no device chose before, since nothing ranks by speed yet (12.9). A request that
   names a device of another type than the model's is malformed until the handle chooses the type (`ModelHandle.md`
   10.7). With no device set, Chat, Mila Assistant's session and the Python binding allow every GPU of the build's type
   (`LayerSplit.md` 12.3, since `0.21.0-dev+150`); their settings forms (`LayerSplit.md` 8) follow the
   handle.

   **A device is named two ways, and a stored setting by the one that does not move. *Decided 2026-11-07
  .*** `DeviceId` stays a type and an index, a position in the running process. Each `Device` also
   carries a **stable identity** -- CUDA's 16-byte UUID (`cudaDeviceProp::uuid`), ROCm's equivalent when it
   exists, and on Metal the one GPU -- and the hardware's **name**. The allowed devices take either form: `cuda:0`,
   meaning index 0 in this run, or the stable identity. A CUDA index moves with `CUDA_VISIBLE_DEVICES`, differs
   from nvidia-smi's order, and cannot tell two cards of one model apart, so an application saving a choice made
   in its own interface saves the stable identity, and one a person typed keeps what they typed. A stored identity
   that is not present is refused, naming it and the devices that are; it never falls back to another card.
9. **The planner knows each device's speed, and does not rank by it yet. *Decided 2026-11-07.*** Each
   `Device` reports its performance facts raw -- on CUDA its multiprocessors, clock, memory and bus width, and
   memory bandwidth where the runtime reports it; on Metal what Metal reports -- and `DeviceReading` carries them
   beside free memory, so a plan records them. Section 5's objective is unchanged. A rule that orders devices by
   speed is measured before it is written (`LayerSplit.md` 12.2, `Direction.md` 6.6); the score
   `getBestDeviceId` computed was never measured, and it is deleted with `getBestDevice` and `findCudaDevice`.
10. **How the machine's memory is shared. *Direction 2026-11-12; not decided, not built.*** Section 5's
    objective was written for a card that is the model's, where memory a plan leaves unused is wasted. On a Mac the
    GPU's memory is the machine's (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, W1 to W5): what a plan holds is wired whenever it is
    used, taken from the user's other work, and the figure the planner reads, `recommendedMaxWorkingSetSize` less
    what Mila holds, is a limit and not what is free. Gemma 4 12B at an automatic context on a 16 GB Mac plans 262,144
    and 12.8 GB, and its first prompt waits 1 to 8 s while macOS compresses and swaps (`Issues/Vnext.md`).

    - **The planner makes the decision**. An application states how the machine is used, as an input of the
      request, and holds no budget of its own: **desktop**, the machine is the user's and shared with their work
      (Chat, Mila Assistant), or **dedicated**, the machine is the model's (MIS by default). The names are not decided.
      The input is every backend's: a CUDA card that drives the display is shared in the same sense.
    - **Desktop, proposed.** The budget is the memory macOS can hand over without writing anything (free, speculative,
      purgeable, perhaps clean file cache), less Mila's own memory outside the GPU (the process; in Mila Assistant the
      window and the session), less a headroom for the user's work. The objective is what the use needs, not the most
      that fits: a context floor in the request, the agentic bar's 64K being the candidate for Mila Assistant's agent and
      Chat's floor open. *Since 2026-11-30* Mila Assistant asks for that floor on CUDA too, for each cache in turn, and
      loads a model neither reaches at the most that fits (`Apps/Assistant/AssistantOnboarding.md` 4.4, *the floor*): unasked,
      a full chunk was put first and Qwen 3.8 `fp4-cb3` planned at 32,768 on the 16 GB card where the floor gives 79,872. Without a cache that grows, every position planned is wired for as long as the model is used.
      When the floor does not fit, trades in an order still to be set (proposed: the drafter off, then a smaller chunk,
      then a refusal that names the memory); the weight format stays the caller's (decision 1). Between turns the
      memory is held as *Holding memory* below decides, only once the budget is one the machine can give.
    - **The headroom is a policy**, a default chosen by decision that measurement informs and cannot settle. A
      desktop budget in the library reopens decision 3 (headroom zero in the library, the applications choose).
    - **Dedicated, proposed.** The recommended working set less what Mila holds, section 5's objective unchanged, its
      memory locked and requested while the model is loaded (*Holding memory* below). Mila changes no system setting;
      the collector's switch and the wired limit are the owner's.
    - **Probe B answered (2026-11-12):** on the M1 Pro with macOS 27.2.1, renewing every 1000 ms keeps 8.7 GB wired
      through 120 s of idle and through another process filling 5 GiB, at 0.02 to 0.04 ms a renewal; unrenewed, the same
      pressure cost the next use 2.2 to 3.0 s (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, W3a). It also answers probe C for this size:
      the collector does not unwire a renewed set under pressure.
    - **Holding memory, decided (2026-11-12 and 2026-11-13).** Desktop cooperates, dedicated is greedy, and the
      evidence is `Dnn/Compute/Devices/Metal/MetalBackend.md` 5, W3a to W3d.
      - **Desktop, active:** Mila locks its memory (`mlock`) and makes no residency request. Another application's GPU
        work still runs beside it, Mila's pages cannot be compressed or paged out, and a prompt after idle pays about
        0.1 s for the GPU's own setup (W3d). A prompt under way when the user switches away completes.
      - **Desktop, background:** Mila holds nothing; the lock is released. Coming back, Mila restores its memory by
        the fastest path measured (W3b: eight threads read every page, about 1 s for 7.5 GiB when compressed), within
        the second or few allowed.
      - **What releases the lock:** the application leaving the foreground, the screens sleeping, the user's session
        going inactive, the Mac going to sleep, and a backstop after the last use: **30 minutes in Mila Assistant, 5
        minutes in Chat.** macOS tells the application (AppKit `NSApplicationDidBecomeActiveNotification`,
        `...DidResignActiveNotification`, `NSWorkspaceScreensDidSleepNotification`,
        `NSWorkspaceSessionDidResignActiveNotification`, `NSWorkspaceWillSleepNotification`; Electron's
        `did-become-active` and `did-resign-active`), and the library takes active or background as an input,
        watching nothing itself. A program in a terminal is not the active application, its terminal is, so Chat has
        the backstop alone. The backstop guards the user's other work, not the GPU: releasing costs Mila 0.1 s, or 2
        to 6 s if macOS compressed its memory meanwhile (W3c).
      - **Dedicated:** the lock with the request renewed every second, for as long as the model is loaded. Every
        prompt starts in about 5 ms, and another application's GPU work beside it fails (W3d): the machine is the
        model's.
      - **Built at `0.21.0-dev+138`.** The hold is a state over the memory Mila already has, `MemoryHold` (`None`,
        `Locked`, `LockedAndRequested`), set through `Device::setMemoryHold` or `ModelHandle::setMemoryHold` and
        changed while running, not a memory resource of its own: the device's allocation map holds every buffer Mila
        has, so the hold is an operation over it (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, *Binding by pointer*, W2). Locking
        7.47 GiB takes 0.25 s and releasing it 0.12 s (W3d). The applications own the timers: Chat locks for a turn
        and after a load, and lets go five minutes after; Mila Assistant's window sends `app.active` and
        `app.background` (`MilaAssistant.md` 4.2.1), and the session locks while active and lets go in the background
        or thirty minutes after the last turn. MIS sets nothing yet: the Python binding has no Metal path, and on CUDA
        every hold is the same. It takes `LockedAndRequested` from its load once it runs on a Mac.
      - **In both modes** Mila does not stop on the GPU's out-of-memory error (`DeviceOutOfMemoryError`): the turn
        ends, the conversation is as it was before it, the model forgets its cached prompt and stays loaded, and the
        person can send the message again. The planner subtracts what the GPU driver holds for other applications
        (`MetalDevice::getMemoryInfo`, W3d). What a desktop budget reads of free memory is still probe A's.
      - LM Studio's window, at its defaults, locks its weights for as long as the model is loaded and lets the rest go
        about four minutes after use (W3c); the decision does not follow it.
    - **The consequence to face first** (*arithmetic*): Gemma 4 12B held 8.8 GB wired at 8192 (`Dnn/Quantization/KvCache/KvCacheGrowth.md`
      M1), 64K adds about 0.9 GiB of global cache, about 9.7 GB in all, and the development Mac idles with about 8 GB
      free and speculative (W5). Desktop may not reach the agentic floor there. Whether the planner then refuses,
      offers less, or says so is decided before the probes, since it shapes what probe A must answer.
    - **Probes**, outside the tree, on the Mac, each tied to the decision it settles: **A**, which reading of free
      memory predicts no compression with the user's usual applications open (the budget); **B**, whether renewing
      the request keeps buffers of a model's size wired on the M1 Pro and macOS 27.2.1, and what renewing costs (keeping
      memory wired); **C**, whether the collector also unwires under pressure while the GPU is busy, dropped unless a
      decision needs it. About 30 to 45 minutes of machine time (estimate, not timed).
    - **Folded in:** the first prompt that fails at 98.5% of the working set (`Issues/Vnext.md`), the prefill
      score rows rule's margin of a block that fits twice (section 5), and `getMemoryInfo`'s entry.
    - **Before it:** the weights' load, which held the weights twice, read past the file cache since `0.21.0-dev+137`
      (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, *Weights*), so that a reading taken after a load is not the file cache's copy. A
      cache that grows (`Dnn/Quantization/KvCache/KvCacheGrowth.md`) is parked behind both.
11. **Which KV cache a model runs with when nobody names one. *Decided 2026-12-23*** for both apps, and 2026-12-27 for the
    Python binding and the inference server; by the one order of section 5 since 2026-12-28. The planner prices the format a request names and never picks one;
    `Mila::Deployment::chooseDeployment` sits above it, on `ModelHandle::planFor`, and returns the request, the plan it chose and an account for a log.
    - **The rule.** The model is planned with each cache, with its draft model and without, all against one reading of the device, and the plan of most merit is taken.
      It is planned once where the first of them, uncompressed with the draft model, has all the context and chunk there is and no experts to place.
    - **The context.** Reaching 65,536 tokens comes first in the order, so nothing asks for it separately, and a model that cannot is compared the same way.
      A fixed context is planned as fixed, with the FP8 cache where it fits with no other.
    - **An explicit setting wins.** `kv_cache` is `auto` unless set, in Chat (`ChatConfiguration.md` 6), in every load of the
      Python binding, and in the inference server (`MILA_KV_CACHE`). A loaded session's `kv_cache` says which it runs with.
    - **What it changes in Chat** (*measured* 2026-12-23, automatic context, each installed model loaded with the old default
      and with the rule). On the 5060 Ti: Gemma 4 26B-A4B 37,888 to 75,776, Qwen 3.8 `fp4-cb3` 32,768 to 79,872, both on FP8;
      Qwen 4 keeps 262,144 and gains the 4,096-row chunk. On the 4070 Qwen 4 goes from 47,104 to 98,304. Gemma 4 12B, Qwen 3.8
      `cb2-3` and `fp4` are as they were on both. The Llama packages installed here predate the template record and do not open.
    - **What the one order changed** (*planned* 2026-12-28, text alone, on each card as it was then: 15,166 MiB free on the 5060 Ti, 11,100 on the 4070; every other model that is planned
      there is unchanged):

      | Card | Model | Before | After |
      |---|---|---|---|
      | 5060 Ti | Qwen 3.8 27B `fp4-cb3` | 79,872, chunk 64, FP8 | 71,680, chunk 512, FP8 |
      | 5060 Ti | Qwen 3.8 27B `cb2-3` | 84,992, chunk 1,024, uncompressed | 165,888, chunk 1,024, FP8 |
      | 5060 Ti | Qwen 3.8 27B FP4 | left to its load, uncompressed | 53,248, chunk 64, FP8 |
      | 5060 Ti | Llama 3.2 3B BF16 | 73,728, chunk 1,024, uncompressed | 131,072, chunk 1,024, FP8 |
      | 4070 | Gemma 4 12B Q4_0 | 219,136, uncompressed, no draft model | 262,144, FP8, draft model |
      | 4070 | Gemma 4 12B FP4 | 237,568, uncompressed | 262,144, FP8 |
      | 4070 | Qwen 4 35B-A3B Q4_0 | 75,776, uncompressed, 58 experts a layer | 147,456, FP8, 58 |
      | 4070 | Qwen 3.8 27B `cb2-3` | left to its load, uncompressed | 55,296, chunk 128, FP8 |
12. **A device has one owner. *Decided 2026-12-26; not built.*** Today a second program plans on whatever memory the first
    has left. Between programs this decides who has a device; inside one, its own policy decides who runs on it
    (`Agents/Scheduler.md` 2).
    - **First come, first served.** The first program to claim a device owns it. It claims only what its deployment needs, so
      the fewest devices (section 5, rule 2), and gives each back when that deployment ends.
    - **Exclusive, unless the owner shares it.** Only the owner can open its device to others; a program that arrives later
      cannot ask its way in.
    - **A program that comes second is refused at once, and told who the owner is.** It never waits for the device.
    - **When Mila chose the device and another program's claim changed the choice, it says so:** which device, whose claim, and
      the context that resulted. A program that named its device gets that one or a refusal, so there is nothing to say. The
      library gives the facts and each app its words (section 6): the inference server names the device and the context, and
      Mila Assistant speaks only of a difference the person would notice.
    - *Current thinking:* an owned device is used whole, since spare memory holds more of Qwen 4's experts. On a shared one each
      program names the memory it takes. Nothing orders the work of two programs, so where response time matters, one program
      holds both models. Mila Assistant keeps its device until it is closed.
    - *Current thinking:* **a claim ends with its program, a crash included.** So the claim is a lock that the system drops when a
      process ends, and never a record someone has to clear. `Distribution.TransferLock` is that lock already, on Windows,
      macOS and Linux, for one download at a time: a claim is one for each device, in Mila's folder, named by the device's own
      identifier. No other program can open the locked file on Windows, so the owner's name goes in a second file beside it.
    - **What it does not cover.** Programs that are not Mila's take memory as they like. Pinned host memory belongs to no device:
      Qwen 4 pins 10.6 GB of the 15.8 the development machine allows (`Dnn/Models/Qwen4/Qwen4-MoE.md` 8), so it does not fit twice there
      even on two cards. Windows and WSL, or a container, would each see only their own locks.
    - *Proposed* (section 3.7): a load claims, listing and planning do not, and the claim comes before the reading.
    - *Open:* how a developer opens a device for sharing; and that on a machine with one device, Chat and Mila Assistant can no
      longer each hold a model, even two that would fit.

---

## 13. Non-Goals

- Re-planning during generation. Planning again on an event, such as the person arriving or an agent starting, is a
  direction (`Direction/DynamicDeployment.md` 4.3).
- Kernel or throughput autotuning. The plan decides memory-bound values; it does not benchmark.
- Training deployments.
- Two models sharing a device in one process. Chat releases a model before loading the next. `Direction.md` 6.5 reverses
  this when it is scheduled. A master and its agents on a card each (`Direction/DynamicDeployment.md` 14.2) are two models
  in one process, though neither shares its card.

---

## 14. Relationship To Other Specs

- `MemoryFootprint.md` — the pricing contract. Section 11's chunk rule moves here in Phase 2; section 4.1's
  claim that pricing receives exactly what the build receives becomes true in Phase 1.
- `ChatConfiguration.md` §6 — Chat's `"auto"` context, which moves here in Phase 3.
- `LayerSplit.md` — devices and placement, the planner's device dimension (Phase 5).
- `Quantization.md` — quantize-on-load, which makes weight format selectable for BF16 packages.
