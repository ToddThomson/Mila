# Gemma 4 26B-A4B with Experts in Host Memory

*Status: **decided** (2026-12-29): the planner's rule, context before experts (section 3), the shared code (section 4) and the order of work (section 7).
Section 5 decides whether a 12 GB card stays in (2026-12-28); its recording is made, its reading time not. The library's part is not built, and the 26B-A4B still runs only whole. The work is `BACKLOG.md`'s
"Gemma 4 26B-A4B runs only where a card holds all of it". Every
figure is marked measured, replayed (a recording run through a rule, no model running) or arithmetic.*

## 1. The need

The 26B-A4B needs a card that holds all of it. On a 16 GB card that leaves 83,968 tokens of context and no room for its draft
model, and on a 12 GB card the model does not load. Its vision tower costs it nothing there: the weights wait in host memory, and it computes in the decoder's workspace (`Gemma4Modality.md` 4.1). Its expert bank can be held
partly in pinned host memory, as Qwen 4's is. The planner decides how much for each machine, and the person sets nothing.

## 2. What it is worth

One expert is 3,345,408 bytes and the bank 12.85 GB of the 14.39 GB file, 30 layers of 128 (read from the package). Moving one
expert out of every layer frees 100.4 MB, less 6.7 MB for the two staging slots: 93.7 MB.

**Experts a layer on the card** (*arithmetic*, FP8 cache, a prefill chunk of 1,024 rows):

| Free to Mila | Context | Model alone | Tower on the card | Tower a layer at a time | Draft model | Draft model, tower on the card | Draft model, tower a layer at a time |
|---|---|---|---|---|---|---|---|
| 16 GB card, 15.90 GB | 75,776 | 128 | 116 | 128 | 123 | 111 | 123 |
| 16 GB card, 15.90 GB | 98,304 | 126 | 114 | 126 | 120 | 108 | 120 |
| 12 GB card, 10.94 GB | 65,536 | 77 | 65 | 77 | 71 | 59 | 71 |
| 12 GB card with no screen on it, 11.96 GB | 65,536 | 88 | 75 | 88 | 82 | 70 | 82 |
| 24 GB card, 24.56 GB | 262,144, uncompressed cache | 128 | 128 | 128 | 128 | 128 | 128 |
| 32 GB card, 33.00 GB | the same | 128 | 128 | 128 | 128 | 128 | 128 |
| 48 GB card, 50.33 GB | the same | 128 | 128 | 128 | 128 | 128 | 128 |

The inputs: the planner's own price of the whole model, 15.69 GB at 65,536 tokens with that cache and chunk (15.79 on 2026-12-28, less the 0.10 its workspace gave back on 2026-12-31); 10,320 bytes a
token after that; 0.53 GB for the draft model, the planner's price too; for the tower at BF16 1.15 GB on the card, and nothing a layer at a time, since the workspace holds what it computes in and two layers'
weights (`Gemma4Modality.md` 4.1). The 12 GB card is the RTX 4070 with 969 MiB in use, less the 0.92 GB the
5060 Ti loses to a process; the 24, 32 and 48 GB cards are taken to lose what the 5060 Ti does, 1,140 MiB. Mila has run on none of those three,
and their speed is not measured.

- **On 16 GB the split is small**: up to 8 experts of 128 with the tower a layer at a time, 0.8 GB pinned beside the tower's two buffers of 81 MB.
- **On 12 GB the model alone keeps 60% on the card, 5.1 GB pinned.**
- **From 24 GB there is nothing to split.** The longest context, the uncompressed cache, the draft model and the tower fit together with 2.3 GB left.

**Hit rates** (*replayed* 2026-12-29 from ten tasks recorded that day, section 5: 15,596 decode steps). Each task is ranked by the other nine, so none is ranked by itself;
trading is `CudaExpertTrader`'s rule, each trade taken to land at once:

| Experts on the card | The ranking alone | The ranking and trading | Worst task, trading | Misses a token, of 240 |
|---|---|---|---|---|
| 64 | 85.6% | 91.3% | 88.2% | 20.8 |
| 72 (12 GB, between the model alone and its draft model) | 89.7% | 94.1% | 91.1% | 14.2 |
| 83 (12 GB, no screen, the same) | 93.9% | 96.8% | 94.2% | 7.7 |
| 100 (16 GB, 262,144 tokens, draft model, tower a layer at a time) | 98.1% | 99.1% | 97.7% | 2.2 |
| 107 (16 GB, 262,144 tokens, the model alone) | 99.1% | 99.6% | 98.8% | 1.1 |
| 114 (16 GB, 131,072, draft model, tower a layer at a time) | 99.7% | 99.8% | 99.5% | 0.4 |
| 118 (16 GB, 98,304, the same) | 99.9% | 99.9% | 99.7% | 0.2 |

The counts were chosen before the workspace gave back its 0.10 GB, and the table above has one to three experts more in each place, so these rates are the least to expect.

The worst task at every size is the answer written from a tool's result, a reply of 265 tokens. **On 16 GB the ranking alone is enough**, so what a split costs there is reading, not writing. The recordings of
2026-10-06, three greedy replies of 513 tokens, gave 94.2% at 72 with trading and 75.8% without: more tasks make a better ranking.

**The cost** (*arithmetic*): a miss is 0.11 ms on the 5060 Ti and 0.48 ms on the 4070, from Qwen 4's timed misses by size.

- **16 GB, 118 experts:** about 0.02 ms on a token of about 7.7, and 0.2 at 100.
- **12 GB decode, 72 experts:** 14.2 misses are 6.8 ms on about 7.5, near 70 tokens a second. If every expert missed, a token would take 0.80 GB
  and about 120 ms. That cannot happen with half the bank on the card: with no locality at all the rate would be about 17.
- **12 GB prefill is the weak point.** A chunk of 512 rows or more copies every host expert, 5.6 GB, whatever the hit rate: about
  0.86 s at 6.5 GB/s, so at most about 1,200 tokens a second at a 1,024-row chunk. A 32K prompt is about 28 s, against 8.3 s measured on the
  16 GB card. A turn under 512 tokens copies only what it is routed to.

**The rival on 12 GB is Gemma 4 12B.** It fits there whole, takes images with no tower, decodes at 57.7 tokens a second on the 4070 without its
draft model (`../ModelFamilyParity.md`) and gains about 2x with it. The split 26B is worth offering there only if its answers are worth the slower
reading.

## 3. The planner's rule

**Context before experts, as for every family** (*decided* 2026-12-29). Gemma has no rule of its own: its plans are compared by the one order of
`../../../Deployment/Deployment.md` section 5, where context, the chunk and the draft model all come before experts.

1. The context goes to the model's measured depth and no further: 98,304 tokens with the FP8 cache, on what is measured. **The measured depth is built first or with this.**
   Without it the planner would trade experts for context up to 262,144, past where the model recalls reliably (78 of 96 at the weakest depth at 131,072).
2. The fewest experts move that make room for that context, the 1,024-row chunk, the draft model and a normal image. The tower passes
   through the decoder's workspace a layer at a time (`../../../Deployment/Deployment.md` 2.2), so it moves none, where it would have moved twelve.
3. A plan that holds all of that with the model whole names no expert count, and no slot, trader or host row is built.
4. Hold pinned memory to the host budget, as Qwen 4's plan does (`../../../Deployment/Deployment.md` 3.7).

**Why not whole first,** the rule of 2026-12-28. It kept every expert on the card and took what context was left: 75,776 tokens on 16 GB, no draft model, and no room for the tower. The model
writes at about 100 tokens a second with 64K loaded, and a master needs 45, so whole first saved speed there is plenty of and paid in context. By the table above, 98,304 tokens
cost two experts of 128, and with the draft model and the tower a layer at a time, eight. Qwen 4 writes 55 tokens a second after a prompt of 65,200 with 96 of its 256 experts on the
same card (`../Qwen4/Qwen4-MoE.md` 9, decision 7).

**What it costs is reading.** With eight experts of each layer in host memory a chunk copies 0.8 GB, 33 ms at 24 GB/s beside about 190 ms of computing, so up to about a sixth slower
where the copy is not hidden (*arithmetic*). Reading and writing rates at several splits, with a long conversation loaded, are measured before the rule ships.

- **The draft model** is left out on 16 GB today because it would shorten the context. The one order that plans are compared by (`../../../Deployment/Deployment.md`
  section 5) ranks it above experts, so with a split it would always be used. Its gain on this model whole is 1.1 to 1.6x by prompt (`Gemma4Mtp.md` 4.7). It has no experts, and a verify
  reads each missing expert once for all its rows, so it should not add misses a token (*derived*). It is chosen only where it is measured faster than the whole
  model without it.
- **The KV cache** is the format that holds more experts on the card, by the same order. That stands for a split plan and never
  applies to a whole one, which has every expert on the card already.
- **The tower's memory before the first picture** needs no use of its own under that rule: a tower is on the device only where it displaces nothing.
- **Empty cache rows** give Gemma little: 20 planes, about 200 slots at 65,536 tokens, 6 or 7 a layer. Left out of the first build.

## 4. What moves, and every file

**Kernels: no change expected.** `Moe.cuh`, `MoeGather.cu`, `MoeGrouped.cu`, `MoeRoutedStaging.cu` and `MoeExpertTrades.cu` already take
Gemma's activation, 128 experts and widths of 2,816 and 704, and the split's own tests run on small banks. Gemma would be the first to run the last two at its shapes.
`CudaMoeOp.ixx`, `CudaExpertStaging` and `CudaExpertTrader` are not expected to change either; if the trader's constants are tuned for
Gemma they become parameters.

**To a place both models use:**

| From | What | To |
|---|---|---|
| `Qwen4.ixx` | Placing experts by a ranking, host block sizes, the slot size and its price, creating and installing the staging and the trader, starting and finishing around a prefill, trading, lending and claiming cache rows | a new `Components/MixtureOfExperts/ExpertResidency.ixx`, given the network's banks in the order they run |
| `Qwen4Model.ixx` | Finding the count that fits, holding a plan to pinnable memory, trying longer chunks | a new `Lib/Src/Deployment/Planning/ExpertPlacement.ixx` |
| `Qwen4Model.ixx` | Reading `expert_ranking.safetensors` | beside `ExpertResidency.ixx` |

**Model layer files changed:** `Qwen4.ixx` and `Qwen4Model.ixx` (code leaves them, behaviour stays); `Gemma.RoutedFeedForward.ixx` and
`Gemma.Block.ixx` (reach the bank); `Gemma.ixx` (hold the residency; prefill, decode, rewind, build, load and price through it);
`GemmaModel.ixx` (the rule of section 3, the package's files, trading after each token or round).

**Beside them:** `DeploymentChoice.ixx` and `.cpp`; `Mila.ixx` and the CMake lists; the Python session's `experts_on_device`; the
package's `expert_ranking` file, a manifest role that exists. `ModelHandle.cpp` already passes a package's files to a model that takes
them. `MixtureOfExperts.ixx` and `Plan.ixx` are not expected to change.

**Limits.** Q4_0 on CUDA only, the format the package ships; an FP4 or BF16 bank stays whole.

**Platforms.** Windows and Linux run the same CUDA code; WSL pins less memory, so its plan can be shorter. **A Mac gets nothing from
this**: its memory is one, so there is no second place to put an expert, and a 16 GB Mac still does not run the 26B-A4B.
A Mac with the memory runs it whole, tower and all.

## 5. Measure first

*Recorded 2026-12-29.* `mila-expert-routing` records either model, chosen by the weights' architecture, each with its publisher's sampling (Gemma: temperature 1.0, top-p 0.95, top-k 64).
`make_prompts.py` gained two tasks with tools declared, a call to write and an answer from a call's result, and `--thinking`, since Gemma's template leaves thinking off and Mila Assistant
does not. `expert_cache_report.py` gained the placement Mila runs, `ranked` and `ranked-traded`.

The run: the hub's Q4_0 package whole on the 5060 Ti, thinking on, ten tasks with prompts up to 2,997 tokens, a context of 8,192, one seed, 180 s in all. Every reply ended by itself, 128 to 2,366 tokens.
A prompt that shares its beginning with the one before is read from there, 370 tokens of one here, so a routing is labelled as prompt or reply by what the model says it reused.

Not covered: conversations tens of thousands of tokens long, languages other than English, pictures, and a second seed.

**What decides 12 GB**, before any code: the hit rate with trading on the worst task, *measured* as 91.1% at 72 experts, and, still to do, the time to read a long prompt, timed on the
4070 with copies of the right size. If either is poor, the 12 GB half is dropped and the 16 GB half stands by itself.

## 6. Gates

- **The same tokens.** At one context, chunk and cache format, a split 26B gives the whole model's tokens, greedy and seeded, over
  replies long enough to trade, with the draft model and without. The three are fixed because a different chunk can change a token on a whole model too.
- **Nothing lost where it fits.** On a machine that holds the model whole with its measured depth, chunk, draft model and tower, the plan is whole, and its
  decode and prefill rates are within run-to-run noise of today's.
- **A master's rates.** On 16 GB at 98,304 tokens, with a long conversation loaded, it writes at 45 tokens a second or more, and the reading rate is reported beside the whole model's.
- **Qwen 4 unchanged** by the move: the same plans, the same tokens, the same rates.
- **The plan is exact:** predicted and built memory agree at every count, device and pinned.
- **The draft model on 16 GB** is on only if faster than the whole model without it on prose, code and chat, sampled.

## 7. Order

*Decided* 2026-12-29:

Steps 3 to 6 come after Qwen 4's vision tower (`../Qwen4/Qwen4-MoE.md` 2.1), and steps 5 and 6 before 3 and 4, since both models need them.

1. Why writing Qwen 4's expert table could answer *out of memory*, since a split Gemma runs that code, *done* 2026-12-29 (`../../Core/Components/MemoryFootprint.md` 11.8.1).
2. The recorder, the report and the recording, *done* 2026-12-29; then the reading time on the 4070, and the decision on 12 GB.
3. Qwen 4's code moved to the shared place, with nothing else changed.
4. Gemma on it, on 16 GB, with the measured depth; then the draft model beside it.
5. The tower a layer at a time, *done* 2026-12-31.
6. The shared workspace of `../../../Deployment/Deployment.md` 2.2, for this model and Qwen 4, *done* 2026-12-30 for Qwen 4 and 2026-12-31 here, where it gives back one expert a layer and the tower costs none.

12 GB, if step 2 says so, and the package's ranking file, come after step 4.

## 8. What follows when it is built

`../Qwen4/Qwen4-MoE.md` 1, `../../Components/MixtureOfExperts/MixtureOfExperts.md` 8, `../ModelFamilyParity.md` and
`../../../Direction/DynamicDeployment.md` 9 item 7 carry the decision since 2026-12-28. Left for the build:

- `../../Components/MixtureOfExperts/MixtureOfExperts.md` 8 takes the shared design.
- `Gemma4Mtp.md` 4.7 and `../../../Deployment/Deployment.md`, the draft model left out, and `Gemma4Modality.md` 4, the tower's cost.
- `ROADMAP.md`: a 12 GB card is in no criterion, and gets one only if the recording keeps it in.

## 9. Open

1. Whether a 12 GB card stays in, beside the 12B: section 5's recording decides, after the 12B's image path.
2. Whether an uncompressed cache, or the draft model, changes the depth the model recalls to. It is measured with the FP8 cache alone, and a split makes the others fit.
