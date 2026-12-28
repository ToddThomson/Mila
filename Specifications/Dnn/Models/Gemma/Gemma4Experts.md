# Gemma 4 26B-A4B with Experts in Host Memory

*Status: the planner's rule, whole first, is **decided** (2026-12-28), and so is letting the recording of section 5 decide whether a
12 GB card stays in; the rest is proposed. Nothing is built, and the 26B-A4B still runs only whole. The work is `BACKLOG.md`'s
"Gemma 4 26B-A4B runs only where a card holds all of it". It comes after the 12B's image path and the release's defects. Every
figure is marked measured, replayed (a recording run through a rule, no model running) or arithmetic.*

## 1. The need

The 26B-A4B needs a card that holds all of it. On a 16 GB card that leaves 75,776 tokens of context and no room for its draft
model, its vision tower at BF16 (1.15 GB) would take more than all of that context, and on a 12 GB card the model does not load. Its expert bank can be held
partly in pinned host memory, as Qwen 4's is. The planner decides how much for each machine, and the person sets nothing.

## 2. What it is worth

One expert is 3,345,408 bytes and the bank 12.85 GB of the 14.39 GB file, 30 layers of 128 (read from the package). Moving one
expert out of every layer frees 100.4 MB, less 6.7 MB for the two staging slots: 93.7 MB.

**Experts a layer on the card** (*arithmetic*, FP8 cache, a prefill chunk of 1,024 rows):

| Free to Mila | Context | Model alone | Tower on the card | Tower a layer at a time | Draft model | Draft model, tower on the card | Draft model, tower a layer at a time |
|---|---|---|---|---|---|---|---|
| 16 GB card, 15.90 GB | 75,776 | 128 | 115 | 126 | 122 | 109 | 120 |
| 16 GB card, 15.90 GB | 98,304 | 125 | 112 | 124 | 119 | 107 | 118 |
| 12 GB card, 10.94 GB | 65,536 | 76 | 63 | 74 | 70 | 57 | 69 |
| 12 GB card with no screen on it, 11.96 GB | 65,536 | 87 | 74 | 85 | 81 | 68 | 79 |
| 24 GB card, 24.56 GB | 262,144, uncompressed cache | 128 | 128 | 128 | 128 | 128 | 128 |
| 32 GB card, 33.00 GB | the same | 128 | 128 | 128 | 128 | 128 | 128 |
| 48 GB card, 50.33 GB | the same | 128 | 128 | 128 | 128 | 128 | 128 |

The inputs: the planner's own price of the whole model, 15.79 GB at 65,536 tokens with that cache and chunk (2026-12-28); 10,320 bytes a
token after that; 0.53 GB for the draft model, the planner's price too; for the tower at BF16 1.15 GB, or 81 MB for two layers' room, with 61 MB of
working memory for a picture of 280 tokens (`Gemma4Modality.md` 4.1). The 12 GB card is the RTX 4070 with 969 MiB in use, less the 0.92 GB the
5060 Ti loses to a process; the 24, 32 and 48 GB cards are taken to lose what the 5060 Ti does, 1,140 MiB. Mila has run on none of those three,
and their speed is not measured.

- **On 16 GB the split is small**: up to 10 experts of 128 with the tower a layer at a time, 1.0 GB pinned beside the tower's 1.15.
- **On 12 GB the model alone keeps 59% on the card, 5.2 GB pinned.**
- **From 24 GB there is nothing to split.** The longest context, the uncompressed cache, the draft model and the tower fit together with 2.3 GB left.

**Hit rates** (*replayed* 2026-12-28 from the three 513-token greedy replies `Drafting routing --target 26b` recorded on
2026-10-06). The ranking for each reply is made from the other two; trading is `CudaExpertTrader`'s rule, each trade taken to land at once:

| Experts on the card | Lowest-numbered | A fixed ranking | The ranking and trading | Worst reply | Misses a token, of 240 |
|---|---|---|---|---|---|
| 64 | 49.8% | 71.7% | 92.4% | 91.9% | 18.3 |
| 72 (12 GB, between the model alone and its draft model) | 56.3% | 75.8% | 94.2% | 93.9% | 13.9 |
| 83 (12 GB, no screen, the same) | 65.4% | 81.2% | 96.1% | 95.5% | 9.4 |
| 115 (16 GB, tower on the card) | 89.0% | 94.7% | 99.2% | 98.7% | 1.9 |
| 120 (16 GB, draft model, tower a layer at a time) | 92.6% | 97.0% | 99.6% | 99.2% | 1.0 |

The same script on Qwen 4's recordings gives 58.6% lowest-numbered and 93.4% ranked at 148 experts, against 58.5% and 92.3% in
`../Qwen4/Qwen4-MoE.md` 7. **This is a first look, not the measurement**: three short greedy prompts, no thinking, no tools, and
routing read from a prefill of the reply. At 72 experts the first 32 tokens hit 60 to 90%.

**The cost** (*arithmetic*): a miss is 0.11 ms on the 5060 Ti and 0.48 ms on the 4070, from Qwen 4's timed misses by size.

- **16 GB, 115 experts:** about 0.2 ms on a token of about 7.7.
- **12 GB decode, 72 experts:** 13.9 misses are 6.6 ms on about 7.5, near 70 tokens a second. If every expert missed, a token would take 0.80 GB
  and about 120 ms. That cannot happen with half the bank on the card: with no locality at all the rate would be about 17.
- **12 GB prefill is the weak point.** A chunk of 512 rows or more copies every host expert, 5.6 GB, whatever the hit rate: about
  0.86 s at 6.5 GB/s, so at most about 1,200 tokens a second at a 1,024-row chunk. A 32K prompt is about 28 s, against 8.3 s measured on the
  16 GB card. A turn under 512 tokens copies only what it is routed to.

**The rival on 12 GB is Gemma 4 12B.** It fits there whole, takes images with no tower, decodes at 57.7 tokens a second on the 4070 without its
draft model (`../ModelFamilyParity.md`) and gains about 2x with it. The split 26B is worth offering there only if its answers are worth the slower
reading.

## 3. The planner's rule

**Whole first.** Qwen 4's planner prices the model with every expert in host memory, takes the longest context, and then places
the experts. On Gemma that order would trade experts for context up to 262,144 on a card that holds the model today. For Gemma:

1. Plan the model whole, as now. If that plan has everything asked for, it is the plan: it names no expert count, and no slot,
   trader or host row is built.
2. Otherwise keep the context the whole model gets, or 65,536 where it gets less or does not load, and move the fewest experts that
   make room, in this order: the tower where one is asked for, the 1,024-row chunk, the draft model. A tower that would move experts passes
   through the device a layer at a time instead (`../../../Deployment/Deployment.md` 2.2), so it moves two where it would have moved thirteen.
3. Hold pinned memory to the host budget, as Qwen 4's plan does (`../../../Deployment/Deployment.md` 3.7).

- **The draft model** is left out on 16 GB today because it would shorten the context. The one order that plans are compared by (`../../../Deployment/Deployment.md`
  section 5) ranks it above experts, so with a split it would always be used. Its gain on this model whole is 1.1 to 1.6x by prompt (`Gemma4Mtp.md` 4.7). It has no experts, and a verify
  reads each missing expert once for all its rows, so it should not add misses a token (*derived*). It is chosen only where it is measured faster than the whole
  model without it.
- **The KV cache** is the format that holds more experts on the card, by the same order. That stands for a split plan and never
  applies to a whole one.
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

`mila-expert-routing` runs Qwen 4 alone. To record Gemma it needs:

- the model chosen by the package's architecture, with Gemma's configuration read for the expert count;
- Gemma's sampling (temperature 1.0, top-p 0.95, top-k 64) in place of Qwen 4's;
- `make_prompts.py` run with Gemma's tokenizer and chat template;
- the trading rule as a policy of `expert_cache_report.py`, which has the fixed and least-recently-used ones only.

The trace format, the layer names, the ranking tool and the report's expert size already fit Gemma. Qwen 4's recording took 5.5
minutes for eight tasks. Gemma's would run whole on the 5060 Ti, and the report gives hit rates at 62 to 124 experts, thinking and tool output included.

**What decides 12 GB**, before any code: the hit rate with trading on the worst task, and the time to read a long prompt, timed on the
4070 with copies of the right size. If either is poor, the 12 GB half is dropped and the 16 GB half stands by itself.

## 6. Gates

- **The same tokens.** At one context, chunk and cache format, a split 26B gives the whole model's tokens, greedy and seeded, over
  replies long enough to trade, with the draft model and without. The three are fixed because a different chunk can change a token on a whole model too.
- **Nothing lost where it fits.** On every machine that holds the model whole today, with nothing added to the request, the plan is the same plan and its
  decode and prefill rates are within run-to-run noise.
- **Qwen 4 unchanged** by the move: the same plans, the same tokens, the same rates.
- **The plan is exact:** predicted and built memory agree at every count, device and pinned.
- **The draft model on 16 GB** is on only if faster than the whole model without it on prose, code and chat, sampled.

## 7. Order

1. The recorder and the report, then the measurement of section 5, and the decision on 12 GB.
2. Qwen 4's code moved to the shared place, with nothing else changed.
3. Gemma on it, on 16 GB; then the draft model beside it; then the tower, when it exists.
4. 12 GB, if step 1 says so, and the package's ranking file.

## 8. What follows when it is built

`../Qwen4/Qwen4-MoE.md` 1, `../../Components/MixtureOfExperts/MixtureOfExperts.md` 8, `../ModelFamilyParity.md` and
`../../../Direction/DynamicDeployment.md` 9 item 7 carry the decision since 2026-12-28. Left for the build:

- `../../Components/MixtureOfExperts/MixtureOfExperts.md` 8 takes the shared design.
- `Gemma4Mtp.md` 4.7 and `../../../Deployment/Deployment.md`, the draft model left out, and `Gemma4Modality.md` 4, the tower's cost.
- `ROADMAP.md`: a 12 GB card is in no criterion, and gets one only if the recording keeps it in.

## 9. Open

1. Whether a 12 GB card stays in, beside the 12B: section 5's recording decides, after the 12B's image path.
2. May the planner move two or three experts to reach 98,304 tokens, the depth the model is measured reliable to on recall, when nothing was added?
3. The tower's rule, `../../../Deployment/Deployment.md` 2.2, is proposed.
