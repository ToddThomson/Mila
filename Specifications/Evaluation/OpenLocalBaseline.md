# An Open Local Baseline

**Status:** draft, 2026-12-23. Each statement is marked **decided**, **proposed** (not taken up) or **open**.
Nothing here is decided yet, nothing is built for it, and nothing has been run. Every time is *arithmetic* (with
its inputs in section 3.3), never a measurement.

**Area:** a fixed set of public evaluations that anyone can run on a local model, on any OpenAI-compatible server,
and publish question by question, so that a result made with Mila sits beside one made with llama.cpp, vLLM or
Ollama on the same model and anyone can rerun either. It adds a quick tier of a few hours for checking each build.

**Relation to `ModelEval.md`.** That spec answers whether a Mila build scores like the original weights, paired
against a reference engine under one harness. This one answers how a model does on a shared public yardstick, on
whichever engine runs it. It reuses `ModelEval.md`'s tools, statistics and Hub path, and conflicts with several of its
principles and scope rules (section 8). It is a separate document so that `ModelEval.md` keeps deciding its own area
until those conflicts are settled; once they are, the decisions move into `ModelEval.md` under rule 1 of the index,
or this document becomes the design of record for its area.

---

## 1. Why a baseline of its own

Artificial Analysis's Intelligence Index v5.1 (released 2026-12-18) cannot be reproduced locally. Of its nine
evaluations, four run on public sets (40% of the weight): GDP.pdf, Terminal-Bench 4.1, Terminal-Bench-Science and
HLE-Diamond. AA-Omniscience's public 600 questions stand in for its 15%. The other 45% (Briefcase, AutomationBench-AA,
FrontierCode-AA, FrontierPhysics and the rest of Omniscience) is private to Artificial Analysis. Its judged parts use
paid models (GPT-5.6 Luna for HLE and Omniscience, five GPT-6 Luna sessions for GDP.pdf). A local run can give
component scores beside Artificial Analysis's published ones, or a hybrid index that borrows their numbers for the
private parts, labelled as such. Neither is something another person can rerun end to end.

**Proposed:** a baseline whose every part is public, rule-scored and rerunnable, published with every reply.

## 2. Rules for entry

**Proposed.** A set is in the baseline only if it meets all of these:

1. **Open data.** Anyone can download it, and its licence lets each question's reply be published.
2. **No paid judge.** It is scored by rules, exact answers or tests. A judged set is optional (section 3.2), and its
   judge is an open-weights model named by build, so anyone can run that too.
3. **Any engine.** It runs against an OpenAI-compatible server (MIS, llama.cpp, vLLM, Ollama).
4. **Fits the cards.** It runs on a 12 or 16 GB card.
5. **Dated.** Each set carries its release date, so a reader can see whether the set is older than the model.

## 3. The sets

### 3.1 Core and agentic

| Tier | Set | Measures | Size | Scored by | Licence | One pass, Qwen 4 35B-A3B (arithmetic) | Runner in Mila today |
|---|---|---|---|---|---|---|---|
| Core | IFEval | Following instructions | 541 | Rules | Apache 2.0 (not reread) | About 4.5 h | `run_arm.py` |
| Core | IFBench | New kinds of instruction | The test split (size not read) | Rule checkers | Data ODC-BY 1.0, code Apache 2.0 | About 3 h if near 300 prompts | None |
| Core | MMLU-Pro | Knowledge and reasoning, ten choices | 12,032; a fixed 1,200 listed by id | The letter chosen | MIT | About 13 h for 1,200; 5.5 days whole | `run_arm.py`, `run_inspect.py` |
| Core | AIME 2026 | Competition maths | 30, eight tries each | The exact integer | CC BY-NC-SA 4.0 | About 20 h | None |
| Core | LiveCodeBench, newest window | Writing code | 880 in release v5 (May 2023 to Jan 2025); 300 newest | Hidden tests in a sandbox | Shown only as "cc": to check | About 17 h for 300 | None |
| Core | BFCL | Calling tools | About 3,500 single-turn; 800 multi-turn | The calls made and the state left | Apache 2.0 (not reread) | About 6 h single-turn; multi-turn not estimated | `run_bfcl.py` |
| Core | RULER, 4K to 64K | Finding facts at length | 13 tasks a band | Rules on generated text | Apache 2.0 (not reread) | A few hours at 10 a task | `run_arm.py --per-band` |
| Agentic | Terminal-Bench 4.1 | Terminal work | 66 | Test suites | Not stated where read | About 100 h | None |
| Agentic | Terminal-Bench-Science 0.1 | Science work | 70 | Test suites | Apache 2.0 | About 110 h | None |
| Agentic | The Hermes set | Real agent tasks | 17 | Checks of files and reply | Mila's own | Hours for the short set | `run_hermes_tasks.py` |

The core seven take about three days on the 5060 Ti in one pass (66 h by the column's figures, BFCL multi-turn left
out). The two Terminal-Benches are also in Artificial Analysis's index, so their scores can also be read beside
Artificial Analysis's own (section 8, conflict 1).

### 3.2 Optional judged tier

| Set | Size | Scored by | Licence | One pass (arithmetic) |
|---|---|---|---|---|
| AA-Omniscience public | 600 | An open answer matcher or an open-weights judge, named by build | Apache 2.0 | About 10 h plus the judge |

**Open:** whether this tier exists, and which judge (section 9).

### 3.3 Cost assumptions

One request at a time, about 50 tokens a second (Qwen 4 Q4_0 on the 5060 Ti decodes at 47 to 53, `Models/Qwen4-MoE.md`),
thinking at the model's default, and guessed reply lengths: 1.5K tokens for IFEval, 2K for MMLU-Pro, 15K for AIME
and 10K for LiveCodeBench. BFCL's length is the 193-token median measured on Qwen 3.8 (`ModelEval.md` Phase 8).
Batched decode or the drafter would shorten all of it; section 6 has the arithmetic for batching.

### 3.4 Left out

- **HLE-Diamond and GPQA Diamond.** Their terms forbid showing questions in public, so replies cannot be published
  (`ModelEval.md` decision 4, 11.3). Their scores can stand in a side table.
- **GDP.pdf.** Its licence not read, and its judges are paid models.
- **SimpleQA Verified.** No licence on its paper page, and it needs a judge.
- **Artificial Analysis's five private sets.** Not available.
- **LiveBench.** See section 7: its code is Apache 2.0, but its v1 question sets list no licence, and 2.0's scored
  tasks are private. A candidate once replies to v1's questions may be published.

### 3.5 Contamination

Every set except the Hermes set is older than Qwen 4 (released 2026-12-03), so part of a high score may be recall.
AIME and LiveCodeBench publish new problems each year, so a yearly refresh keeps one fresh set in each (**open**,
section 9). The Hermes set was written fresh, but it is public in this repository.

### 3.6 Settings

**Proposed:** each model at its publisher's defaults, as `ModelEval.md` Phase 8 and the measurement rules in
`CLAUDE.md` require, with every setting named in the result. MIS takes no seed (`ModelEval.md` section 9,
`Issues/Untriaged.md`), so a sampled run cannot be replayed exactly; a seed in MIS would make the full tier
repeatable.

## 4. The quick tier

**Proposed.** A fixed, published sample of the core sets that runs in about five hours on the 5060 Ti, for checking
each change, with the full baseline kept for releases. It answers one question: did this build change the model's
answers?

| Set | Quick sample | Time (arithmetic) |
|---|---|---|
| IFEval | 120 prompts | About 1 h |
| IFBench | 60 prompts | About 35 min |
| MMLU-Pro | 140, ten from each of the 14 subjects | About 1.5 h |
| LiveCodeBench | The 20 newest problems | About 1 h |
| BFCL | 300 single-turn calls | About 30 min |
| RULER | The 13 tasks, 4 samples each at 32K and 64K | About 25 min |
| AIME 2026 | Left out | |

About 744 questions in about five hours, on section 3.3's inputs. AIME is left out because one try at its 30
problems takes about 2.5 hours and resolves only to about ±18 points. The agentic sets stay in the full run.

### 4.1 The sample

Each quick set is a list of question ids drawn once from a published seed, spread across subjects or instruction
types. The lists are versioned parts of the baseline, so everyone runs the same questions, and every quick question
is also in the full run, so a quick answer can be matched with a full one.

### 4.2 What it can show

A quick score alone is coarse: at 50% on 140 questions the 95% interval is about ±8 points. Between two builds of the
same weights the comparison is paired (`ModelEval.md` 6.1): the same questions, counting the answers that flipped
each way. The exact two-sided test passes at 95% with 6 flips one way and none back, 8 against 1, or 10 against 2.
Across about 744 questions, that catches a build that breaks about 1% of answers in one direction.

### 4.3 Decoding

That holds only if two runs of the same build give the same answers. Sampled decoding flips answers by chance, and
the quick tier could then show only changes of about 8 points a set. **Proposed:** the quick tier runs greedy
(temperature 0) with a token cap, which the measurement rules allow because it compares builds or engines on the
same weights. The cap ends a looped reply, and the result counts how many hit it. A quick-tier result is therefore
never a comparison between two different models; that is the full tier's, at defaults. A seed in MIS would let the
quick tier run at the publisher's settings with fixed seeds instead.

### 4.4 Labels

Every result names its tier, quick or full, in its manifest and its file name, with the version of the sample lists.
A quick score is never shown as a set's score or averaged with a full one, and is published in a table of its own.

## 5. Publishing

**Proposed.** Each run publishes enough for anyone to rerun it on their own engine and compare it with another run
question by question.

- **A manifest:** the model and its exact build (store name, weight format, hash), the engine and its version, the
  card, the context, effort and sampling, repeats, each set's revision, the harness versions, the date, and the tier
  with the version of its sample lists.
- **Every reply and its score**, per question. Every set in section 3.1 allows this.
- **A summary with a 95% interval per set.** When two runs share questions, it adds `compare_arms.py`'s paired
  statistics. AIME's 30 problems resolve only to about 9 points even at eight tries, so its interval matters most.
- **One runner** that takes a server address and a model name, so a llama.cpp or vLLM user produces the same files.
  Mila's tools already reach servers this way for lm-eval, BFCL and inspect-ai.
- **A public home**, a dataset on Hugging Face or a results folder in a public GitHub repository (**open**,
  section 9). Where a set is registered on the Hub, the score can also go on the model page, under `ModelEval.md`
  decision 5 (section 8, conflict 7).

## 6. Shortening the full run

**Proposed, nothing measured.** Everything in this section is arithmetic from `Models/Qwen4-MoE.md` (read at
`0.21.0-dev+212`), for Qwen 4 35B-A3B Q4_0 with its experts split between the 5060 Ti and pinned host memory as it
runs today.

### 6.1 Batched decode

The questions do not depend on each other, so a batched decode can run several at once. It is the first step of
`Direction/DynamicDeployment.md` 8's ladder, which is *proposed*; it is not in `ROADMAP.md` or `BACKLOG.md` for 0.21.

**The step.** From the decode profile in `Models/Qwen4-MoE.md` 8 (124 experts a layer, the refreshed set):

- the dense layers' BF16 products, about 11.9 ms, read once a step whatever the batch;
- about 2.7 ms of everything else;
- each sequence's KV cache (20 KiB a position) and DeltaNet state (60 MiB, read and written), about 250 MB a step at
  a mean depth near 6K, about 0.56 ms;
- the experts on the card that the batch is routed to, each read once a step, about 0.16 ms an expert a layer;
- the experts not on the card, 0.073 ms each over the 5060 Ti's link (0.27 ms on the 4070's).

**What makes a mixture of experts batch worse than a dense model:**

- **Caches take expert room.** A sequence at a 16K cap holds about 380 MB (320 MB of KV, 60 MB of state), about five
  experts a layer at 1.77 MB each. At eight sequences the card keeps about 86 experts a layer instead of 124.
- **Rare experts are not shared.** The dense layers and the popular experts are read once for the batch, but an
  expert off the card serves about 0.003 of a sequence's picks, so at these widths two sequences almost never miss the
  same one, and every sequence pays its own misses.
- **The miss rate below 104 experts a layer is extrapolated**, geometrically from the two measured points: 17 of 320
  at 124 and 26 at 104, both with the refreshed set. The routing trace (`moe/expert-routing-trace`) on batches of
  unrelated prompts would measure it.

| Card, reply cap | Batch | Experts a layer on the card | Throughput against one at a time |
|---|---|---|---|
| 5060 Ti, 4K | 8 | About 110 | About 3.7x |
| 5060 Ti, 4K | 16 | About 94 | About 4.2x, the peak |
| 5060 Ti, 16K | 4 | About 108 | About 2.5x |
| 5060 Ti, 16K | 8 | About 86 | About 2.9x, the peak |
| 4070 alone, 4K | 4 | About 64 | About 1.4x |
| Both cards, the bank resident, 16K | 10 | All 256 | About 5.7x |

*Arithmetic*, assuming the step stays bandwidth-bound with batch 1's kernel efficiency. The batched step takes
Linear's GEMM path and the grouped kernel's 64-row tiles (`Models/Qwen4-MoE.md` 8), which may not keep it.

**The sets.** Section 3.1's 66 hours, by reply length:

| Sets | Batch | Gain | Hours |
|---|---|---|---|
| IFEval, IFBench, MMLU-Pro, BFCL | 12 to 16 at 4K | About 4x | 26.5 to about 7 |
| AIME, LiveCodeBench | About 8 at 16K to 32K | About 2.5 to 3x | 37 to about 13 to 15 |
| RULER at 32K and 64K | 1 or 2 | About 1x | About 3 |
| Core seven | | About 2.7x | 66 to about 22 to 25 |

The quick tier goes from about five hours to about two.

**The full tier refills slots:** the figures assume the runner starts the next question as soon as a reply ends,
which needs a position per sequence (`Direction/DynamicDeployment.md` 6.2). A batch that waits on its longest reply
loses most on AIME.

**The quick tier runs fixed groups.** A batched reply does not match its batch-1 run bit for bit
(`Direction/DynamicDeployment.md` 6.1), and it changes with which questions share its batch. Refilling slots in the
order replies end would let one changed answer move others into new neighbours, so 4.2's flip count would count
batching as well as the build. **Proposed:** the quick tier runs the same questions in the same fixed groups for both
builds, and its lists name the groups; a group waits on its longest reply, which is why it lands near two hours
rather than 1.5. Kernels whose result does not depend on the batch would remove the constraint.

### 6.2 The 4070

With Qwen 4 alone on it, the 4070 holds about 57 to 85 experts a layer (`Models/Qwen4-MoE.md` 4) behind a 6.5 GB/s
link, so it waits on misses: about 35 tokens a second at batch 1 (*arithmetic*, not measured) and about 1.2 to 1.4x
with a batch. Its use in a run is a share of the short questions at batch 1 or 2, about 15 to 20% off the wall time,
or a smaller model. The long-context bands stay on the 5060 Ti.

### 6.3 Both cards as one model

The bank resident across both cards (`Models/Qwen4-MoE.md` 4, about 21 to 24 GB of the 28) removes the link reads
and leaves about 4 GB for caches, about ten sequences at 16K: about 5 to 6x, the core seven in about 12 hours. The
split is designed but not built, and `Models/Qwen4-MoE.md` 5.2 keeps it for when one card cannot do the work.

### 6.4 Other levers

- **The dense layers at FP8** (`Models/Qwen4-MoE.md` open decision 2) would free more than 2 GB for experts and halve
  the 11.9 ms every step spends on them, which raises every figure in 6.1.
- **The drafter and batching do not add.** A drafted verify reads up to eight experts a layer for each drafted token,
  many over the link, and `Gemma4Mtp.md` 7 lists batch above 1 as a non-goal. Which gives more on each set is
  measured.

The quick tier's per-question timings are also what would size a separate evaluation machine, if one is wanted.

## 7. Other open suites

Read 2026-12-23. No current open suite is a judge-free composite that anyone runs on a local model and publishes
question by question.

| Suite | What it is | Judge | How current | Fit |
|---|---|---|---|---|
| LiveBench | v1: 18 one-shot tasks in six categories, frozen at tag `v1-final`. 2.0 (2026-12-01): agent tasks in a Linux sandbox | v1 none, ground-truth answers. 2.0's design category needs Gemini and Anthropic graders | v1's last release was 2026-01-08; its question files on Hugging Face last changed 2025-04-07, and its README names 2024-11-25 as the newest fully public set. 2.0's scored task sets are private | Closest. Code Apache 2.0, and v1 runs against an OpenAI-compatible server. v1's question sets on Hugging Face list no licence, so publishing replies needs LiveBench's word. Leaderboard results are CC BY 4.0 |
| Open LLM Leaderboard v2 recipe | IFEval, BBH, MATH level 5, GPQA, MuSR, MMLU-Pro through lm-eval's `leaderboard` task | None | Retired March 2025 | Still runs, but most of it scores the likelihood of each choice, which needs token probabilities (`ModelEval.md` Phase 5) and does not suit thinking models |
| HELM Capabilities | MMLU-Pro, GPQA, IFEval, WildBench, Omni-MATH | WildBench and Omni-MATH judged by three models each, WildBench's including GPT-4o and Claude 3.5 Sonnet | HELM in maintenance mode from 2026-06-01 | Paid judges, and GPQA's replies cannot be published |
| Epoch Capabilities Index | One score stitched from roughly 40 to 50 benchmarks' results | Depends on the benchmark | Current | A way to combine scores, not a set to run |
| openbench (Groq) | A runner for 35+ benchmarks, MIT, works with Ollama and vLLM | Some sets judged | Alpha | A runner with no combined score |
| Hugging Face Community Evals | Benchmark datasets on the Hub collect results that model repos publish in `.eval_results` | Set by each benchmark's `eval.yaml` | Beta from 2026-02-19 | A home for results, the path `ModelEval.md` section 11 already describes |

**Proposed:** define the baseline rather than adopt one of these, since it already adopts existing sets and what it
adds (the selection, the rules, the publishing) has no current open equivalent. Borrow LiveBench v1 as a candidate
set once replies to its questions may be published, and Hugging Face Community Evals as the home for registered sets.

## 8. Conflicts with `ModelEval.md`

Each is **open** until settled, and settling one edits `ModelEval.md` in the same change.

1. **Principle 1, never compare to a vendor's published score.** Placing Terminal-Bench scores beside Artificial
   Analysis's published ones is such a comparison. Proposed: a side column labelled as Artificial Analysis's own run,
   never a difference, and no claim drawn from it.
2. **Principle 2, the reference is HuggingFace transformers at BF16.** The baseline has no reference arm: it compares
   runs of a public set, across engines and models. Qwen 4 35B-A3B's BF16 weights do not fit the card in any case
   (decision 1's problem).
3. **Principle 5, the harness is lm-eval, pinned.** The baseline runs each set through its own public harness, pinned:
   lm-eval, `bfcl-eval`, inspect-ai, LiveCodeBench's, Terminal-Bench's. Section 11 already admits inspect-ai for the
   Hub path.
4. **Section 5, out of scope until there is a sandbox: code benchmarks that execute generated code.** LiveCodeBench and
   both Terminal-Benches execute code. The baseline needs that sandbox decided first.
5. **Section 5, out of scope: benchmarks scored by a judge model.** The optional tier is one; section 11.4's
   `run_inspect.py` refuses judge-scored benchmarks by design.
6. **Section 9, sampling, and the measurement rules on greedy decoding.** The full tier samples at defaults and needs
   repeats and a seed MIS does not take; the quick tier's greedy decoding stays within the rules only for builds or
   engines on the same weights (section 4.3).
7. **Decision 5, Hub results only where the card's paired comparison stands beside them.** Publishing baseline scores
   to Hugging Face Community Evals for models with no paired comparison would need that decision reopened.
8. **Decision 4, where run data lives.** `Data/Evaluation/` is gitignored; the baseline publishes every reply, so its
   home is section 9's first decision.

## 9. Open decisions

1. **The baseline's name, and where its results live:** a Hugging Face dataset, a public GitHub results folder, the
   Hub's `.eval_results` for registered sets, or a mix.
2. **Whether the optional judged tier exists**, and which open model judges it, named by build.
3. **Whether the sets are refreshed each year**, with AIME 2027 and LiveCodeBench's newer problems, and how a refreshed
   set is versioned against older results.
4. **Whether the Hermes set is published as an open set**, and with it the question of its freshness once public.
5. **The sandbox** for the sets that execute code (section 8, conflict 4).
6. **A seed in MIS**, which the full tier's repeatability and the quick tier at publisher settings both need.

## 10. Sources

Read 2026-12-23 unless marked.

- Artificial Analysis, Intelligence Index methodology and model pages (v5.1, Qwen4 35B A3B, Gemma 4 26B A4B).
- Artificial Analysis, Stirrup harness (MIT).
- IFBench, its repository and dataset card. MMLU-Pro, `TIGER-Lab/MMLU-Pro`. MathArena, AIME 2026. LiveCodeBench,
  `code_generation_lite` dataset card. Terminal-Bench 4.1 and Terminal-Bench-Science 0.1 pages.
- LiveBench, `README.md`, `LICENSE` and `changelog.md` on `main` (https://github.com/LiveBench/LiveBench), and the
  Hugging Face API entries for `livebench/math`, `livebench/language` and `livebench/reasoning`.
- Hugging Face, Open LLM Leaderboard documentation (https://huggingface.co/docs/leaderboards/open_llm_leaderboard/about).
- Stanford CRFM, "HELM Capabilities: Evaluating LMs Capability by Capability", 2025-03-20; HELM `README.md`.
- Epoch AI, ECI documentation and "Introducing the Epoch Capabilities Index".
- openbench, its repository page.
- InfoQ, on Hugging Face Community Evals, February 2026.
