# Many Agents on Local Compute: Batching and Dynamic Deployment

**Status:** direction, round 3 (2026-12-25). Round 1 (2026-12-17) is about running many agents, each with its own
state, on the compute a local machine has. Each statement is marked **decided**, **current thinking** (not yet a
decision), **proposed** (not taken up) or **open**. Nothing of the design is built; one measurement has been made for it,
Qwen 4's batch (14.6). Every figure is marked
*measured* (with its source) or *arithmetic* (with its inputs). Round 2 (2026-12-19) adds section 13: a supervisor
model, MoE experts in host memory, and a disk tier for parked state, which no spec designs yet (13.2). Round 3 adds
section 14: the master on the main device with agents on a smaller model beside it, what one device does instead, and
what it costs. It revises 2.2 and 7.1 and reorders section 8.

Section 10 names each spec this overlaps and the text that would change. 10.1 lists the specs brought in line in round 3;
the rest wait for the step that changes them.

**Area:** how many agents with independent state share a machine's devices, and who decides where each runs. What a
model's state is and how it is saved is `../Apps/Assistant/AssistantMasterSession.md` 8's; the planner is `../Deployment/Deployment.md`'s.

---

## 1. Why

A local computer has a set of compute devices Mila can run on. The question is whether many agents, each with an
independent state, can run on them, scaling as far as it goes and finding where it fails.

Mila already lets several conversations share one model: `SharedModel` holds the model, a seat is `First` or
`WhenIdle`, and a seat that gives way has its state saved to host memory and restored later
(`../Apps/Assistant/AssistantMasterSession.md` 8.3, built 2026-12-14). That is time-slicing: at any moment one sequence is on
the device. More agents means more waiting, not more work done. Decode is fixed at one sequence a step
(`../Dnn/Compute/Compute.md` 5, `../Deployment/Deployment.md` 2), and a cache shared by many sessions is out of scope
(`../Dnn/Core/Generation/PromptCaching.md` 3 and 6). Scaling is the missing piece, and batching is the way to it.

## 2. The direction (2026-12-17)

1. **Batching is the way to scale** (*decided*). Mila's backends began with training small models, so batched
   inference is kernel work on axes that already exist (6.1).
2. **The master is one more sequence in the batch, first in priority** (*decided*). Workers keep stepping while the
   person talks to Mila, and a sequence is parked only when the cache is full, not on every switch. *Revised 2026-12-25*
   (*current thinking*, section 14): this holds where the master and its agents share a device. With a second device the
   master has the main one to itself, and the agents are a batch of their own, on a smaller model, on the other.
   *Replaced 2026-12-26* (*decided*) for a shared device: when the person needs the master, it has the whole device and the
   agents are preempted (`../Agents/Scheduler.md` 2.4). The master is not in their batch.
3. **One local person; the experience comes first** (*decided*). Mila Assistant serves a single local person, the
   experience is primary, and latency is kept minimal. Of the master's prefill running alone (workers pause) and mixed
   steps (a prefill chunk plus every worker's decode token), this takes **the master's prefill first, workers paused
   while it runs, rejoining once the master decodes**.
4. **Two kinds of work** (*current thinking*): realtime work while the person is interacting with Mila, and procedural,
   long-term work with many agents at the master's disposal.
5. **Deployment exists and is rudimentary; a deployment agent** (*current thinking*). Deployment is built into Mila
   today with no spec of its own; an agent could take it on.
6. **The machine Mila has** (*decided*): the development machine's two cards, the RTX 5060 Ti 16 GB and the RTX 4070
   12 GB (`../Deployment/LayerSplit.md` 2.1), and no other. The constraint is kept.
7. **Nothing fixed; deployment decides** (*decided*). An environment has a set of compute resources that runs a
   deployed set of intelligences, and every arrangement falls out of a deployment decision.
8. **Deployment follows the person, at all times** (*current thinking*, a long-term goal). The person builds their
   knowledge graph, workspace and project nodes as they go, and deployment adjusts continually to track their context
   in that graph. It is many steps away.

## 3. Terms

| Term | Meaning |
|---|---|
| Environment | The compute a machine offers Mila: its devices, their memory and links. |
| Intelligence | A model deployed to do a role: the master, a worker, a background model. |
| Sequence | One agent's conversation as the device sees it: its tokens, its cache, its position. |
| Batch | The sequences that take one decode step together, one token each. |
| Parked | A sequence whose state is in host memory, not on the device (`../Apps/Assistant/AssistantMasterSession.md` 8.2's saved state). |
| Deployment | Which intelligences run, which model each uses, on which device, how wide each batch is, and who is parked. |
| Interactive, procedural | The two kinds of work (2.4): the person is interacting, or long-term work with many agents. |

Master, worker and the master's seat are `../Apps/Assistant/AssistantMasterSession.md` 3's terms, unchanged.

## 4. The shape

### 4.1 One batch, the master first

*Replaced 2026-12-26 where it has the master and its workers stepping together:* the master runs alone when it is needed, and
the batch is the agents' (`../Agents/Scheduler.md` 6.2). The rest of this section is kept as it was reasoned.

This is the shape of a device that the master and its agents share. Where each has a device of its own (14.2) there are
two batches, the master's of one, and neither waits for the other.

- **Sequences step together** (*decided*, 2.1): one decode step serves every sequence in the batch, one token each.
- **The master is a sequence of the batch with first priority** (*decided*, 2.2). Workers keep stepping while the
  person talks to Mila; they are not parked because the master is busy.
- **Parking is for a full device** (*decided*, 2.2): a sequence is parked when the cache cannot hold it, not when
  another speaks. Parking is the saved state already built and measured (`../Apps/Assistant/AssistantMasterSession.md` 8.4:
  a 768 MB state at 8,192 positions of Gemma 4 12B restores in 34 ms on the RTX 5060 Ti, *measured*).
- **The master's prefill runs first** (*decided*, 2.3): when the person sends, worker decode
  pauses while the master prefills, so the first token comes as soon as it does today, and workers rejoin once the
  master decodes.
- **The master's decode speed caps the batch** (*proposed*): each sequence added makes a step read more, so the
  master's tokens come slower as workers join (7.1). The scheduler would admit workers only while the master stays
  above a floor and park the rest. No floor is needed since 2026-12-26 (9.1).

### 4.2 Two modes (*proposed*, from 2.4)

- **Interactive:** the person is with Mila. When the person needs the master it has the whole device, and the
  workers that share it are preempted (*decided* 2026-12-26). They have it the rest of the time.
- **Procedural:** the person is away, or the master hands off long work. The batch of workers fills to what
  the device holds, the master runs when a result needs it, and work done is the measure.

What each mode does on one device and on two is 14.2 and 14.3.

`../Deployment/Deployment.md` 12.10's *active* and *background* signals (built at `0.21.0-dev+138`, the window's `app.active`
and `app.background`) are a natural switch between them; whether they are the switch is open.

### 4.3 Deployment decides; nothing fixed (*decided*, 2.7)

Which card the master runs on, whether workers run a smaller model, how wide a batch is and who is parked are not
design choices of this note. They are moves a deployment decision makes, again whenever something changes.

What that decision holds (*proposed*):

- **What it knows:** the devices and their memory; the installed models with their measured footprint and context
  profiles (`../Dnn/Core/Components/MemoryFootprint.md`, `../Tools/ContextProfile.md`, `../Deployment/ModelSelection.md`); and the intelligences
  asked for, each with a role, interactive or procedural.
- **What it decides:** which model each intelligence runs, where it lives, how wide each batch is, and who is parked.
- **When it decides again:** the person arrives or leaves, the master starts workers, a cache fills, a device is added.

Two questions are answered by 2.7 rather than separately: a card kept for the master against one pool shared by both
cards, and workers on a smaller model than the master. Both are placements a deployment may choose, never a fixed
arrangement. The master on the 5060 Ti with agents of a smaller model on the 4070 is the placement to aim for on a
machine with two devices (14.2, *current thinking*). It is still one that deployment makes, and makes again.

### 4.4 The workspace graph as the demand (*current thinking*, 2.8; long-term)

Deployment tracks the person's context in their workspace graph (`../Apps/Assistant/AssistantWorkspaceNodes.md`), at all times.
*Proposed:* the graph is where demand is read -- a project node that is active, has work queued or
needs a long context draws compute toward it; a quiet branch lets its intelligences park or move to smaller models --
and the supervisor's sweep over the nodes (`MilaVision.md` 9.3 and 1.2) is a natural place to read it. It is many
steps away: the north star, not the next step.

## 5. The deployment agent (*current thinking*, 2.5)

An agent may take on deployment. Today's planner decides one model's plan once, from one reading of memory, and
a load executes it (`../Deployment/Deployment.md` 3.2); re-planning during generation and two models sharing devices are its
non-goals (section 13).

How the agent and the planner divide the work is open (9.2). Two ways (*proposed*):

1. **The agent sets goals, the planner solves:** the agent states the intelligences wanted, their roles and their
   priorities; the planner places them exactly, from measurements.
2. **The agent places, the planner checks:** the agent reasons about placement itself; the planner confirms that it
   fits and prices it.

*Proposed* (2026-12-25), for the agents a master starts: the first way. The master names the work, and the planner
decides how many agents run, where, and on which model (14.3).

Either way the planner's rule stands: a plan is decided from one reading and a load executes it without deciding
again. What changes is that a plan is made again on events (4.3), and covers several intelligences at once.

## 6. What batching asks of the library

### 6.1 What the code has today (read at `0.21.0-dev+222`, `25d6006`)

- **The batch axis is already there, from training.** `CudaGroupedQueryAttentionOp` and `CudaRopeOp` take `B` from
  their input shapes, the cache is laid out `[batch, KV heads, rows, head size]` (`../Dnn/Quantization/KvCache/KvCacheGrowth.md` 2.2),
  and a decode attention block owns one (KV head, split, batch) (`../Dnn/Components/Attention/GQA/GqaDecodeAttention.md`). This is what
  2.1 rests on.
- **What is single is the position.** A decode step reads one device `int` for its position and one cached length
  for every layer (`../Dnn/Compute/DecodeGraph.md` 4.1 and 4.3), so every row of a batch would be at the same position. Agents
  are not: each is at its own.
- **Linear decodes up to eight rows, reading each weight once.** `CudaLinearOp::decode` and `MetalLinearOp::decode`,
  built for drafting, take 1 to 8 rows (`kDecodeRowsMaximum`), and each row equals its one-row decode to FP32 rounding,
  not bit for bit. A wider batch takes more than one call. `forward()` still changes path at two rows, to the GEMM paths
  prefill uses, and for FP4 weights to the FP8-activation GEMM, whose activations are quantized
  (`../Dnn/Components/Linear/Fp8ActivationPrefill.md`). So a batch decodes through `decode`, and 9.5 becomes a question of rounding.
- **Several tokens a step is one sequence's.** What drafting built decodes several tokens of one conversation, and
  refuses them for more than one: `CudaGqaOp::decodeSelected`, `GemmaTransformer::decodeTokens` and
  `Qwen4Transformer::decodeTokens`, with the convolution, the DeltaNet rule, the sparse attention indexer and the n-gram
  embedding under it. So a sequence in a batch of several does not draft. One token for each of several sequences is not
  refused, and is correct (14.6).
- **Sampling already takes rows.** `enqueueRowsOnDevice` samples the first `rows` rows, one uniform each
  (`../Dnn/Samplers/TokenSampling.md`, for drafting). A reply's held token, draws and presence flags are per reply today.
- **Expert copies use the cache rows nobody has reached** (`../Dnn/Models/Qwen4/Qwen4-MoE.md` 6.1). On the 5060 Ti at a context of
  262,144 there is room for about 38 copies a layer behind 8,192 tokens, and none behind a full cache. The claim that
  closes a slot gives one row count for the whole network, so agents of different lengths need a claim each.

### 6.2 The kernel work (*proposed*)

| Piece | What batching asks | Size |
|---|---|---|
| Linear, RMSNorm, SwiGLU, the head | More rows, one per sequence | Small: `Linear::decode` takes eight (6.1), and a wider batch is several calls |
| RoPE and the cache write | A position per sequence, not one | Moderate |
| Decode attention | Each sequence reads its own cache to its own length; with a paged cache, a block table per sequence | The real kernel work |
| Qwen 4's sparse attention | An index and a selection per sequence: the indexer's compressed keys, its open block, up to 2,051 keys a query. Paged, both the index and the keys it selects go through the block table | Real, and only Qwen 4's |
| Qwen 4's n-gram embedding | Its rows are read on the host before each step, a set per sequence | Small |
| Expert copies | A claim per sequence; with pages, copies in free pages rather than past one length | Moderate |
| Decode replay | A recording per batch size, positions and lengths on the device per sequence (`../Dnn/Compute/DecodeGraph.md`) | Moderate |
| Outside the kernels | A scheduler choosing who steps together, per-sequence sampling and stop handling, a cache allocator | The library's new piece |

The design for fixed caches is `../Dnn/Quantization/KvCache/SequencePlaces.md`; the paged column of the table comes after it. Every piece on
CUDA and Metal: the three platforms have the same features (CLAUDE.md).

### 6.3 What does not page

Gemma's sliding layers keep a ring per sequence (`../Dnn/Quantization/KvCache/SlidingWindowKvCache.md`), the DeltaNet layers of Qwen 3.8 and
Qwen 4 a recurrent state per sequence, and a drafter its own. Each is a fixed size per sequence, so it batches, but it
does not split into blocks. `../Apps/Assistant/AssistantMasterSession.md` 8.4 already asks what they become under paging; the same
question stands here.

## 7. Where it succeeds and where it fails, by arithmetic

This is arithmetic from figures in other specs, to show where the limits fall. The one batch of agents measured since is
Qwen 4's (14.6).

### 7.1 What a step reads

`../Dnn/Quantization/Quantization.md` (*Where compression buys speed*) gives a decode step's bytes as the weights once plus every live
cache row once, and *measured* that this predicts Mila's decode within a few percent at batch 1 on the 5060 Ti. With
B sequences the weights are still read once and the cache rows B times.

Gemma 4 12B Q4_0, each sequence at 8,192 positions, inputs from `../Dnn/Quantization/Quantization.md`: weights 7.1 GB a step; the
sliding layers 335 MB a sequence past 1,024 positions; the global layers 16 KiB a position, so about 134 MB a sequence
at 8,192. (*Corrected 2026-12-25* from 8 KiB. `../Dnn/Quantization/Quantization.md` counts a layer whose keys are its values once, but
the cache holds both until `../Dnn/Components/Attention/GQA/RopeInAttention.md` is built, and the saved states measured in
`../Apps/Assistant/AssistantMasterSession.md` 8.4 grow by 16 KiB a position.)

| Sequences | Bytes a step | Step time against one sequence | Tokens a step against one sequence |
|---|---|---|---|
| 1 | about 7.6 GB | 1.0x | 1x |
| 8 | about 10.9 GB | about 1.4x | 8x |
| 16 | about 14.6 GB | about 1.9x | 16x |

*Arithmetic*, assuming the step stays bandwidth-bound at batch 1's kernel efficiency, which per-sequence attention may
not keep. Read this way, eight sequences give about 5.6 times the tokens, and each runs at about 70% of its speed alone.
That ratio, not memory, is what a decode-speed floor caps (4.1).

### 7.2 How many fit

The process can use about 15,168 MiB of the 5060 Ti (`../Dnn/Quantization/KvCache/TieredKvCache.md` 1, *measured* 2026-10-15). Less Gemma 4
12B Q4_0's weights, about 8 GB is left. Each sequence holds a ring of about 0.34 GB (`../Dnn/Quantization/KvCache/SlidingWindowKvCache.md`), or
about 0.67 GB with a 1,024-row prefill chunk (`../Apps/Assistant/AssistantMasterSession.md` 8.2), and about 0.13 GB of global
cache at 8,192 positions (the same table). So roughly **10 to 17 sequences** resident at 8K, before scratch, the
drafter and the display's share. *Arithmetic.*

So thousands of agents can exist only as parked states, in host memory (about 0.8 GB each at 8K, *measured*,
`../Apps/Assistant/AssistantMasterSession.md` 8.4) or later on disk (13.5); tens step at once on one card. Where it fails first is
host memory for parked states and the device memory each live ring holds, not the batch's step time.

### 7.3 Qwen 4, several rows a step

Qwen 4 gains less, because its experts are not read once for the whole batch: each row chooses its own, and those in host
memory cross the link. The nearest measurement is drafting's check of several tokens at once
(`../Dnn/Models/Qwen4/Qwen4-MoE.md` 9.7: 5060 Ti, context 262,144, FP8 cache, BF16 dense layers, 84 experts a layer on the card,
replayed). The other columns are *arithmetic* from it, and the last two take the dense layers at Q8_0, by 9.2's kernel
times for the same rows.

| Rows | A step, *measured* | Tokens against one row | Each row's speed | Tokens, Q8_0 dense | Each row's speed, Q8_0 dense |
|---|---|---|---|---|---|
| 1 | 19.3 ms | 1x | 100% | 1x | 100% |
| 2 | 24.8 ms | 1.6x | 78% | 1.4x | 71% |
| 4 | 33.6 ms | 2.3x | 57% | 2.0x | 49% |
| 8 | 49.4 ms | 3.1x | 39% | 2.6x | 32% |

- **Those rows are consecutive tokens of one reply.** Separate agents may share fewer experts, which would cost more, and
  each reads its own cache. Only the batch itself will say.
- **Q8_0 dense layers gain less from a batch,** since the part that is read once is smaller, though each figure starts
  from a faster single row. They also leave room for more experts on the card, which the last two columns leave out.
- **One agent alone drafts, and a batch does not** (6.1): 107 tokens/s with the head against 79 without (*measured*, Q8_0
  dense, 14.6). So turn-taking is about 1.35x one undrafted row, and it is what a batch has to beat.
- **Measured since, with separate agents** (14.6): 1.5x, 2.2x and 2.7x one undrafted row at 2, 4 and 8.

### 7.4 How many Gemma 4 12B agents the 4070 holds

*Arithmetic.* `../Dnn/Core/Components/MemoryFootprint.md` 11.9 has the model on the 4070 at a context of 131,072: 10.12 GiB with a 64-row
prefill chunk, 10.78 with 1,024 rows, of 10.85 GiB free. Without that one sequence's cache it is about 7.8 and 8.2 GiB.
Less 0.31 GiB for the cut Windows makes on the card that drives the display (*measured*, there) and 0.3 to 0.4 for
rounding, about 2.3 to 2.5 GB is left for sequences. Each holds a ring of 0.36 GB with the short chunk or 0.67 with the
long one, and an FP8 global cache of 0.27 GB at 32,768 positions or 0.07 at 8,192:

| Each agent's context | 64-row chunk | 1,024-row chunk |
|---|---|---|
| 8,192 | 5 agents | 3 |
| 32,768 | 4 agents | 2 |

The four at 32,768 fit with nothing to spare. So this card would run a few agents at a time, and the rest are parked. By
7.1's reckoning four of them at 32,768 give about 3.2 times one agent's tokens. The short chunk buys agents with slower
reading. The weight arena (`../Dnn/Core/Components/MemoryFootprint.md` 11.8.1) has since taken back some of the rounding, and storing Gemma's
keys once (`../Dnn/Components/Attention/GQA/RopeInAttention.md`) would halve the global cache.

## 8. A ladder towards it (*proposed*, not decided; reordered 2026-12-25)

Each step useful on its own, and none closes off the last:

1. **Measure batched decode against taking turns** (14.5): two, four and eight agents, fixed caches, all at the same
   depth, so that neither a position per sequence nor paging is needed yet. The 2026-12-14 rule
   (`../Apps/Assistant/AssistantMasterSession.md` 8.4) stands: what follows is built only if this shows that turns are not enough.
2. **A position and a length for each sequence,** in Gemma 4 and Qwen 4, on CUDA and Metal, still with a fixed cache
   each. This is the first step that runs real agents, and it serves both devices.
3. **A scheduler** (`../Agents/Scheduler.md`, draft), with a priority for each agent and parking for those that wait. It comes
   before paging, since without it no application reaches the batch.
4. **A cache shared by many sequences,** paged, on Qwen 4 first (14.2).
5. **Deployment decided again on events** (4.3): the person arriving or leaving, workers starting, a cache filling,
   a device added.
6. **Deployment that follows the workspace graph** (4.4).

Steps 1 to 4 are library work.

## 9. Open

1. **The master's decode-speed floor.** *Answered 2026-12-26:* there is none to set. Agents that share its device are preempted
   while the person needs it, and add at most 50 ms to its first token (`../Agents/Scheduler.md` 2.6).
2. **The deployment agent and the planner:** the agent sets goals and the planner solves placement, or the agent
   places and the planner checks (5). Asked, not answered. *Proposed* for the agents a master starts: the master names
   the work and the planner solves (14.3).
3. **What switches interactive and procedural:** the window's active and background signals, the master handing off
   work, or the deployment decision (4.2).
4. **Where paging comes:** *proposed*, after the measurement, per-sequence positions and the scheduler, and on Qwen 4
   first (8). What the rings and recurrent states become (6.3) stays open.
5. **What a batched sequence is tested against,** since it matches its batch-1 run to FP32 rounding and not bit for bit
   (6.1). The saved state's test, tokens identical to the run never parked (`../Apps/Assistant/AssistantMasterSession.md` 8.4),
   holds only within one batch width.
6. **How this note joins the specs it overlaps** (section 10). *Answered in part, 2026-12-25:* 10.1 lists those brought
   in line; the others change with the step that needs them.

Added in round 2 (2026-12-19, section 13):

7. **Which model is the supervisor,** on the dev machine and on a person's machine, and whether it can be the same
   model as the master (13.1, 13.3). On the dev machine Qwen 4 35B-A3B, with expert caching, is the first candidate
   for the supervisor and a candidate for the master; it is built general purpose, and its role is measured
   (`../Dnn/Models/Qwen4/Qwen4-MoE.md` 1). *Current thinking* since 2026-12-25: Qwen 4 is the interactive master there (14.2). If it
   is also the supervisor, one model fills both roles at different times. Gemma 4 26B-A4B runs whole on the 5060 Ti
   today (`../Dnn/Models/Gemma/Gemma4Experts.md` for what a split would add there). A person's machine stays open.
8. **When the master takes its card back:** at once, parking the supervisor mid-step, or when the supervisor's
   current step ends. The supervisor can be interrupted (13.1); when is open.
9. **Whether the supervisor works in small steps** that each record their result in the workspace graph (13.4).
   Asked, not answered.
10. **Whether a disk tier comes, and when:** `../Apps/Assistant/AssistantMasterSession.md` 8.2's decision (2026-12-14) is that
    spilling to disk waits for 8.4's measurements. Also unmeasured: the drive's read and write rates, and the context
    length below which re-prefill is cheaper than a disk round trip (13.4).
11. **Whether a parked state outlives the process.** 8.2 says no ("Only for the life of the process"); a disk tier
    that survives restarts would need the matching 8.2 avoids (13.5).
12. **Experts in host memory:** whether ~12.8 GB of pinned host memory is available on Windows beside the app, how
    prefill runs when the bank is not on the card, and routing locality (`../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8) (13.3).
13. **The machine profile:** which inputs the deployment decision reads, how each is measured, and when it is
    measured again (13.3).

14. **Whether an NVFP4 cache helps a card of workers** (added 2026-12-22, *proposed*). Both `PerTokenKvFp8` and NVFP4
    keep a token's scales with its own rows, so either pages. What NVFP4 saves depends on the state that does not page
    (6.3). One worker at 32,768 positions, *arithmetic*, nothing measured:

    | Model | State that does not page | Paged cache, BF16 / FP8 / NVFP4 | Workers in the same memory, NVFP4 over FP8 |
    |---|---|---|---|
    | Gemma 4 12B | 335 MB ring | 537 / 271 / 151 MB | about 1.2x |
    | Qwen 4 35B-A3B | 63 MB DeltaNet | 671 / 341 / 188 MB | about 1.6x |

    *Corrected 2026-12-25:* Gemma's row had its global cache at half its size (7.1).

    To measure: its cost to quality (`../Dnn/Models/Qwen4/Qwen4-MoE.md` 9.9 has the divergence at 64K), and a batched step's time
    with each cache, which needs section 8's step 1 first.

Added in round 3 (2026-12-25, section 14):

15. **How large a gain is enough** for step 1 to lead to step 2 (14.5), beyond winning over turns that draft.
16. **Whether Gemma 4 12B does an agent's work well enough,** and how much of the master's time checking it takes (14.4).
17. **Whether agents run on Qwen 4 on the main device too,** beside those on the second, while the person is away (14.2).

## 10. Overlaps and conflicts with existing specs

Read on `dev` at `ae6378e`. Each row says what the spec said then and what would change when the two are brought together;
10.1 lists what has been.

| Spec | What it says now | Relation | Text that would change |
|---|---|---|---|
| `../Apps/Assistant/AssistantMasterSession.md` 4, 8.3, 8.4, 10 | One model, one cache taken in turns; the master preempts and a worker is parked at a pause point; "Paging -- fixed blocks, a block table per sequence ..., batched decode -- comes only if these measurements show one cache taken in turns is not enough (decided 2026-12-14)"; phase 4 paging only if measured | **Conflict.** 2.1 and 2.2 put batching first and park only when the device is full; the 2026-12-14 decision put it after measurements. Saved state, `SharedModel` and `First`/`WhenIdle` carry over as parking and priority | 4's diagram line "The master preempts; a parked session's state is saved and restored"; 8.3's first bullet; 8.4's closing paragraph on paging; 10's phase 4. *Proposed 2026-12-25:* the 2026-12-14 decision stands, and section 8's step 1 is its measurement |
| `../Dnn/Compute/Compute.md` 5 | "Mila targets B=1 for decode (single-user local inference). Batch > 1 is not a current architectural requirement." | **Conflict.** One local person, many sequences (2.3) | The *Batch size* paragraph: batch > 1 for one person's agents |
| `../Deployment/Deployment.md` 2, 3.2, 13 | Batch "fixed at 1, not a knob ... never decided"; a plan decided once and executed; non-goals "Re-planning during generation" and "Two models sharing devices in one process" | **Conflict and extension.** Batch width becomes a deployment decision (4.3); deployment is decided again on events and covers several intelligences (2.7, 5) | Section 2's *Batch* row and the sentence after it; section 13's two non-goals (the second already reversed by `Direction/Direction.md` 6.5) |
| `../Deployment/Deployment.md` 12.1, 12.10 | The caller naming a base model (direction); desktop and dedicated budgets, active and background holds | **Overlap.** Choosing a model per intelligence, and the two modes' switch (4.2) | 12.10's holds would gain the interactive and procedural modes, if taken |
| `Direction/Direction.md` 6.5, 6.6, 9 | Two agents in one process planned jointly; all the compute the machine has, planned "the way the planner judges best"; non-goal "Serving many users: batching, scheduling, multi-tenancy" | **Overlap** with 6.5 and 6.6, which this note extends from two agents to many. **Conflict in wording** with 9: batching and scheduling for one person's agents are now wanted; serving many users stays out | 9's bullet, to keep "serving many users" and drop batching and scheduling from it; 6.5's success line |
| `Direction/MilaVision.md` 1.2, 9.1, 9 | "On the 16 GB reference card one model takes each node's part in turn (9.1), so the collective is shared time, not agents running side by side" (*proposed*); several models "an extra for larger machines, never something Mila depends on"; the table row *Several streams over one model* | **Conflict** with 1.2's proposal: agents step side by side in one batch. **Overlap** with 9.1: a second model is one placement a deployment may choose | 1.2's bullet on the root's intelligence; 9.1's *Several models at once*; the *Several streams* row |
| `../Dnn/Core/Generation/PromptCaching.md` 3, 6 | "Multi-session paged caching (vLLM-style radix trees) remains out of scope"; deferred | **Overlap.** Step 4 of the ladder is that cache | 3's bullet and 6's *Deferred* line, once step 4 is taken |
| `../Dnn/Quantization/KvCache/TieredKvCache.md` | One cache over device and pinned host memory, for one context too long for the device | **Overlap.** Parking puts whole sequences in host memory; the tiered cache puts part of one there. Both price pinned memory | Its area line, to say whose host memory is whose |
| `../Dnn/Quantization/KvCache/KvCacheGrowth.md` | Parked: reserve at the plan's context, commit as it fills | **Overlap.** A paged cache shared by many sequences is another answer to the same memory | Its status, if paging comes first |
| `../Dnn/Quantization/KvCache/SlidingWindowKvCache.md` | A ring per network | **Overlap.** A ring per sequence, which does not page (6.3) | Its sizing, per sequence |
| `../Dnn/Compute/DecodeGraph.md` 4.1, 4.3 | One device position and one cached length for every layer | **Conflict** with per-sequence positions | 4.1 and 4.3: a position and a length per sequence; a recording per batch size |
| `../Dnn/Components/Attention/GQA/GqaDecodeAttention.md` | Blocks own (KV head, split, batch); splits fill whole waves of KV heads x batch | **Overlap.** The grid has the axis; per-sequence lengths and a block table do not exist | Its scope: per-sequence lengths, then paged reads |
| `../Dnn/Samplers/TokenSampling.md` | Rows sampled together for drafting; a reply's penalty and held token per reply | **Overlap.** Rows become sequences, each with its own reply state | The *Rows* section |
| `../Dnn/Components/Linear/Fp8ActivationPrefill.md` | The FP8-activation GEMM for more than one row of FP4 weights | **None** since `Linear::decode` takes eight rows (6.1): a batched decode does not run this path | None |
| `../Deployment/LayerSplit.md` 2, 3.6, 13 | "What it does not buy is decode speed. At batch 1 ..."; concurrent decode rejected "only if MIS ever serves concurrent requests" | **Overlap.** With batches, a split's stages can overlap, and two cards can hold two batches instead of one split model | 3.6's *Concurrent decode*, 13's non-goal |
| `../Dnn/Components/FFN/FfnAndMoE.md` 13, `../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` | Expert parallelism out of scope at batch 1 | **Overlap.** Gemma 4 26B-A4B's routing differs by row, so a batch of sequences reads more experts a step (reasoning, not measured); unpriced | None until measured |
| `../Dnn/Models/Gemma/Gemma4Mtp.md` 7 | Non-goal: "Batch above 1" | **Conflict** if drafting and batching are to run together | Section 7, or a statement that a batched sequence does not draft |
| `../Agents/AgentTasks.md` 3 | "Mila has no scheduler and no timers: serving many and scheduling are non-goals (`Direction.md` 9)" | **Conflict.** A scheduler is step 3 of the ladder | The `run` bullet's sentence on the scheduler |
| `../Dnn/Core/Components/MemoryFootprint.md`, `../Deployment/ModelSelection.md` | Pricing one model at batch 1; ranking models for a use case | **Overlap.** Pricing a batch's width and choosing a model per intelligence (4.3) | Their batch-1 examples, when a batch is priced |
| `../Notebooks/DeviceAssumptions.md` | Device choice is the planner's; `withDevice` becomes the allowed devices | **Consistent.** Nothing fixed (2.7) is the same rule | None |
| `../Apps/Assistant/AssistantWorkspaceNodes.md`, `MilaVision.md` 9.3 | The workspace as nodes; the supervisor over them | **Overlap.** The graph as demand (4.4) | None yet: long term |
| `../Apps/Assistant/AssistantMasterSession.md` 8.2 *(round 2)* | Parked state in pinned host memory; "Spilling to disk waits for 8.4's measurements"; "Only for the life of the process" | **Extension** pending measurements: a disk tier for parked state (13.5). **Conflict** with the proposal that a parked supervisor survives restarts (13.4) | 8.2's *Where it goes* and *Only for the life of the process* bullets, if a disk tier is taken |
| `../Apps/Assistant/AssistantMasterSession.md` 6 *(round 2)* | The supervisor comes later, designed on its own; a "meta" master over the workspace | **Overlap.** Section 13 is the first placement thinking for it: what model, on which device, and how it yields | Section 6, when the supervisor is designed |
| `../Dnn/Quantization/KvCache/TieredKvCache.md` 6, 6a *(round 2)* | Two tiers, device and pinned host, for one context too long for the device; not eviction, not a whole cache in host memory; FlexGen's GPU, CPU and disk named only as prior work | **Extension.** A third tier, below host memory, holding whole parked sequences, not part of one context (13.5) | Its area line and section 6's *Not this* list, to say which spec owns a disk tier |
| `../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8 *(round 2)* | Expert residency an open design axis; streaming every active expert caps decode near 39 tok/s on the 5060 Ti; decode-only; routing locality unknown | **Overlap.** The supervisor is the first use where nobody waits on decode, so a streamed ceiling may be acceptable (13.3) | Section 8's framing, to name the supervisor as a use |
| `../Deployment/LayerSplit.md` 2 *(round 2)* | "A split does not reach the 100B+ MoE class, which needs expert weights in host memory; 32 GB of host RAM rules that out on this machine" | **Consistent.** It sets the supervisor's size ceiling on the dev machine (13.3) | None |
| `../Dnn/Models/Qwen4/Qwen4.md` 5 *(round 2)* | Flash-Next fits no consumer card; "a reason to port the 27B and not the preview" | **Overlap.** Qwen 4's MoE as a supervisor depends on the 27B (13.1, 13.3) | None until the 27B checkpoint |
| `MilaVision.md` 9.3 *(round 2)* | A supervisor scheduled over the workspace; reads journals | **Overlap.** Section 13 adds its model, placement and interruption | 9.3, a line on where the supervisor runs |
| `../Deployment/Deployment.md` 12.10, `../Deployment/ModelSelection.md` *(round 2)* | Desktop and dedicated budgets, active and background holds; ranking models for a use case | **Overlap.** A machine profile as deployment input, and a supervisor model chosen per machine (13.3) | When the profile is specified |
| `../Dnn/Core/Generation/PromptCaching.md` *(round 2)* | Prefix reuse across turns | **Overlap.** It is what drop and rebuild recovers on resume (13.4) | None |
| `../../BACKLOG.md`, *A second model on a computer with room for one does no work* | A second model resident for background work where the machine has room | **Overlap.** One placement a deployment may choose (4.3) | Its wording, if placement becomes deployment's |

### 10.1 Brought in line, 2026-12-25

| Spec | What changed |
|---|---|
| `../Apps/Assistant/AssistantMasterSession.md` 4.3, 8.4, 10 | Where a worker runs is deployment's; the paging paragraph names step 1 as its measurement; phase 4 is batching, then paging |
| `../Dnn/Models/Qwen4/Qwen4-MoE.md` 1, 3, 6.1 | Its place as the interactive master, and as several agents where there is one device; agents take the room the expert copies use |
| `../Dnn/Compute/Compute.md` 5 | A batch of one person's agents is a direction, no longer ruled out |
| `../Deployment/Deployment.md` 2, 13 | Batch width would become a deployment decision; two models at once, and planning again on events, are directions |
| `Direction/Direction.md` 9 | Accounts, quotas and keeping users apart stay a non-goal; batching and scheduling serve whoever calls |
| `MilaVision.md` 1.2 and its table | The nodes' agents may run side by side once a batch is built |
| `../Agents/AgentTasks.md` 3 | A task has no scheduler; one for agents that share a model is direction |
| `../Dnn/Core/Generation/PromptCaching.md` 3, 6 | Many sessions in one paged cache is step 4 here |
| `../Dnn/Models/Gemma/Gemma4Mtp.md` 7, `../Deployment/LayerSplit.md` 3.6 | Drafting stays one sequence's; a batch of agents is the other case where split stages could overlap |

Not changed, because nothing in them is wrong until step 2 or 4 is built: `../Dnn/Compute/DecodeGraph.md`, `../Dnn/Components/Attention/GQA/GqaDecodeAttention.md`,
`../Dnn/Samplers/TokenSampling.md`, `../Dnn/Quantization/KvCache/SlidingWindowKvCache.md`, `../Dnn/Quantization/KvCache/TieredKvCache.md`, `../Dnn/Quantization/KvCache/KvCacheGrowth.md` and the pricing
specs. `../Dnn/Quantization/Quantization.md`'s 8 KiB a position for Gemma 4 12B (7.1) is left for a correction of its own.

## 11. Not in this note

- Accounts, quotas and keeping users apart (`Direction/Direction.md` 9). Mila Assistant serves one local person (2.3), and the
  inference server serves whatever harness calls it, telling none apart (`../Agents/Scheduler.md`).
- A design for the deployment agent or the paged cache: each is its own spec when scheduled. The scheduler has one, a draft.
- Backend virtualization (one binary choosing CUDA or Metal at run time, a logical device over several real ones, a
  device interface for new backends): not settled here.

## 12. Relationship to other specs

- `MilaVision.md` -- what this builds towards; 9.1 and 9.3 are its nearest sections.
- `../Apps/Assistant/AssistantMasterSession.md` -- the master, workers, saved state and `SharedModel` this extends.
- `../Deployment/Deployment.md`, `../Deployment/LayerSplit.md`, `../Dnn/Core/Components/MemoryFootprint.md`, `../Deployment/ModelSelection.md` -- the planner,
  placement and pricing a deployment decision would use.
- `Direction/Direction.md` 6.5 and 6.6 -- composition and all the compute the machine has.
- `../Dnn/Quantization/KvCache/TieredKvCache.md`, `../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8, `../Dnn/Models/Qwen4/Qwen4.md` -- the host tier, expert residency and the MoE
  models section 13 builds on.
- `../Dnn/Models/Qwen4/Qwen4-MoE.md` 6.1, 9.2 and 9.7 -- the master's model: its expert copies, and the timings section 7.3 rests on.
- Section 10 for the rest.

## 13. Round 2 (2026-12-19): the supervisor, experts in host memory and a disk tier

The marks are the same as the rest of this note. Read against `dev` at `ae6378e`.

### 13.1 The direction

1. **Larger MoE models for work nobody waits on** (*current thinking*): non-interactive agent tasks, the Mila
   supervisor first among them.
2. **Two roles** (*decided*, as roles; which model fills each is open, 9.7): the master, the most responsive model
   for interactive use; the supervisor, larger, smarter and slower, non-interactive and scheduled.
3. **The person's machine is an input to deployment** (*current thinking*, the same rule as 4.3): the development
   machine has 32 GB of host memory, and Mila Assistant has to understand each person's machine, another deployment
   decision.
4. **The models in hand:** Gemma 4 26B-A4B is built and is an MoE, top 8 of 128 experts (`../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md`);
   Qwen 4 35B-A3B has MoE on every layer and runs on CUDA (`../Dnn/Models/Qwen4/Qwen4-MoE.md`). Qwen 3.8 27B, dense, is
   deprecated (2026-12-27); Qwen 4 27B, which replaces it, has no official release yet.
5. **The supervisor yields to the person** (*current thinking*): the person using the master interactively can
   interrupt it.
6. **Park it on the SSD** (*current thinking*), weighed in 13.4.
7. **No disk tier so far**, confirmed in 13.2.

### 13.2 What the specs say about a disk tier

No spec designs one. The nearest text:

- `../Apps/Assistant/AssistantMasterSession.md` 8.2: a parked state goes to pinned host memory on CUDA, or to pageable memory on
  the Mac. "**Spilling to disk waits for 8.4's measurements**: the planner's budget for it needs
  numbers that do not exist yet." And a state lives "Only for the life of the process", so nothing is matched to the
  weights, template and prompt across launches.
- `../Dnn/Quantization/KvCache/TieredKvCache.md`: two tiers, pinned host and device, for one context too long for the device. Its section 6
  rules out eviction and a whole cache in host memory; section 6a names FlexGen's GPU, CPU and disk tiers only as prior
  work.
- `../Dnn/Core/Components/MemoryFootprint.md`: "The spill is to system RAM over PCIe, not to disk" -- the driver's spill, not a tier.
- `Direction/Direction.md` 6.4 and `MilaVision.md`'s *Saved sessions* row ("Resume with no prefill") name no medium.
- This note's 7.2 says thousands of sequences live only as parked states, "in host memory ... or later on disk".

So a disk tier would be new, and 8.2's decision that it waits for measurements stands; this round does not change it.

### 13.3 Where the supervisor runs (*proposed*, not taken up)

- **Three roles:** the master for speed, workers for volume, the supervisor for judgment on a schedule.
- **It runs while the person is away and borrows the master's card;** when they come back the master takes the card
  and the supervisor is parked. Whether at once or at the end of the supervisor's step is open (9.8).
- **Experts in host memory, the rest on the card,** for an MoE too large for the card it is given: the expert bank in
  pinned host memory, attention and the shared layers on the device. `../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8 has already priced
  this and names what is unknown: streaming helps decode only, a prefill chunk touches nearly every expert, routing
  locality is unmeasured, and the router's serial dependency closes the prefetch window.
- **A machine profile as an input to the deployment decision:** device memory and free host memory, each card's link,
  and a short measured probe of tokens a second, at install and when the hardware changes. `../Deployment/LayerSplit.md` 2 has the
  5060 Ti at PCIe Gen5 x8, ~24 GB/s from host (*measured*), and the 4070 at Gen4
  x4 through the chipset, ~6.5 GB/s (*measured*). So the 5060 Ti is the better home for streamed
  experts.

What the dev machine allows (*arithmetic*, inputs named; nothing here is measured as a whole):

| Case | Inputs | Result |
|---|---|---|
| Gemma 4 26B-A4B's expert bank in host memory | 128 experts x 5,947,392 parameters x 30 layers (`../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8) at 4.5 bits a weight | ~22.8B parameters, ~12.8 GB; leaves ~19 GB of the 32 GB before Windows, the app and any parked state |
| The whole of it on the 5060 Ti | 13.54 GiB at FP4 (`../Deployment/LayerSplit.md`) against 16,311 MiB | Fits, with ~2.4 GiB left for cache and workspace; but then the master is not on that card |
| Every active expert streamed, on the 5060 Ti | ~0.80 GB a token (`../Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 8) over ~24 GB/s | ~33 ms a token, a ceiling of ~30 tok/s before compute (section 8 gives ~39 tok/s at the link's nominal 31.5 GB/s) |
| The same on the 4070 | ~0.80 GB a token over ~6.5 GB/s | ~123 ms a token, a ceiling of ~8 tok/s before compute |
| Qwen 4 Flash-Next | Expert bank 68 GB at 4.5 bits (`../Dnn/Models/Qwen4/Qwen4.md` 5) | More than the 32 GB of host memory; does not run on this machine with experts in host memory |

So on the dev machine "bigger" ends near the 26B to 27B class on one card, or about 45B to 60B split over both
(`../Deployment/LayerSplit.md`, *derived*), which matches LayerSplit's line on the 100B+ MoE class. Gemma 4 26B-A4B needs no
offload on the 5060 Ti alone; experts in host memory matter when the master holds that card, on the 4070, or on a
person's smaller card. Which model the supervisor is on each machine is a deployment decision (13.1.3, 9.7).

### 13.4 What an interruption costs (*proposed*, not taken up)

- **Park, or drop and rebuild.** Parking saves the state and resumes where it stopped. Dropping discards the cache
  and prefills again on resume, with prefix reuse (`../Dnn/Core/Generation/PromptCaching.md`) recovering what is shared. Parked in host
  memory, the supervisor's state competes with the experts for the same 32 GB.
- **Disk as the default for a long supervisor context,** drop and rebuild only for a short one, where prefill is
  cheaper than a disk round trip. The reasons: with experts in host memory a prefill streams nearly the whole
  bank (13.3), so restoring beats rebuilding; host memory stays with the experts; and a parked state on disk could
  outlive a restart, which suits scheduled work. That last reason conflicts with 8.2 (9.11). A few GB of cache should read back from an
  NVMe drive in a second or two, and wear should not be a concern; neither is measured on the dev machine (9.10).
- **The handoff:** copy the state off the device first, so the master has its card at once, then write it to disk in
  the background. For scale: a 768 MB state of Gemma 4 12B at 8,192 positions restores in 34 ms on the 5060 Ti
  (*measured*, quoted in 4.1); the copy out is of the same size. A small pinned staging buffer, as proposed, lets the device copy finish only as fast as the
  writer drains it, unless the state first lands whole in host memory; which of the two is open.
- **Small recorded steps:** the supervisor works in steps that each record their result in the workspace graph, so an
  interruption loses one step at most, and after a long gap the next step can start fresh instead of resuming.
  Asked, not answered (9.9).

### 13.5 The shape of a disk tier (*proposed*, not taken up)

- **What it holds:** whole parked sequences, each written as one contiguous file, not pages, so reads and writes stay
  sequential.
- **When it is used:** a deployment move, such as the supervisor yielding to the master, or a host tier that is full.
- **What it needs:** a staging buffer in pinned memory, a writer that runs in the background, and a record of where
  each parked sequence lives (the workspace graph is a candidate).
- **Where it sits:** below the tiers that exist, device and pinned host (`../Dnn/Quantization/KvCache/TieredKvCache.md`,
  `../Apps/Assistant/AssistantMasterSession.md` 8.2).
- **What it reopens:** a file that outlives the process has to be matched to the weights, template and prompt that
  made it, which 8.2's "Only for the life of the process" was written to avoid (9.11).

## 14. Round 3 (2026-12-25): the master on the main device, agents beside it

Read against `dev` at `0.21.0-dev+222` (`25d6006`).

### 14.1 The direction

1. **The master runs on the main device, and its agents run a smaller dense model on another** (*current thinking*), Gemma
   4 the likely one.
2. **With one device, most agent work is non-interactive and scheduled, over a paged cache** (*current thinking*). Paging
   belongs to the master that runs when nobody is waiting, not to the smaller model's agents.
3. **The assistant's interactive mode is part of the design, on one device and on several** (*current thinking*). The
   master may run agents in parallel when it judges that best.

### 14.2 The arrangements

| Devices | Person there | Person away |
|---|---|---|
| Two | The master, Qwen 4 35B-A3B, has the main device (the 5060 Ti) and drafts. Agents, Gemma 4 12B, are a batch on the other (the 4070) | The same, with the agents' batch as full as it goes. Agents on the main device too is open (9.17) |
| One | The master, alone for most of the time. Its agents have the device whenever the person does not need it (14.3) | A long session, one step after another (`../Apps/Assistant/AssistantMasterSession.md` 4.4). Qwen 4 as several agents in one batch where a plan's steps are independent (below) |

These are what deployment would choose on the development machine (4.3), not fixed roles. A Mac is one device, though the
whole of Qwen 4 has not run on one, so its master is a smaller model today. A wide batch gains less there: against one
row, Qwen 4's dense products cost 3% more for four rows and 35% more for eight at FP16, and 17% and 115% at Q8_0
(*measured* on the M1 Pro, kernels alone, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 9.2).

- **Why Qwen 4 is on the 5060 Ti.** It reads its missing experts from host memory at each step, and that card's link is
  about four times as fast as the 4070's (13.3). Gemma 4 12B fits the 4070 whole and reads nothing over the link as it
  decodes, so the agents should cost the master little. Unmeasured.
- **Agents on the 4070 start with a fixed cache each,** and the idle ones are parked. Paging saves less there: at 32,768
  positions a Gemma agent holds a 335 MB ring that does not page and 271 MB that does (9.14, FP8).
- **On one device the agents are Qwen 4 itself** (*proposed*), not a second model swapped in: a swap loads a model each
  way, and Qwen 4 takes 7.6 s to load (*measured*, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 8). The agents then also share what the
  master has already read, where their prompts start the same way.
- **On one device, one step at a time comes first** (*current thinking*, 2026-12-26). A second agent does not fill time the first
  spends waiting on its tools: over the 102 agent tasks of 2026-12-25 (4,751 s, Hermes, Codex and Claude Code) the model was at
  work 95.3% of the time and tools took 1.6%, the longest wait about 3 s. Of the model's own time with Q8_0 dense layers, writing
  was 91% and reading 7% (*fitted* over 382 requests). Writing is what a batch speeds up, so a batch pays by how much of a long
  job is independent, which is not known. The tasks were short and none built a large program. The inference server is a case
  of its own: there a batch lets two requests go on together, with none chosen first.
- **Paging suits Qwen 4:** at 32,768 positions 63 MB an agent does not page and 341 MB does (9.14, FP8). A cache planned
  for 262,144 tokens is eight agents of 32,768 even with no paging (*arithmetic*). What pages add is agents of unequal
  length, a prompt's start held once, and free pages for expert copies.

### 14.3 The master splits the work, the planner places it (*proposed*)

- **The master names the work.** It decides whether a job is worth splitting and writes each piece's brief, through
  `start_worker` (`../Apps/Assistant/AssistantMasterSession.md` 4.3). It never names a device, a model or a count.
- **The planner answers with what runs:** how many at once, where, on which model, which pieces wait, and what it costs the
  master's reply. This is section 5's first way, and proposes the answer to 9.2 for these agents.
- **Two devices:** agents start whenever the master wants them, up to what the other device holds (7.4), and the person
  can go on talking.
- **One device, the master waiting for its agents:** the batch may fill, since nobody is reading the text as it is
  written. Three or four pieces of like length would be written in between half and two thirds of the time that turns
  take (7.3, *arithmetic*).
- **One device, the person being answered:** the master has the device to itself and drafts; its agents are preempted and go on
  after the reply (*decided* 2026-12-26, `../Agents/Scheduler.md` 2.4 and 6.2).

Only writing gains from a batch. Agents read their prompts one after another, on Qwen 4 at about 3,700 tokens a second
(60,901 tokens, *measured* 2026-12-24, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 8).

### 14.4 What it costs

- **Quality.** A Gemma 4 12B agent may do weaker work than Qwen 4 would, and the master spends its own time checking it.
  Neither is measured (9.16).
- **Reading twice.** Two models cannot share a cache, so Gemma reads again whatever the master has read and the agent needs.
- **More to build.** A position and a length per sequence, in two families, on CUDA and Metal; then, for paging on Qwen 4,
  its sparse attention and the indexer that chooses its keys (6.2).
- **Host memory.** Qwen 4 pins 10.6 GB with Q8_0 dense layers and 12.5 with BF16, and the development machine pins at most
  about 14.75 GiB, 15.8 GB (*measured*, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 8 and 9.2). That leaves 5.2 or 3.3 GB for parked agents.
  A Gemma agent at 32,768 with a BF16 cache parks 1,152 MB (*measured*, `../Apps/Assistant/AssistantMasterSession.md` 8.4), so four
  agents, or two (*arithmetic*).
- **Expert copies, on one device.** Agents fill cache rows that hold copies today (6.1). The copies are worth 74.9 tokens a
  second against 70.4 (*measured*, short prompts, `../Dnn/Models/Qwen4/Qwen4-MoE.md` 6.1), and go as the agents' contexts grow.
- **Drafting, on one device.** A sequence in a batch does not draft (6.1).
- **It pays only when several agents have work at once.** For one agent nothing is gained.

### 14.5 The first step (*measured* for Qwen 4: 14.6)

Two, four and eight agents, decoded as a batch, against the same agents taking turns on `SharedModel` as built, with
drafting on for the turns. Qwen 4 on the 5060 Ti and Gemma 4 12B on the 4070, as many as fit.

- **Prompts of the same length,** so that one position serves the whole batch (6.1) and nothing per sequence is built yet.
  Replies are of a fixed length for the same reason.
- **Different subjects,** since agents on one subject may choose more of the same experts than real ones would.
- **Reported:** tokens a second for the batch and for each agent, how many experts a step reads and how many of them from
  host memory, and the time until the last agent is done, which is what a waiting master sees.
- **Also what it finds missing.** No Qwen 4 test decodes a token for each of several sequences (6.1). Whether every
  operation does so correctly is the step's first result.

If the batch does not win clearly, the design stops here and turns stay, at the cost of this step alone.

### 14.6 What the first step found (*measured* 2026-12-25)

The batch wins from four agents on. Qwen 4 35B-A3B, Q8_0 dense layers, FP8 cache, the 5060 Ti at 262,144 positions in all;
eight prompts of 1,024 tokens on different subjects, 512 tokens written by each agent, the published sampling. The turns
run on `SharedModel` with the draft head, a whole reply each. Two seeds, which agree within 2%
(`mila-agent-batch`, `Lib/Tools/AgentBatch`). The table and the traces are from before the three fixes below, with the tool
working around them; the rates after them follow the fixes. Gemma 4 12B on the 4070 is not measured.

| Agents | Batch, tokens/s | Each agent | Turns, tokens/s | Batch over turns | Last agent done, batch / turns | Agents done on average, batch / turns |
|---|---|---|---|---|---|---|
| 2 | 119 | 60 | 105 | 1.15x | 9.3 / 11.0 s | 9.3 / 8.1 s |
| 4 | 174 | 44 | 105 | 1.65x | 13.0 / 21.8 s | 13.0 / 13.5 s |
| 8 | 215 | 27 | 107 | 2.0x | 21.5 / 43.2 s | 21.5 / 24.3 s |

At two agents the batch is hardly worth having: the last agent is done sooner, but the two on average later. One agent
undrafted writes 79 tokens/s in the same tool.

**Every operation decodes several sequences correctly.** At FP32 each decoded row of 2, 4 and 8 sequences is its sequence's
alone to 1.5e-6. With the experts split, traded and copied behind the decode, a batch is bit for bit the one with every
expert on the card, called and replayed. At BF16 a few rows part from their sequence alone, by up to 0.27 in a logit: the
one looked into was the indexer choosing another block at a tie. Tests: `Qwen4BatchTests`, `Batch_SplitTradedAndCopiedExperts_EachSequenceAsAlone`,
on CUDA. Metal is not tested.

**Three things around the operations were wrong for a batch, and are fixed** (2026-12-25):

- **`prefillFrom` took one sequence.** Past one chunk it read a chunk of a batch as one run of tokens, and the logits it
  returned were the first sequence's rows. `PromptChunks` now cuts a prompt for every family, and at FP32 a batch's prompt
  and its first decoded token are each sequence's alone, for Qwen 4, Gemma, Llama and Qwen on CUDA
  (`Prefill_ReadsEverySequencesOwnChunks`, `Qwen4BatchTests`). Not run on Metal, which takes the same code.
- **`onDecode` ended with the output head's `forward`,** which at two rows is a prefill's product: 43.0 ms a step of eight
  against 38.1 with `Linear::decode`. Qwen 4's final mixer and head now decode; the other families' do not yet.
- **The indexer's keys were sized for the trained 1,048,576 positions.** They are now a quarter of the context, as
  `../Dnn/Models/Qwen4/Qwen4.md` has them, which gives one conversation at 262,144 its 503 MB back (*arithmetic*) as 6 experts a layer.

With the three in: 180 tokens/s at four agents and 231 at eight. One conversation with the draft head goes from 106.9 to
109.9 over the eight prompts, every reply the same tokens as before (seed 1). On the comparison's five prompts it writes
111.3 and 110.5 tokens/s (seeds 1 and 2) where +223 wrote 108.6 and 107.4, and its first token comes after 0.16 s on a short
prompt and 16.5 s on one of 60,901 tokens, as before (all measured, 5060 Ti).

**Greedy replies in a batch and alone** (the real model, eight prompts, 128 tokens each). A batch of four and one of eight,
both with 4,096 rows a prefill chunk, write the same tokens with the same lead of the first choice over the second at every
one, so there the width of a decode step changed nothing. Against one agent alone every reply parts, after 5 to 38 tokens.
The two differ already in the prompt's own logits, before any step is decoded together, and one agent alone parts from itself
as far when only its chunk changes: the lead moves by 0.33 to 0.41 on average between alone and in a batch of eight (48
tokens), and by 0.37 to 0.41 between chunks of 512, 896 and 1,024 tokens. So the likely cause is BF16's rounding in a chunk of
another size, not the batch; which product it is was not traced.

**Experts a step, over every layer,** and where each is read from (the traced steps, the first 127 of a reply):

| Agents | Chosen | Different ones | In the card's stacks | Copies in empty cache rows | Host memory |
|---|---|---|---|---|---|
| 1 | 320 | 320 | 268 | 28 | 24 |
| 2 | 640 | 607 | 490 | 70 | 47 |
| 4 | 1,280 | 1,097 | 838 | 167 | 92 |
| 8 | 2,560 | 1,864 | 1,339 | 319 | 207 |

**Where a step's time goes,** ms, from traces of the same first 127 steps. Tracing costs 1% at most;
a step of eight is 39.4 ms there and 37.2 over the whole reply, as the experts it uses come onto the card:

| | 1 | 2 | 4 | 8 | Each agent more, 4 to 8 |
|---|---|---|---|---|---|
| Copying host experts to the card | - | 3.70 | 6.98 | 15.87 | 2.22 |
| Expert products | 3.15 | 2.92 | 5.17 | 8.92 | 0.94 |
| Dense products | 7.10 | 7.55 | 7.74 | 7.93 | 0.05 |
| Everything else | 2.18 | 2.65 | 3.45 | 4.95 | 0.38 |
| Card idle | 0.99 | 1.45 | 1.83 | 2.07 | 0.06 |
| A step | 13.4 | 18.3 | 25.2 | 39.7 | 3.65 |

- **At one and two agents the limit is the card's memory.** The dense products read their weights at 399 GB/s of the card's
  448, once for the whole batch.
- **At eight it is the copies of host experts:** 40% of the step and 61% of what each further agent costs, at 23 GB/s over the
  link. The expert products come next, and are memory too: 370 GB/s.
- **Arithmetic is the limit nowhere** up to eight rows. The dense products take 12% longer for eight times the work. So FP4
  tensor cores have nothing to gain in a decode of this width.

**Prefill together gains more than expected.** Eight prompts of 1,023 tokens take 2.52 s in shared chunks, against 0.52 s each
alone, 1.6x. Alone, the copies of expert stacks are 0.42 s of the 0.52. Together they are made for two chunks in place of
eight, and matrix products are about 1.1 s of the 2.5: that is where the tensor cores could gain.
