# Many Agents on Local Compute: Batching and Dynamic Deployment

**Status:** direction, round 2 (2026-12-19). Round 1 (2026-12-17) is about running many agents, each with its own
state, on the compute a local machine has. Each statement is marked **decided**, **current thinking** (not yet a
decision), **proposed** (not taken up) or **open**. Nothing built, nothing measured for it. Every figure is marked
*measured* (with its source) or *arithmetic* (with its inputs). Round 2 adds section 13: a supervisor model, MoE
experts in host memory, and a disk tier for parked state, which no spec designs yet (13.2).

This note stands on its own and does not edit the specs it overlaps. Section 10 names each overlap and the text that
would change when the two are brought together.

**Area:** how many agents with independent state share a machine's devices, and who decides where each runs. What a
model's state is and how it is saved is `../Apps/AssistantMasterSession.md` 8's; the planner is `../Deployment.md`'s.

---

## 1. Why

A local computer has a set of compute devices Mila can run on. The question is whether many agents, each with an
independent state, can run on them, scaling as far as it goes and finding where it fails.

Mila already lets several conversations share one model: `SharedModel` holds the model, a seat is `First` or
`WhenIdle`, and a seat that gives way has its state saved to host memory and restored later
(`../Apps/AssistantMasterSession.md` 8.3, built 2026-12-14). That is time-slicing: at any moment one sequence is on
the device. More agents means more waiting, not more work done. Decode is fixed at one sequence a step
(`../Compute.md` 5, `../Deployment.md` 2), and a cache shared by many sessions is out of scope
(`../PromptCaching.md` 3 and 6). Scaling is the missing piece, and batching is the way to it.

## 2. The direction (2026-12-17)

1. **Batching is the way to scale** (*decided*). Mila's backends began with training small models, so batched
   inference is kernel work on axes that already exist (6.1).
2. **The master is one more sequence in the batch, first in priority** (*decided*). Workers keep stepping while the
   person talks to Mila, and a sequence is parked only when the cache is full, not on every switch.
3. **One local person; the experience comes first** (*decided*). Mila Assistant serves a single local person, the
   experience is primary, and latency is kept minimal. Of the master's prefill running alone (workers pause) and mixed
   steps (a prefill chunk plus every worker's decode token), this takes **the master's prefill first, workers paused
   while it runs, rejoining once the master decodes**.
4. **Two kinds of work** (*current thinking*): realtime work while the person is interacting with Mila, and procedural,
   long-term work with many agents at the master's disposal.
5. **Deployment exists and is rudimentary; a deployment agent** (*current thinking*). Deployment is built into Mila
   today with no spec of its own; an agent could take it on.
6. **The machine Mila has** (*decided*): the development machine's two cards, the RTX 5060 Ti 16 GB and the RTX 4070
   12 GB (`../LayerSplit.md` 2.1), and no other. The constraint is kept.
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
| Parked | A sequence whose state is in host memory, not on the device (`../Apps/AssistantMasterSession.md` 8.2's saved state). |
| Deployment | Which intelligences run, which model each uses, on which device, how wide each batch is, and who is parked. |
| Interactive, procedural | The two kinds of work (2.4): the person is interacting, or long-term work with many agents. |

Master, worker and the master's seat are `../Apps/AssistantMasterSession.md` 3's terms, unchanged.

## 4. The shape

### 4.1 One batch, the master first

- **Sequences step together** (*decided*, 2.1): one decode step serves every sequence in the batch, one token each.
- **The master is a sequence of the batch with first priority** (*decided*, 2.2). Workers keep stepping while the
  person talks to Mila; they are not parked because the master is busy.
- **Parking is for a full device** (*decided*, 2.2): a sequence is parked when the cache cannot hold it, not when
  another speaks. Parking is the saved state already built and measured (`../Apps/AssistantMasterSession.md` 8.4:
  a 768 MB state at 8,192 positions of Gemma 4 12B restores in 34 ms on the RTX 5060 Ti, *measured*).
- **The master's prefill runs first** (*decided*, 2.3): when the person sends, worker decode
  pauses while the master prefills, so the first token comes as soon as it does today, and workers rejoin once the
  master decodes.
- **The master's decode speed caps the batch** (*proposed*): each sequence added makes a step read more, so the
  master's tokens come slower as workers join (7.1). The scheduler would admit workers only while the master stays
  above a floor and park the rest. The floor is open (9.1).

### 4.2 Two modes (*proposed*, from 2.4)

- **Interactive:** the person is with Mila. The master comes first, its prefill pauses workers, and only as many
  workers step as keep the master above its floor.
- **Procedural:** the person is away, or the master hands off long work. The batch fills to what the device holds,
  the master is one sequence among many, and work done is the measure.

`../Deployment.md` 12.10's *active* and *background* signals (built at `0.21.0-dev+138`, the window's `app.active`
and `app.background`) are a natural switch between them; whether they are the switch is open.

### 4.3 Deployment decides; nothing fixed (*decided*, 2.7)

Which card the master runs on, whether workers run a smaller model, how wide a batch is and who is parked are not
design choices of this note. They are moves a deployment decision makes, again whenever something changes.

What that decision holds (*proposed*):

- **What it knows:** the devices and their memory; the installed models with their measured footprint and context
  profiles (`../MemoryFootprint.md`, `../ContextProfile.md`, `../Deployment/ModelSelection.md`); and the intelligences
  asked for, each with a role, interactive or procedural.
- **What it decides:** which model each intelligence runs, where it lives, how wide each batch is, and who is parked.
- **When it decides again:** the person arrives or leaves, the master starts workers, a cache fills, a device is added.

Two questions are answered by 2.7 rather than separately: a card kept for the master against one pool shared by both
cards, and workers on a smaller model than the master. Both are placements a deployment may choose, never a fixed
arrangement. The master on the 5060 Ti with a worker pool of a smaller model on the 4070 is one such placement,
nothing more.

### 4.4 The workspace graph as the demand (*current thinking*, 2.8; long-term)

Deployment tracks the person's context in their workspace graph (`../Apps/AssistantWorkspaceNodes.md`), at all times.
*Proposed:* the graph is where demand is read -- a project node that is active, has work queued or
needs a long context draws compute toward it; a quiet branch lets its intelligences park or move to smaller models --
and the supervisor's sweep over the nodes (`MilaVision.md` 9.3 and 1.2) is a natural place to read it. It is many
steps away: the north star, not the next step.

## 5. The deployment agent (*current thinking*, 2.5)

An agent may take on deployment. Today's planner decides one model's plan once, from one reading of memory, and
a load executes it (`../Deployment.md` 3.2); re-planning during generation and two models sharing devices are its
non-goals (section 13).

How the agent and the planner divide the work is open (9.2). Two ways (*proposed*):

1. **The agent sets goals, the planner solves:** the agent states the intelligences wanted, their roles and their
   priorities; the planner places them exactly, from measurements.
2. **The agent places, the planner checks:** the agent reasons about placement itself; the planner confirms that it
   fits and prices it.

Either way the planner's rule stands: a plan is decided from one reading and a load executes it without deciding
again. What changes is that a plan is made again on events (4.3), and covers several intelligences at once.

## 6. What batching asks of the library

### 6.1 What the code has today (read at `0.21.0-dev+199`, `ae6378e`)

- **The batch axis is already there, from training.** `CudaGroupedQueryAttentionOp` and `CudaRopeOp` take `B` from
  their input shapes, the cache is laid out `[batch, KV heads, rows, head size]` (`../KvCache/KvCacheGrowth.md` 2.2),
  and a decode attention block owns one (KV head, split, batch) (`../GqaDecodeAttention.md`). This is what
  2.1 rests on.
- **What is single is the position.** A decode step reads one device `int` for its position and one cached length
  for every layer (`../DecodeGraph.md` 4.1 and 4.3), so every row of a batch would be at the same position. Agents
  are not: each is at its own.
- **Linear changes path at two rows.** `CudaLinearOp` decodes one row on a fused matvec and takes more than one row on
  its GEMM paths; for FP4 weights that is the FP8-activation GEMM (`../Fp8ActivationPrefill.md`), whose activations
  are quantized. A sequence decoded in a batch will not match its batch-1 run bit for bit. What a batched sequence is
  tested against has to be decided (9.5).
- **Sampling already takes rows.** `enqueueRowsOnDevice` samples the first `rows` rows, one uniform each
  (`../TokenSampling.md`, for drafting). A reply's held token, draws and presence flags are per reply today.

### 6.2 The kernel work (*proposed*)

| Piece | What batching asks | Size |
|---|---|---|
| Linear, RMSNorm, SwiGLU, the head | More rows, one per sequence; cuBLASLt plans per batch size or a few size buckets | Small, but the matvec-to-GEMM crossing above is a kernel and numerics question, not only a shape |
| RoPE and the cache write | A position per sequence, not one | Moderate |
| Decode attention | Each sequence reads its own cache to its own length; with a paged cache, a block table per sequence | The real kernel work |
| Decode replay | A recording per batch size, positions and lengths on the device per sequence (`../DecodeGraph.md`) | Moderate |
| Outside the kernels | A scheduler choosing who steps together, per-sequence sampling and stop handling, a cache allocator | The library's new piece |

Every piece on CUDA and Metal: the three platforms have the same features (CLAUDE.md).

### 6.3 What does not page

Gemma's sliding layers keep a ring per sequence (`../SlidingWindowKvCache.md`), Qwen 3.8's DeltaNet layers a
recurrent state per sequence, and a drafter its own. Each is a fixed size per sequence, so it batches, but it does not
split into blocks. `../Apps/AssistantMasterSession.md` 8.4 already asks what they become under paging; the same
question stands here.

## 7. Where it succeeds and where it fails, by arithmetic

None of this is measured. It is arithmetic from figures in other specs, to show where the limits fall.

### 7.1 What a step reads

`../Quantization.md` (*Where compression buys speed*) gives a decode step's bytes as the weights once plus every live
cache row once, and *measured* that this predicts Mila's decode within a few percent at batch 1 on the 5060 Ti. With
B sequences the weights are still read once and the cache rows B times.

Gemma 4 12B Q4_0, each sequence at 8,192 positions, inputs from `../Quantization.md`: weights 7.1 GB a step; the
sliding layers 335 MB a sequence past 1,024 positions; the global layers 8 KiB a position, so about 67 MB a sequence
at 8,192.

| Sequences | Bytes a step | Step time against one sequence | Tokens a step against one sequence |
|---|---|---|---|
| 1 | about 7.5 GB | 1.0x | 1x |
| 8 | about 10.3 GB | about 1.4x | 8x |
| 16 | about 13.5 GB | about 1.8x | 16x |

*Arithmetic*, assuming the step stays bandwidth-bound at batch 1's kernel efficiency, which 6.1's change of Linear
path and per-sequence attention may not keep. Read this way, eight sequences give about 5.8 times the tokens, and
the master's own decode runs at about 72% of its speed alone. That ratio, not memory, is what a decode-speed floor
caps (4.1).

### 7.2 How many fit

The process can use about 15,168 MiB of the 5060 Ti (`../TieredKvCache.md` 1, *measured* 2026-10-15). Less Gemma 4
12B Q4_0's weights, about 8 GB is left. Each sequence holds a ring of about 0.34 GB (`../SlidingWindowKvCache.md`), or
about 0.67 GB with a 1,024-row prefill chunk (`../Apps/AssistantMasterSession.md` 8.2), and about 0.13 GB of global
cache at 8,192 positions (the same table). So roughly **10 to 17 sequences** resident at 8K, before scratch, the
drafter and the display's share. *Arithmetic.*

So thousands of agents can exist only as parked states, in host memory (about 0.8 GB each at 8K, *measured*,
`../Apps/AssistantMasterSession.md` 8.4) or later on disk (13.5); tens step at once on one card. Where it fails first is
host memory for parked states and the device memory each live ring holds, not the batch's step time.

## 8. A ladder towards it (*proposed*, not decided)

Each step useful on its own, and none closes off the last:

1. **Batched decode on one card,** over a fixed set of sequences with contiguous caches -- no paging -- to measure
   7.1's gain on the 5060 Ti.
2. **A cache shared by many sequences,** paged, with parking for those that go idle.
3. **A scheduler with the two modes** of 4.2: interactive with the master first, procedural for work done.
4. **Deployment decided again on events** (4.3): the person arriving or leaving, workers starting, a cache filling,
   a device added.
5. **Deployment that follows the workspace graph** (4.4).

Steps 1 to 3 are library work. Where on this ladder to begin, or whether to, is open.

## 9. Open

1. **The master's decode-speed floor:** the slowest master decode, in tokens a second on the 5060 Ti, that is
   acceptable while workers step. It caps the batch in interactive mode (4.1, 7.1). Asked, not answered.
2. **The deployment agent and the planner:** the agent sets goals and the planner solves placement, or the agent
   places and the planner checks (5). Asked, not answered.
3. **What switches interactive and procedural:** the window's active and background signals, the master handing off
   work, or the deployment decision (4.2).
4. **Where paging comes:** before or after the scheduler, and what the rings and recurrent states become (6.3).
5. **What a batched sequence is tested against,** since it cannot match its batch-1 run bit for bit (6.1). The
   saved state's test, tokens identical to the run never parked (`../Apps/AssistantMasterSession.md` 8.4), holds only
   within one batch width.
6. **How this note joins the specs it overlaps** (section 10), in a session of its own.

Added in round 2 (2026-12-19, section 13):

7. **Which model is the supervisor,** on the dev machine and on a person's machine, and whether it can be the same
   model as the master (13.1, 13.3). On the dev machine Qwen 4 35B-A3B, with expert caching, is the first candidate
   for the supervisor and a candidate for the master; it is built general purpose, and its role is measured
   (`../Models/Qwen4-MoE.md` 1). Gemma 4 26B-A4B runs whole on the 5060 Ti, never offloaded. A person's machine stays
   open.
8. **When the master takes its card back:** at once, parking the supervisor mid-step, or when the supervisor's
   current step ends. The supervisor can be interrupted (13.1); when is open.
9. **Whether the supervisor works in small steps** that each record their result in the workspace graph (13.4).
   Asked, not answered.
10. **Whether a disk tier comes, and when:** `../Apps/AssistantMasterSession.md` 8.2's decision (2026-12-14) is that
    spilling to disk waits for 8.4's measurements. Also unmeasured: the drive's read and write rates, and the context
    length below which re-prefill is cheaper than a disk round trip (13.4).
11. **Whether a parked state outlives the process.** 8.2 says no ("Only for the life of the process"); a disk tier
    that survives restarts would need the matching 8.2 avoids (13.5).
12. **Experts in host memory:** whether ~12.8 GB of pinned host memory is available on Windows beside the app, how
    prefill runs when the bank is not on the card, and routing locality (`../MixtureOfExperts.md` 8) (13.3).
13. **The machine profile:** which inputs the deployment decision reads, how each is measured, and when it is
    measured again (13.3).

14. **Whether an NVFP4 cache helps a card of workers** (added 2026-12-22, *proposed*). Both `PerTokenKvFp8` and NVFP4
    keep a token's scales with its own rows, so either pages. What NVFP4 saves depends on the state that does not page
    (6.3). One worker at 32,768 positions, *arithmetic*, nothing measured:

    | Model | State that does not page | Paged cache, BF16 / FP8 / NVFP4 | Workers in the same memory, NVFP4 over FP8 |
    |---|---|---|---|
    | Gemma 4 12B | 335 MB ring | 268 / 134 / 75 MB | about 1.1x |
    | Qwen 4 35B-A3B | 63 MB DeltaNet | 671 / 341 / 188 MB | about 1.6x |

    To measure: its cost to quality (`../Models/Qwen4-MoE.md` 9.9 has the divergence at 64K), and a batched step's time
    with each cache, which needs section 8's step 1 first.

## 10. Overlaps and conflicts with existing specs

Read on `dev` at `ae6378e`. Nothing here is edited by this note; each row says what would change when they are brought
together.

| Spec | What it says now | Relation | Text that would change |
|---|---|---|---|
| `../Apps/AssistantMasterSession.md` 4, 8.3, 8.4, 10 | One model, one cache taken in turns; the master preempts and a worker is parked at a pause point; "Paging -- fixed blocks, a block table per sequence ..., batched decode -- comes only if these measurements show one cache taken in turns is not enough (decided 2026-12-14)"; phase 4 paging only if measured | **Conflict.** 2.1 and 2.2 put batching first and park only when the device is full; the 2026-12-14 decision put it after measurements. Saved state, `SharedModel` and `First`/`WhenIdle` carry over as parking and priority | 4's diagram line "The master preempts; a parked session's state is saved and restored"; 8.3's first bullet; 8.4's closing paragraph on paging; 10's phase 4. Which decision stands is open |
| `../Compute.md` 5 | "Mila targets B=1 for decode (single-user local inference). Batch > 1 is not a current architectural requirement." | **Conflict.** One local person, many sequences (2.3) | The *Batch size* paragraph: batch > 1 for one person's agents |
| `../Deployment.md` 2, 3.2, 13 | Batch "fixed at 1, not a knob ... never decided"; a plan decided once and executed; non-goals "Re-planning during generation" and "Two models sharing devices in one process" | **Conflict and extension.** Batch width becomes a deployment decision (4.3); deployment is decided again on events and covers several intelligences (2.7, 5) | Section 2's *Batch* row and the sentence after it; section 13's two non-goals (the second already reversed by `../Direction.md` 6.5) |
| `../Deployment.md` 12.1, 12.10 | The caller naming a base model (direction); desktop and dedicated budgets, active and background holds | **Overlap.** Choosing a model per intelligence, and the two modes' switch (4.2) | 12.10's holds would gain the interactive and procedural modes, if taken |
| `../Direction.md` 6.5, 6.6, 9 | Two agents in one process planned jointly; all the compute the machine has, planned "the way the planner judges best"; non-goal "Serving many users: batching, scheduling, multi-tenancy" | **Overlap** with 6.5 and 6.6, which this note extends from two agents to many. **Conflict in wording** with 9: batching and scheduling for one person's agents are now wanted; serving many users stays out | 9's bullet, to keep "serving many users" and drop batching and scheduling from it; 6.5's success line |
| `../Direction/MilaVision.md` 1.2, 9.1, 9 | "On the 16 GB reference card one model takes each node's part in turn (9.1), so the collective is shared time, not agents running side by side" (*proposed*); several models "an extra for larger machines, never something Mila depends on"; the table row *Several streams over one model* | **Conflict** with 1.2's proposal: agents step side by side in one batch. **Overlap** with 9.1: a second model is one placement a deployment may choose | 1.2's bullet on the root's intelligence; 9.1's *Several models at once*; the *Several streams* row |
| `../PromptCaching.md` 3, 6 | "Multi-session paged caching (vLLM-style radix trees) remains out of scope"; deferred | **Overlap.** Step 2 of the ladder is that cache | 3's bullet and 6's *Deferred* line, once step 2 is taken |
| `../TieredKvCache.md` | One cache over device and pinned host memory, for one context too long for the device | **Overlap.** Parking puts whole sequences in host memory; the tiered cache puts part of one there. Both price pinned memory | Its area line, to say whose host memory is whose |
| `../KvCache/KvCacheGrowth.md` | Parked: reserve at the plan's context, commit as it fills | **Overlap.** A paged cache shared by many sequences is another answer to the same memory | Its status, if paging comes first |
| `../SlidingWindowKvCache.md` | A ring per network | **Overlap.** A ring per sequence, which does not page (6.3) | Its sizing, per sequence |
| `../DecodeGraph.md` 4.1, 4.3 | One device position and one cached length for every layer | **Conflict** with per-sequence positions | 4.1 and 4.3: a position and a length per sequence; a recording per batch size |
| `../GqaDecodeAttention.md` | Blocks own (KV head, split, batch); splits fill whole waves of KV heads x batch | **Overlap.** The grid has the axis; per-sequence lengths and a block table do not exist | Its scope: per-sequence lengths, then paged reads |
| `../TokenSampling.md` | Rows sampled together for drafting; a reply's penalty and held token per reply | **Overlap.** Rows become sequences, each with its own reply state | The *Rows* section |
| `../Fp8ActivationPrefill.md` | The FP8-activation GEMM for more than one row of FP4 weights | **Consequence.** A batched decode takes it (6.1) | None by itself; its numerics become part of 9.5 |
| `../LayerSplit.md` 2, 3.6, 13 | "What it does not buy is decode speed. At batch 1 ..."; concurrent decode rejected "only if MIS ever serves concurrent requests" | **Overlap.** With batches, a split's stages can overlap, and two cards can hold two batches instead of one split model | 3.6's *Concurrent decode*, 13's non-goal |
| `../FfnAndMoE.md` 13, `../MixtureOfExperts.md` | Expert parallelism out of scope at batch 1 | **Overlap.** Gemma 4 26B-A4B's routing differs by row, so a batch of sequences reads more experts a step (reasoning, not measured); unpriced | None until measured |
| `../Gemma4Mtp.md` 7 | Non-goal: "Batch above 1" | **Conflict** if drafting and batching are to run together | Section 7, or a statement that a batched sequence does not draft |
| `../Agents/AgentTasks.md` 3 | "Mila has no scheduler and no timers: serving many and scheduling are non-goals (`Direction.md` 9)" | **Conflict.** A scheduler is step 3 of the ladder | The `run` bullet's sentence on the scheduler |
| `../MemoryFootprint.md`, `../Deployment/ModelSelection.md` | Pricing one model at batch 1; ranking models for a use case | **Overlap.** Pricing a batch's width and choosing a model per intelligence (4.3) | Their batch-1 examples, when a batch is priced |
| `../Notebooks/DeviceAssumptions.md` | Device choice is the planner's; `withDevice` becomes the allowed devices | **Consistent.** Nothing fixed (2.7) is the same rule | None |
| `../Apps/AssistantWorkspaceNodes.md`, `MilaVision.md` 9.3 | The workspace as nodes; the supervisor over them | **Overlap.** The graph as demand (4.4) | None yet: long term |
| `../Apps/AssistantMasterSession.md` 8.2 *(round 2)* | Parked state in pinned host memory; "Spilling to disk waits for 8.4's measurements"; "Only for the life of the process" | **Extension** pending measurements: a disk tier for parked state (13.5). **Conflict** with the proposal that a parked supervisor survives restarts (13.4) | 8.2's *Where it goes* and *Only for the life of the process* bullets, if a disk tier is taken |
| `../Apps/AssistantMasterSession.md` 6 *(round 2)* | The supervisor comes later, designed on its own; a "meta" master over the workspace | **Overlap.** Section 13 is the first placement thinking for it: what model, on which device, and how it yields | Section 6, when the supervisor is designed |
| `../TieredKvCache.md` 6, 6a *(round 2)* | Two tiers, device and pinned host, for one context too long for the device; not eviction, not a whole cache in host memory; FlexGen's GPU, CPU and disk named only as prior work | **Extension.** A third tier, below host memory, holding whole parked sequences, not part of one context (13.5) | Its area line and section 6's *Not this* list, to say which spec owns a disk tier |
| `../MixtureOfExperts.md` 8 *(round 2)* | Expert residency an open design axis; streaming every active expert caps decode near 39 tok/s on the 5060 Ti; decode-only; routing locality unknown | **Overlap.** The supervisor is the first use where nobody waits on decode, so a streamed ceiling may be acceptable (13.3) | Section 8's framing, to name the supervisor as a use |
| `../LayerSplit.md` 2 *(round 2)* | "A split does not reach the 100B+ MoE class, which needs expert weights in host memory; 32 GB of host RAM rules that out on this machine" | **Consistent.** It sets the supervisor's size ceiling on the dev machine (13.3) | None |
| `../Qwen4.md` 5 *(round 2)* | Flash-Next fits no consumer card; "a reason to port the 27B and not the preview" | **Overlap.** Qwen 4's MoE as a supervisor depends on the 27B (13.1, 13.3) | None until the 27B checkpoint |
| `MilaVision.md` 9.3 *(round 2)* | A supervisor scheduled over the workspace; reads journals | **Overlap.** Section 13 adds its model, placement and interruption | 9.3, a line on where the supervisor runs |
| `../Deployment.md` 12.10, `../Deployment/ModelSelection.md` *(round 2)* | Desktop and dedicated budgets, active and background holds; ranking models for a use case | **Overlap.** A machine profile as deployment input, and a supervisor model chosen per machine (13.3) | When the profile is specified |
| `../PromptCaching.md` *(round 2)* | Prefix reuse across turns | **Overlap.** It is what drop and rebuild recovers on resume (13.4) | None |
| `../../BACKLOG.md`, *A second model on a computer with room for one does no work* | A second model resident for background work where the machine has room | **Overlap.** One placement a deployment may choose (4.3) | Its wording, if placement becomes deployment's |

## 11. Not in this note

- Serving many people. Mila Assistant serves one local person (2.3); `../Direction.md` 9's "serving many users" stays
  a non-goal.
- Edits to any spec in section 10.
- A design for the deployment agent, the scheduler or the paged cache: each is its own spec when scheduled.
- Backend virtualization (one binary choosing CUDA or Metal at run time, a logical device over several real ones, a
  device interface for new backends): not settled here.

## 12. Relationship to other specs

- `MilaVision.md` -- what this builds towards; 9.1 and 9.3 are its nearest sections.
- `../Apps/AssistantMasterSession.md` -- the master, workers, saved state and `SharedModel` this extends.
- `../Deployment.md`, `../LayerSplit.md`, `../MemoryFootprint.md`, `../Deployment/ModelSelection.md` -- the planner,
  placement and pricing a deployment decision would use.
- `../Direction.md` 6.5 and 6.6 -- composition and all the compute the machine has.
- `../TieredKvCache.md`, `../MixtureOfExperts.md` 8, `../Qwen4.md` -- the host tier, expert residency and the MoE
  models section 13 builds on.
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
4. **The models in hand:** Gemma 4 26B-A4B is built and is an MoE, top 8 of 128 experts (`../MixtureOfExperts.md`);
   Qwen 3.8 27B is dense (`../Qwen3.8.md`); Qwen 4 has MoE on every layer and is partly ported (`../Qwen4.md`, status
   2026-10-08: phases 0 to 2 partly built, and no 27B checkpoint at that date).
5. **The supervisor yields to the person** (*current thinking*): the person using the master interactively can
   interrupt it.
6. **Park it on the SSD** (*current thinking*), weighed in 13.4.
7. **No disk tier so far**, confirmed in 13.2.

### 13.2 What the specs say about a disk tier

No spec designs one. The nearest text:

- `../Apps/AssistantMasterSession.md` 8.2: a parked state goes to pinned host memory on CUDA, or to pageable memory on
  the Mac. "**Spilling to disk waits for 8.4's measurements**: the planner's budget for it needs
  numbers that do not exist yet." And a state lives "Only for the life of the process", so nothing is matched to the
  weights, template and prompt across launches.
- `../TieredKvCache.md`: two tiers, pinned host and device, for one context too long for the device. Its section 6
  rules out eviction and a whole cache in host memory; section 6a names FlexGen's GPU, CPU and disk tiers only as prior
  work.
- `../MemoryFootprint.md`: "The spill is to system RAM over PCIe, not to disk" -- the driver's spill, not a tier.
- `../Direction.md` 6.4 and `MilaVision.md`'s *Saved sessions* row ("Resume with no prefill") name no medium.
- This note's 7.2 says thousands of sequences live only as parked states, "in host memory ... or later on disk".

So a disk tier would be new, and 8.2's decision that it waits for measurements stands; this round does not change it.

### 13.3 Where the supervisor runs (*proposed*, not taken up)

- **Three roles:** the master for speed, workers for volume, the supervisor for judgment on a schedule.
- **It runs while the person is away and borrows the master's card;** when they come back the master takes the card
  and the supervisor is parked. Whether at once or at the end of the supervisor's step is open (9.8).
- **Experts in host memory, the rest on the card,** for an MoE too large for the card it is given: the expert bank in
  pinned host memory, attention and the shared layers on the device. `../MixtureOfExperts.md` 8 has already priced
  this and names what is unknown: streaming helps decode only, a prefill chunk touches nearly every expert, routing
  locality is unmeasured, and the router's serial dependency closes the prefetch window.
- **A machine profile as an input to the deployment decision:** device memory and free host memory, each card's link,
  and a short measured probe of tokens a second, at install and when the hardware changes. `../LayerSplit.md` 2 has the
  5060 Ti at PCIe Gen5 x8, ~24 GB/s from host (*measured*), and the 4070 at Gen4
  x4 through the chipset, ~6.5 GB/s (*measured*). So the 5060 Ti is the better home for streamed
  experts.

What the dev machine allows (*arithmetic*, inputs named; nothing here is measured as a whole):

| Case | Inputs | Result |
|---|---|---|
| Gemma 4 26B-A4B's expert bank in host memory | 128 experts x 5,947,392 parameters x 30 layers (`../MixtureOfExperts.md` 8) at 4.5 bits a weight | ~22.8B parameters, ~12.8 GB; leaves ~19 GB of the 32 GB before Windows, the app and any parked state |
| The whole of it on the 5060 Ti | 13.54 GiB at FP4 (`../LayerSplit.md`) against 16,311 MiB | Fits, with ~2.4 GiB left for cache and workspace; but then the master is not on that card |
| Every active expert streamed, on the 5060 Ti | ~0.80 GB a token (`../MixtureOfExperts.md` 8) over ~24 GB/s | ~33 ms a token, a ceiling of ~30 tok/s before compute (section 8 gives ~39 tok/s at the link's nominal 31.5 GB/s) |
| The same on the 4070 | ~0.80 GB a token over ~6.5 GB/s | ~123 ms a token, a ceiling of ~8 tok/s before compute |
| Qwen 4 Flash-Next | Expert bank 68 GB at 4.5 bits (`../Qwen4.md` 5) | More than the 32 GB of host memory; does not run on this machine with experts in host memory |

So on the dev machine "bigger" ends near the 26B to 27B class on one card, or about 45B to 60B split over both
(`../LayerSplit.md`, *derived*), which matches LayerSplit's line on the 100B+ MoE class. Gemma 4 26B-A4B needs no
offload on the 5060 Ti alone; experts in host memory matter when the master holds that card, on the 4070, or on a
person's smaller card. Which model the supervisor is on each machine is a deployment decision (13.1.3, 9.7).

### 13.4 What an interruption costs (*proposed*, not taken up)

- **Park, or drop and rebuild.** Parking saves the state and resumes where it stopped. Dropping discards the cache
  and prefills again on resume, with prefix reuse (`../PromptCaching.md`) recovering what is shared. Parked in host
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
- **Where it sits:** below the tiers that exist, device and pinned host (`../TieredKvCache.md`,
  `../Apps/AssistantMasterSession.md` 8.2).
- **What it reopens:** a file that outlives the process has to be matched to the weights, template and prompt that
  made it, which 8.2's "Only for the life of the process" was written to avoid (9.11).
