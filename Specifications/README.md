# Specifications

The design documents behind Mila, and the notebooks that record how their decisions were reached. This
index is the list: every file here has one row, added in the commit that adds the file.

---

## Roles

Every document plays one of four roles. The role decides how it is edited and whether it can be cited as
deciding anything.

| Role | What it is | How it changes |
|---|---|---|
| **Design** | The design of record for one area. Where one exists it decides, and a decision that contradicts it is either wrong or an edit to it (CLAUDE.md, *Key Specifications*). | Edited in place; always current. |
| **Notebook** | Dated evidence: each phase's gate written before its run, the result, the forced failure, what was corrected. True as of its dates, never current. | Append-only. |
| **Plan** | Work with gates and open decisions, spanning several areas. | Drains as the work lands. |
| **Direction** | Positioning and the release arc. | Rarely, by discussion. |

## Rules

1. **A decision made in a notebook or a plan is carried to the design that owns the area, in the same
   change.** The notebook keeps the evidence and the plan keeps a pointer. A design that learns of a decision
   only second-hand goes stale: `MixtureOfExperts.md` still planned FP4 and CUTLASS for the 26B-A4B after
   `ModelFamilyParity.md` §9 item 14 had decided that a model runs in the format its producer trained.
2. **Notebooks live in `Notebooks/`**, named for what they record. A notebook is cited for evidence, never
   as the authority on a design.
3. **A document that no longer decides anything is archived in this index, not moved.** Its row leaves its
   area's table for the *Archive* heading at the end, naming what superseded it, and the file stays where
   it is, so every citation of it still resolves. A document is archived after a reading shows its area is
   gone or superseded, never on its date alone. A shipped design is not finished while live code still
   follows it: it stays the design of record for that code.
4. **A move is its own commit**, with every reference updated and a search showing no old name left.
5. **A new design goes in a subfolder named for its classification,** such as `Agents/` (Todd, 2026-11-03). A
   design is never written as a notebook: a notebook holds the notes on implementing one. Documents already at the
   top stay there until they are moved under rule 4.

Files move into `Notebooks/` one at a time, each after a reading; until a file moves, its row says where it
belongs.

---

## Index

The area tables list the documents that still decide or record something live; the *Archive* heading at
the end lists those that no longer do. *Notes* records only what has been checked. "Read before relying"
means a status line or target is out of date and the rest has not been re-read.

### Direction

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Direction/MilaVision.md](Direction/MilaVision.md) | Direction | Where Mila is going, and what all work builds towards: Mila Assistant as the top-level product, a safe, secure, private and local personal assistant for a person's digital life, on an equally important library; its promises, Personal Context, what content may cause, and the small steps towards it | Written 2026-11-18; each statement marked decided, current thinking, proposed or open |
| [Notebooks/MilaVisionDiscussion.md](Notebooks/MilaVisionDiscussion.md) | Notebook | The discussion behind the vision, word for word, including the ChatGPT chat it began from, each of that chat's claims sorted, and what was read in the tree, 2026-11-18 | Evidence for `Direction/MilaVision.md` |
| [Direction/DynamicDeployment.md](Direction/DynamicDeployment.md) | Direction | Many agents with their own state on a local machine's compute: batching as the way to scale, the master as one more sequence with first priority, interactive and procedural work, and deployment as a decision made again whenever the person's context changes, towards following the workspace graph | Round 1, 2026-12-17, from one discussion with Claude Duet; round 2, 2026-12-19, adds the supervisor, experts in host memory and a disk tier (section 14); Todd's words marked decided, the rest proposed or open; nothing built. Section 10 maps where it overlaps and conflicts with other specs, for a later session to bring them together |
| [Direction.md](Direction.md) | Direction | Mila's trait, layering and release plan from v0.21.0 | Supersedes `MilaProductFamily.md` after the v0.20 tag. Its 1.3 points to `Direction/MilaVision.md` for the product |
| [MilaProductFamily.md](MilaProductFamily.md) | Direction | The product definition v0.20 shipped under | Superseded from v0.21.0; `Direction.md` carries its Agentic design by reference, so it is archived only once nothing cites it as live |

### Library architecture

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [OperationDispatch.md](OperationDispatch.md) | Design | Compile-time operation dispatch through `OperationTraits` | |
| [Compute.md](Compute.md) | Design | Mixed-precision CUDA compute | Read before relying. Read 2026-09-29: its registrar contract (§4) and checklist (§12) are superseded by `OperationDispatch.md`, which removed the registrars, and it names SwiGLU as the reference op where CLAUDE.md names `Linear`. The rest still describes patterns in the tree — per-op `*.Dispatch.ixx` partitions, `fp32_compute_type` — but was not checked against the kernels, so it is not archived. Cited by no file |
| [FfnAndMoE.md](FfnAndMoE.md) | Design | The feed-forward component family, and the MoE decision (grouped GEMM over stacked experts) it constrains | The MoE design itself is `MixtureOfExperts.md` |
| [MixtureOfExperts.md](MixtureOfExperts.md) | Design | The MoE path: router, stacked expert bank, execution, kernels per weight format, expert residency | Family-neutral; its one model is the Gemma 4 26B-A4B (`Gemma.md` §10) |
| [Observability.md](Observability.md) | Design | Looking into a running network | |
| [Notebooks/Workspaces.md](Notebooks/Workspaces.md) | Notebook | Survey of the five shared-buffer mechanisms, 2026-08-23 | Its own status: "not a design of record"; decisions owned by `MemoryFootprint.md` |
| [Notebooks/TransformerApiReadiness.md](Notebooks/TransformerApiReadiness.md) | Notebook | Pre-v0.20 review of `GemmaTransformer`'s public API | Findings only; item 6 answered by `Observability.md`; `LanguageModelNetwork.ixx` cites items 2, 7 and 8 for its shape |
| [Testing.md](Testing.md) | Design | Component test methodology | |
| [Testing.Tensors.md](Testing.Tensors.md) | Plan | Coverage worklist for the Tensor suite | Core `Tensor.ixx` done; the wider `Tensors/` tree open. Ten test files cite it for the value-type archetype. Drains when every row is covered |

### Models

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Gemma.md](Gemma.md) | Design | The Gemma 4 chassis; §10 the Gemma 4 26B-A4B — configuration, topology, Q4_0 format, memory, the bar | |
| [GemmaChatProtocol.md](GemmaChatProtocol.md) | Design | Gemma 4's turn and tool protocol, and Chat's implementation of it | |
| [Gemma4Modality.md](Gemma4Modality.md) | Design | Image and audio input for Gemma 4: the 12B's embedders, the 26B-A4B's vision tower, bidirectional image spans, and the applications' attach path | Draft; the mask is built, the rest is not |
| [Gemma4Mtp.md](Gemma4Mtp.md) | Design | Speculative decoding of Gemma 4 12B and 26B-A4B with Google's draft models | Draft; stage 1 built and measured, the loop not built. Supersedes `SpeculativeDecoding.md` for Gemma |
| [Notebooks/Gemma4MoE.md](Notebooks/Gemma4MoE.md) | Notebook | Gemma 4 26B-A4B, phases 1-9 | Decisions owned by `Gemma.md` §10 and `MixtureOfExperts.md`; carries the map from the section numbers it cites to where they moved. Keeps its name because code cites it by name |
| [Notebooks/Gemma4InferenceReview.md](Notebooks/Gemma4InferenceReview.md) | Notebook | Review of the Gemma 4 12B generation path, 2026-07-02 | Its recommendations went to `BACKLOG.md`; five specs and a test cite its sections as evidence |
| [Qwen3.8.md](Qwen3.8.md) | Design and notebook | The Qwen 3.8 27B chassis, and its measurements | To split. Read before relying: its opening calls it a research track outside v0.20, and it shipped in v0.20 |
| [Models/Qwen4-MoE.md](Models/Qwen4-MoE.md) | Design | Qwen 4 35B-A3B as Mila's supervisor: the model, its fit on DEV-BUILDER, the n-gram table on the SSD, the experts in pinned host memory, the expert cache that keeps decode replayable, and its phased plan | Draft, 2026-12-19; nothing built. Todd's decisions marked; the architecture stays `Qwen4.md`'s and the bank `MixtureOfExperts.md`'s |
| [Qwen4.md](Qwen4.md) | Design | The Qwen 4 architecture (`qwen4_exp`): gated residual, sparse attention, n-gram embedding, and what a Qwen 4 27B port builds | Draft; no code. Written from the Qwen3.8-Flash-Next preview before any 27B checkpoint exists. Section 9 is its phased plan, phases 0-2 buildable now; section 10 is closed by the 27B's own config |
| [ModelFamilyParity.md](ModelFamilyParity.md) | Plan | The parity matrix, each family's stages, and their open decisions | Decisions carry to each area's design (rule 1). Candidate to split: the matrix is standing, the plan drains |
| [ModelHandle.md](ModelHandle.md) | Design | How a model's name becomes the object that runs it | Draft; decisions in its section 10 |

### Attention and the KV cache

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [GqaFlashAttention.md](GqaFlashAttention.md) | Design | Fused prefill attention | Read before relying: its status says flash is off, and since `0.21.0-dev+13` it is every family's prefill path |
| [GqaDecodeAttention.md](GqaDecodeAttention.md) | Design | Decode attention on the tensor cores | |
| [GqaAttentionExtent.md](GqaAttentionExtent.md) | Design | Attended length against physical stride in unbounded prefill | Interim by its own status, to be subsumed by flash prefill, which now runs everywhere. Archive candidate, after a reading |
| [GqaMemory.md](GqaMemory.md) | Design | Reducing GQA's buffers (Llama 3.2 3B era) | Read before relying: Phase 1 recorded complete, Phases 2-3 not recorded either way |
| [SlidingWindowKvCache.md](SlidingWindowKvCache.md) | Design | The bounded KV ring for sliding-window layers | |
| [PromptCaching.md](PromptCaching.md) | Design | KV prefix reuse across calls | |
| [RopeInAttention.md](RopeInAttention.md) | Design | RoPE fused into attention, and what the cache would store | Draft; no code. Two measurements (its section 5) decide whether it becomes a design |
| [KvCache/KvCacheGrowth.md](KvCache/KvCacheGrowth.md) | Design | A KV cache on any backend that reserves its address range at the plan's context and commits memory as the conversation fills it: the contract (no kernel reads a row nobody wrote, the network asks for rows before the work, the plan stays the ceiling), the device's reserve, commit and release, and each backend's way of providing them | Parked, 2026-11-12 (Todd); nothing built. Growth defers a plan's demand and does not make it fit the machine: the weights' load is fixed first, then the planner's budget where memory is shared (`Deployment.md` 12.10), and this comes back only if a measurement after both asks for it. Its section 4.2 (no read of an unwritten row) stands on its own |
| [TieredKvCache.md](TieredKvCache.md) | Design | One KV cache over device memory and pinned host memory, for a context the device alone cannot hold | Preliminary, 2026-10-18; no code. Its section 7 lists what must be measured before it is a design |

### Memory, deployment and devices

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [MemoryFootprint.md](MemoryFootprint.md) | Design | Predicting what a load allocates, without allocating it | |
| [Deployment.md](Deployment.md) | Design | The deployment planner: context length, prefill chunk, devices | 12.10: how the machine's memory is shared (desktop or dedicated), a direction of 2026-11-12, not decided |
| [Deployment/ModelSelection.md](Deployment/ModelSelection.md) | Design | How the planner uses Mila's measurements of a model: the reliable depth as the automatic context's ceiling, and models ranked for a use case | Round 1, 2026-11-13: Claude's recommendations as provisional answers, nothing decided, no code |
| [LayerSplit.md](LayerSplit.md) | Design | One model's blocks across several devices | Draft; `Deployment.md` Phase 5, after v0.21.0 |
| [WeightTying.md](WeightTying.md) | Design | One table for a tied embedding and output head | |
| [Notebooks/DeviceAssumptions.md](Notebooks/DeviceAssumptions.md) | Notebook | Where the library, the applications and the bindings assume the device is CUDA, each site sorted correct, wrong or stale, 2026-11-07 | Evidence for `Deployment.md` 12.8 and for where device and precision are chosen; ahead of `Metal/MetalBackend.md` Phase 8 |

### Metal

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Metal/MetalBackend.md](Metal/MetalBackend.md) | Design | Mila on Apple M-series GPUs: how a capability is checked across chips, which precision runs where, the matrix paths, memory, the build, and the phases | Agreed 2026-11-04 (Todd, decisions in section 10); phases 0 to 4 passed, 5 and 6 in progress; full parity with Windows in v0.21.0 (Todd, 2026-11-27) |
| [Metal/MetalGlobalAttentionPrefill.md](Metal/MetalGlobalAttentionPrefill.md) | Plan | Gemma 4 12B's global-layer (head 512) prefill attention at depth on Metal: the problem, the facts measured, the arms that lost, the design reached (unfused in blocks of query rows) and what `Lib/Src` changes | Built at `0.21.0-dev+133` (section 9 says where it differs from sections 7 and 8); evidence in `Notebooks/MetalRates.md` 7.1 and 7.3; the decision is carried to `Metal/MetalBackend.md` 4.5 and `Deployment.md` 5 |
| [Notebooks/MetalDeviceAndMemory.md](Notebooks/MetalDeviceAndMemory.md) | Notebook | Phase 1 of the Metal backend: its gate, the device and memory tests, and what compiling, committing and binding cost |
| [Notebooks/MetalMatrixPath.md](Notebooks/MetalMatrixPath.md) | Notebook | Phase 2 of the Metal backend: its gate, own kernels and TensorOps tuned and compared on Llama's shapes in every weight format, and the BF16 anomaly explained |
| [Notebooks/MetalLlamaOperations.md](Notebooks/MetalLlamaOperations.md) | Notebook | Phase 3 of the Metal backend: its gate, and each of Llama's operations checked against a reference in FP16 and BF16 |
| [Notebooks/MetalFirstModel.md](Notebooks/MetalFirstModel.md) | Notebook | Phase 4 of the Metal backend: its gate, and Llama 3.2 3B in FP16 and BF16 against HuggingFace and Mila's CUDA run |
| [Notebooks/MetalRates.md](Notebooks/MetalRates.md) | Notebook | The M1 Pro's rates for Llama 3.2 3B, Llama 3.1 8B and Gemma 4 12B next to llama.cpp and MLX, Gemma's decode timed kernel by kernel, and the sampler and RMSNorm changes that moved it | Measured 2026-11-07 |
| [Notebooks/MetalDecodeAttention.md](Notebooks/MetalDecodeAttention.md) | Notebook | Attention's decode on Metal rebuilt in two passes, keys split across threadgroups, measured outside the library against today's kernels | Agreed 2026-11-05 (section 6) |
| [Notebooks/MetalQuantizedWeights.md](Notebooks/MetalQuantizedWeights.md) | Notebook | Phase 5 of the Metal backend: its gate, every weight format and the FP8 KV cache as operations, and Llama 3.2 3B and 3.1 8B in FP8 and FP4 |
| [Notebooks/MetalGemma.md](Notebooks/MetalGemma.md) | Notebook | Phase 6 of the Metal backend, Gemma 4 12B in Q4_0: its gate against HuggingFace FP32 on the package's decoded weights, and the operations Gemma adds |
| [Notebooks/MetalQwen.md](Notebooks/MetalQwen.md) | Notebook | Phase 6 of the Metal backend, Qwen 3.8 27B: the operations Qwen adds, and its four-layer packed build's gate against HuggingFace FP32 on its weights as Mila runs them |
| [Notebooks/MetalPrecisionTiming.md](Notebooks/MetalPrecisionTiming.md) | Notebook | FP16, BF16 and FP32 math timed on the M1 Pro, with TensorOps and own kernels, 2026-11-04 | Evidence for `Metal/MetalBackend.md` sections 2 and 3. Not a model run. Its program stays outside the tree; `Lib/Tools/MetalMatrixTiming` replaced it |

### Quantization

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Quantization.md](Quantization.md) | Design | Weight policies (FP8, FP4, codebook, Q4_0) and KV-cache compression | |
| [Fp8ActivationPrefill.md](Fp8ActivationPrefill.md) | Design | The FP8-activation prefill GEMM for FP4 weights | |

### Generation

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [TokenSampling.md](TokenSampling.md) | Design | Sampling on the device | |
| [DecodeGraph.md](DecodeGraph.md) | Design | Replaying a decode step as one recorded graph, and the contract every decode op keeps | |
| [SpeculativeDecoding.md](SpeculativeDecoding.md) | Design | Draft-verify decoding | Draft; no code. For Gemma superseded by `Gemma4Mtp.md` (2026-10-04): Google's drafter has no cache of its own and is a feature built or not, not a `TDrafter` axis, so its §3.2, §3.3 and §6 do not describe it. Archive candidate once nothing else plans on it |

### Measurement

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [ContextProfile.md](ContextProfile.md) | Design | Measuring a model configuration at each context length it holds: fit, loss by band, recall, instruction retention, tool calls, turn cost | Draft; no code |
| [ModelEval.md](ModelEval.md) | Design | Standard task benchmarks run paired against a reference engine: arms, controls, statistics, the noise floor, and the model card's quality claim | Draft; the tools for Phases 1 to 4 built (`Tools/Evaluation`: IFEval, GSM8K, RULER, BFCL; transformers, MIS and llama.cpp arms), only a smoke run on real weights so far; Phase 8 (Qwen 3.8 for agentic work) planned, its BFCL handler built 2026-10-18 and run at the model's defaults |

### Distribution and serialization

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [ModelDistribution.md](ModelDistribution.md) | Design | Naming, packaging, the manifest and the local store | |
| [ModelSerialization.md](ModelSerialization.md) | Design | Checkpoints and the flat weights path | |
| [HttpClient.md](HttpClient.md) | Design | The HTTP transport behind fetching | Built: `Networking/HttpClient.ixx`, `HttpTransport.ixx` and the transports under `Networking/Transports/` implement it and cite it. Its status line still says "proposed". Its layer is `Network/Network.md` |
| [Network/Network.md](Network/Network.md) | Design | `Mila::Networking`: the library's outbound networking as a folder of its own below `Distribution` and `Agents`, the platform transports under it, what moves there, and every request through one client | Phase 1 (the move) built 2026-11-15 at Todd's direction; phases 2 to 4 not started |

### Agents and tools

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [ToolCalling.md](ToolCalling.md) | Design | How a model's tool calls run through `Mila::Agents`: the tool, execution, permissions and the grant that contains a call, the loop and splice, and what the application brings | Agreed 2026-10-25 (Todd), with no release attached; built to it from `+97` to `+103`, the grant Windows-only. The models API has no tools; MCP later. Replaces `ToolBroker.md` as the design of record. Open decisions in section 9 |
| [ToolBroker.md](ToolBroker.md) | Design | The per-user tool broker as designed and built on 2026-10-24: one local MCP service holding the rules for each user and agent and running every tool in a worker process of its own | Replaced by `ToolCalling.md` (2026-10-25); its code is refit to that spec. Its approval round trip and path and address checks carry over |
| [Notebooks/AgentsTargetMerge.md](Notebooks/AgentsTargetMerge.md) | Notebook | What it costs to build `Mila::Agents` inside the `Mila` target and to bring it with `import Mila;`, MSVC and Clang, 2026-11-03 | Evidence for reopening `Direction.md` decision 2 |
| [Agents/AgentTasks.md](Agents/AgentTasks.md) | Design | How an agent carries a task to its end over many responses and knows how it ended: the task, its budget, the autonomy policy, the trace and the task folder, and the seam compaction must leave for them | Agreed 2026-11-03 (Todd, decisions in section 10). After v0.22.0, no code; compaction's seam is v0.21.0's |
| [Agents/Compaction.md](Agents/Compaction.md) | Design | How an agent carries a conversation past its context or its model's reliable depth: the policy, the boundaries it runs at, the summary, what the conversation holds afterwards, and what it costs on each family | Agreed 2026-11-03 (Todd, decisions in section 9); being built |
| [Notebooks/CompactionSummaries.md](Notebooks/CompactionSummaries.md) | Notebook | How long a compaction summary runs and what its prompt costs on Gemma and Qwen, at each thinking setting, 2026-11-03 | Evidence for `Agents/Compaction.md` section 9 |
| [Agents/QuestionAside.md](Agents/QuestionAside.md) | Design | How an agent asks its model one short question about the conversation without it joining the conversation, first a chat's name: the call, the cache it shares, what Mila Assistant asks | Proposed 2026-12-13; overtaken that evening by Todd's decision to name a chat on its first message. A stopgap built in the app |
| [Agents/RepetitionGuard.md](Agents/RepetitionGuard.md) | Design | How Mila notices a model looping inside a response -- the same lines thought over, the same call made over -- and gets it out, in the agent and in the inference server: the two detectors, closing the thought and holding its close, Mila Assistant's thinking budget beneath them, what is reported, where each piece lives | Decided 2026-12-05 (section 11); phases 0 to 2 in v0.21.0, the server's phase 3 after; no code. Takes in-response detection from `Agents/AgentTasks.md` 5.2 |
| [Notebooks/AgentLoops.md](Notebooks/AgentLoops.md) | Notebook | How often Gemma 4 26B-A4B loops on Todd's HelloWorld message at `+178` (3 of 50), that Mila's distribution follows HuggingFace's on the stopped run's tokens, and what closing the thought and holding its close do on saved states, 2026-12-01; the guard's phase 0 over every saved conversation, 2026-12-05 | Evidence for `Agents/RepetitionGuard.md` |
| [ContainedPrograms.md](ContainedPrograms.md) | Design | How a tool runs a program held to its grant through Microsoft's MXC -- the grant's container, the policy it makes, files with more than one name, a desktop of Mila's own, the switch -- and Mila Assistant's shell as its first use | Agreed, 2026-10-27 and 2026-10-31 (decisions in section 9); the library and the tool built 2026-10-31. On by default in v0.21.0 on Windows, macOS and Linux, not experimental (decision 16, Todd, 2026-11-26) |
| [Notebooks/MxcConformance.md](Notebooks/MxcConformance.md) | Notebook | What MXC v1.0.1's policy accepts and refuses on Windows and Linux, 2026-10-26 and 2026-10-27, and how Codex and NVIDIA OpenShell set it | Evidence for `ContainedPrograms.md` |
| [Notebooks/LocalToolService.md](Notebooks/LocalToolService.md) | Notebook | How the tool broker was reached, 2026-10-23 to 2026-10-24: placement, identity, secrets, the *Harness^2* paper's bearing, the round-trip measurement, prior art on Windows (Codex, NVIDIA OpenShell, Microsoft's MXC), and the decision to ship the first tools without an operating-system sandbox | Its placement decisions are replaced by `ToolCalling.md`; the reading and measurements stand. Phase 1 measured a warm named-pipe round trip at about 7 us median against about 14 ms to start a process per call |

### Applications

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [ChatConfiguration.md](ChatConfiguration.md) | Design | Chat's layered configuration | |
| [Apps/AssistantMenu.md](Apps/AssistantMenu.md) | Design | Mila Assistant's menu: in the window's title bar on Windows and Linux, the system's menu bar on macOS, one definition drawn both ways, its keys, its menus | Round 1, 2026-11-29: File, Edit, View and Help decided (Todd); built on Windows at `0.21.0-dev+173`, macOS and Linux not yet |
| [Apps/AssistantStoreProtection.md](Apps/AssistantStoreProtection.md) | Design | What Mila remembers, sealed at rest with a key in each platform's credential store | Admitted to v0.21.0 by Todd 2026-12-06; proposed, four choices for Todd in section 9 |
| [Apps/AssistantWorkspaceNodes.md](Apps/AssistantWorkspaceNodes.md) | Design | The Workspace and its projects as nodes: what a node fixes, its journal's envelope, the record rebuilt from it, and the tree of `within` | Round 1, 2026-12-09, from MilaVision 1.2 and 14 question 11; phases 1 to 3 built on Windows, macOS and Linux not yet; four questions for Todd in section 11 |
| [Apps/AssistantMasterSession.md](Apps/AssistantMasterSession.md) | Design | One master chat the person talks to, with full autonomy, its sessions the person's chats; the workers it decides to use; each project's *Sessions*, the work done there for a chat by the master or its workers; a chat's end; and a model's state saved and restored so sessions take turns on one cache | Round 2, 2026-12-14, worked out with Claude Duet and read against the code; decided by Todd (section 2), in v0.21.0; supersedes `AssistantWorkspaceNodes.md` 5.3's chats; the supervisor later; today's chats not kept; nothing built; no question open |
| [Apps/AssistantProjectApps.md](Apps/AssistantProjectApps.md) | Design | A project's app: a view Mila writes from a kit of its parts and changes in sessions, its input conversational, the frame that holds it (MCP Apps' protocol), the project's data and the data tools it reads, and connectors, files first, then MCP servers and devices | Round 1, 2026-12-11, in v0.21.0; Todd decided its direction (section 2), the rest proposed; nothing built; the implementation plan in section 12, Windows first with Gemma 4 26B-A4B, four decisions still open in 12.1; questions in section 13, G answered |
| [Apps/AssistantPersonRecord.md](Apps/AssistantPersonRecord.md) | Design | What Mila knows of the person: learned in chats and by processes, each entry said or inferred, seen and deleted in Settings | Direction decided 2026-12-06 (Todd); phase 1 (during a chat) proposed and being built, phases 2 and 3 not |
| [Apps/AssistantOnboarding.md](Apps/AssistantOnboarding.md) | Design | Mila Assistant's first run, and the model the planner suggests for the computer | Round 3 built at `0.21.0-dev+146`; round 4, 2026-11-18, proposes contacting the publisher only when the person asks. Answers provisional; iterated with Todd round by round |
| [Apps/AssistantInterface.md](Apps/AssistantInterface.md) | Design | How a person works with Mila Assistant: a sidebar, a workspace overview, projects that open on their summary, chats that need no project, Mila as a bar at the foot of one pane that takes the person where they ask, what was made and where it came from, plans and their runs, and the phases that build it. Its working prototype is `Apps/AssistantInterface.prototype.html` | Round 3, 2026-11-18, holds the unbuilt phases to `Direction/MilaVision.md` (what content may cause, what leaves the computer, one store), its recommendations taken by Todd. One workspace per person and general-purpose chats with no activity cards decided; phases 1 to 3, T1, T2, 4 (projects), 8 (what was made) and 5 (going somewhere and finding) built, 6 (Mila proposes) built and not yet measured, their remainders open; release Todd's |
| [Apps/AssistantProjects.md](Apps/AssistantProjects.md) | Design | A Mila Assistant project as one root folder: history of every change in it with restore, the Project Explorer showing the root, two dock sites the sidebar and the explorer move between, the structure worked on with Mila, a chat as a session whose end updates the project, and the project's timeline of chats | Round 1, 2026-11-28, Todd's direction and Claude's recommendations taken as the starting point; nothing built; phases 1 to 4 in v0.21.0, 6 and 7 settled at the walk-through; questions A to J open |
| [Apps/AssistantWindowPrograms.md](Apps/AssistantWindowPrograms.md) | Design | A program with a window that a Code Project builds, run contained beside Mila on the person's own desktop: the grant and its warning, the ways out that stay open and what narrows them, the `run_program` tool, the host's window mode, and the tests to run on Windows | Round 1, 2026-12-16, beside Mila on the person's desktop decided by Todd for now; Windows part built at `0.21.0-dev+201`, automated tests passing, hand measurements (`Notebooks/MxcConformance.md` 7.9) not made; macOS and Linux missing |
| [Apps/MilaAssistant.md](Apps/MilaAssistant.md) | Design | Mila Assistant for end users (`Apps/Assistant/`): organised around activities rather than models, the presentation-versus-session split, the session as its own process, the JSON-lines message schema, the layout | Draft, 2026-10-20. Phases 1 to 4 built; name and audience decided 2026-10-24; activities over models decided 2026-10-26 (phase 6 not built); open decisions in section 9 |
| [PythonBinding.md](PythonBinding.md) | Design | The Python binding as a product, and its samples | |
| [DotNetBinding.md](DotNetBinding.md) | Design | The C ABI over the binding surface (`MilaNative`, `mila.h`), and the C# library that projects it through P/Invoke | Draft, 2026-10-21; experimental until v0.22.0 or later. Phase 1a (the contract and the C# library against a mock) is written for a cloud session; open decisions in section 8 |
| [InferenceServerWire.md](InferenceServerWire.md) | Design | How the inference server turns each API's request into one conversation and one parsed reply back, with no family knowledge | Draft; depends on `ModelHandle.md` Phase 2, and amends its 3.4. Open decisions in section 10 |
| [Notebooks/SessionInventory.md](Notebooks/SessionInventory.md) | Notebook | Every job of Chat's session library (`MilaChatSession`) and where each goes once an agent is a model and a session, 2026-10-27 | Decisions carried to `Direction.md` 4.3 and `MilaAssistant.md` 7; its five decisions agreed 2026-10-27 (Todd) |
| [Notebooks/CpuOperationsRetirement.md](Notebooks/CpuOperationsRetirement.md) | Notebook | Retiring the CPU compute operations, 2026-10-11 | Decided: the CPU compute operations go, the CPU device and the CUDA-off build stay. Blocked on coverage: the training spine is proven only on CPU, and two Qwen 4 operations exist only on CPU |
| [Notebooks/MilaCommandLineReview.md](Notebooks/MilaCommandLineReview.md) | Notebook | Review of the `mila` command line utility, 2026-10-10 | What the user's commands are and where they live: `Apps/` (Chat, Server, Tools/Store), the `mila-` lowercase-hyphen names, `mila-store`'s scope, no front door to the apps, and `mila-package` not shipped in v0.21.0. Open: how a MIS-only user gets a model, the fit column |
| [MilaISCodexAgent.md](MilaISCodexAgent.md) | Design | The inference server's bridge from OpenAI Responses tool schemas to Llama's tool format | Describes code that ships: `protocols/openai/tool_bridge.py`, imported by `responses.py`. Written 2026-05-15 against Llama 3.2 3B; not re-read against today's bridge |

### Release

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [ReleaseAutomation.md](ReleaseAutomation.md) | Design | Where each check runs | Draft |

---

## Archive

Documents that no longer decide anything. Each stays where it is, so its citations resolve; read it as
history, and read what superseded it for how things work now.

| Document | Was | Superseded by | Archived |
|---|---|---|---|
| [ToolCalling.md](ToolCalling.md) | Version 0.1 plan for tool calling in the inference server, against Llama 3.1 8B FP8 at alpha.4 | What shipped instead of it. Its central decision — parse Llama's calls in C++ through a pybind11 `parse_tool_call`, gated by `MILA_TOOL_CALLING_ENABLED` — was not built: the server parses Llama's calls in `protocols/openai/tool_bridge.py` (`MilaISCodexAgent.md`), and Gemma's and Qwen's through the library's grammar bindings, `gemma_parse_tool_call` and `qwen_parse_tool_call` (`GemmaChatProtocol.md`; `ModelFamilyParity.md` 3.3). Neither the binding nor the flag exists | 2026-09-29, after a reading |
