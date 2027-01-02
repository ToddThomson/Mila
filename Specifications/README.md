# Specifications

The design documents behind Mila, and the journals that tell how they were designed and built. This index is the
list: every file here but a journal has one row, added in the commit that adds the file.

---

## Roles

Every document plays one of these roles. The role decides how it is edited and whether it can be cited as
deciding anything.

| Role | What it is | How it changes |
|---|---|---|
| **Design** | The design of record for one area: the design, its phases, and the implementation notes that still matter. Where one exists it decides, and a decision that contradicts it is either wrong or an edit to it (CLAUDE.md, *Key Specifications*). | Edited in place; always current. |
| **Journal** | The story of a spec as it is designed and built, in dated prose entries. It decides nothing. | Added to as we go. |
| **Notebook** | Dated evidence, from before journals. True as of its dates, never current. | No new ones. |
| **Plan** | Work with gates and open decisions, spanning several areas. | Drains as the work lands. |
| **Direction** | Positioning and the release arc. | Rarely, by discussion. |

## Rules

1. **What the work needs is in the design:** each phase's gate, written before its run, and its result; measurements that
   still hold, with their conditions; what was tried and lost, and why. A new figure replaces the old one, which git keeps.
   A decision made in a plan is carried to the design that owns the area in the same change: `MixtureOfExperts.md` still
   planned FP4 and CUTLASS for the 26B-A4B after `ModelFamilyParity.md` §9 item 14 had decided that a model runs in the
   format its producer trained.
2. **A journal sits beside its spec** as `<Spec>.Journal.md`, and moves with it. The notebooks written before journals stay
   in `Notebooks/`, cited for evidence and never as the authority on a design.
3. **A document that no longer decides anything moves to `Archived/`,** under the folder it was in
   (rule 5). Its row leaves its folder's table for the *Archive* heading at the end, naming what superseded
   it or where its decisions went. That is a design another has replaced, and a plan or a notebook whose work is finished
   and carried to the design that owns it (rule 1). A document is archived after a reading, never on its date alone. A
   shipped design is not finished while live code still follows it: it stays the design of record for that code. A
   notebook with a question still open stays in `Notebooks/`.
4. **A move is its own commit**, with every reference updated and a search showing no old name left.
5. **A document's folder is the source folder it designs,** by the same name and case. A folder of `Lib/Src` keeps its path
   below it (`Lib/Src/Dnn/Samplers` is `Dnn/Samplers/`), as `Lib/Tests` does; `Lib`'s other folders and the repository's
   own go by their names (`Bindings/`, `Tests/`, `Tools/`, `Apps/`, `Publishing/`). A document that spans several goes where
   its main type is defined, or in their common parent. When a source folder is renamed, its specs' folder is renamed with
   it. `Direction/`, `Writing/`, `Notebooks/` and `Archived/` have no source folder, and only this index is at the top.
6. **A file name is used once in the whole tree, `Archived/` included,** and a move keeps it, so that a citation by name
   alone (`GqaMemory.md`) still finds its file.

---

## Index

One section for each folder, in the order of the source, with the notebooks on it among its rows; the *Archive* heading at
the end lists the documents that no longer decide or record something live. *Notes* records only what has been checked.
"Read before relying" means a status line or target is out of date and the rest has not been re-read.

### Direction

Where Mila is going. No source folder.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Direction/Direction.md](Direction/Direction.md) | Direction | Mila's trait, layering and release plan from v0.21.0 | Supersedes `MilaProductFamily.md` after the v0.20 tag. Its 1.3 points to `Direction/MilaVision.md` for the product |
| [Direction/MilaVision.md](Direction/MilaVision.md) | Direction | Where Mila is going, and what all work builds towards: Mila Assistant as the top-level product, a safe, secure, private and local personal assistant for a person's digital life, on an equally important library; its promises, Personal Context, what content may cause, and the small steps towards it | Written 2026-11-18; each statement marked decided, current thinking, proposed or open |
| [Direction/DynamicDeployment.md](Direction/DynamicDeployment.md) | Direction | Many agents with their own state on a local machine's compute: batching as the way to scale, the master on the main device with agents on a smaller model beside it, what one device does instead, interactive and procedural work, and deployment as a decision made again whenever the person's context changes, towards following the workspace graph | Round 1, 2026-12-17; round 2, 2026-12-19, adds the supervisor, experts in host memory and a disk tier (section 13); round 3, 2026-12-25, adds the arrangements on one device and two, their costs and a first measurement (section 14); each statement marked decided, current thinking, proposed or open; one measurement made (14.6), nothing of the design built. Section 10 maps where it overlaps and conflicts with other specs, and 10.1 those brought in line |
| [Direction/MilaProductFamily.md](Direction/MilaProductFamily.md) | Direction | The product definition v0.20 shipped under | Superseded from v0.21.0; `Direction.md` carries its Agentic design by reference, so it is archived only once nothing cites it as live |
| [Notebooks/MilaVisionEvidence.md](Notebooks/MilaVisionEvidence.md) | Notebook | The evidence behind the vision: the claims of a ChatGPT design chat sorted, what was read in the tree, external sources, and everything that can leave the machine, 2026-11-18 | Evidence for `Direction/MilaVision.md` |

### Dnn/Compute

Operation dispatch, precision, the decode graph and observation.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Compute/OperationDispatch.md](Dnn/Compute/OperationDispatch.md) | Design | Compile-time operation dispatch through `OperationTraits` | |
| [Dnn/Compute/Compute.md](Dnn/Compute/Compute.md) | Design | Mixed-precision CUDA compute: precisions, memory layout and alignment, BF16 arithmetic, gradient and master-weight types | Read 2026-12-22: sections 5 to 11 stand; 2 to 4 and 12 are replaced by `OperationDispatch.md`. Cited by no file |
| [Dnn/Compute/Observability.md](Dnn/Compute/Observability.md) | Design | Looking into a running network | Built in v0.20 |
| [Dnn/Compute/DecodeGraph.md](Dnn/Compute/DecodeGraph.md) | Design | Replaying a decode step as one recorded graph, and the contract every decode op keeps | |
| [Notebooks/Workspaces.md](Notebooks/Workspaces.md) | Notebook | Survey of the five shared-buffer mechanisms, 2026-08-23 | Its own status: "not a design of record"; decisions owned by `MemoryFootprint.md` |
| [Notebooks/DeviceAssumptions.md](Notebooks/DeviceAssumptions.md) | Notebook | Where the library, the applications and the bindings assume the device is CUDA, each site sorted correct, wrong or stale, 2026-11-07 | Evidence for `Deployment.md` 12.8 and for where device and precision are chosen; ahead of `Dnn/Compute/Devices/Metal/MetalBackend.md` Phase 8 |

### Dnn/Compute/Devices/Metal

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Compute/Devices/Metal/MetalBackend.md](Dnn/Compute/Devices/Metal/MetalBackend.md) | Design | Mila on Apple M-series GPUs: how a capability is checked across chips, which precision runs where, the matrix paths, memory, the build, and the phases | Agreed 2026-11-04 (decisions in section 10); phases 0 to 4 passed, 5 and 6 in progress; full parity with Windows in v0.21.0 |
| [Notebooks/MetalMatrixPath.md](Notebooks/MetalMatrixPath.md) | Notebook | Phase 2 of the Metal backend: its gate, own kernels and TensorOps tuned and compared on Llama's shapes in every weight format, and the BF16 anomaly explained |
| [Notebooks/MetalQuantizedWeights.md](Notebooks/MetalQuantizedWeights.md) | Notebook | Phase 5 of the Metal backend: its gate, every weight format and the FP8 KV cache as operations, and Llama 3.2 3B and 3.1 8B in FP8 and FP4 |
| [Notebooks/MetalGemma.md](Notebooks/MetalGemma.md) | Notebook | Phase 6 of the Metal backend, Gemma 4 12B in Q4_0: its gate against HuggingFace FP32 on the package's decoded weights, and the operations Gemma adds |
| [Notebooks/MetalRates.md](Notebooks/MetalRates.md) | Notebook | The M1 Pro's rates for Llama 3.2 3B, Llama 3.1 8B and Gemma 4 12B next to llama.cpp and MLX, Gemma's decode timed kernel by kernel, and the sampler and RMSNorm changes that moved it | Measured 2026-11-07 |

### Dnn/Components

`Attention/GQA/`, `Embeddings/`, `FFN/`, `Linear/` and `MixtureOfExperts/`.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Components/Attention/GQA/GqaFlashAttention.md](Dnn/Components/Attention/GQA/GqaFlashAttention.md) | Design | Fused prefill attention | Shipped: every family's BF16 prefill since `0.21.0-dev+13`. Its iterations 1 and 2 are history |
| [Dnn/Components/Attention/GQA/GqaDecodeAttention.md](Dnn/Components/Attention/GQA/GqaDecodeAttention.md) | Design | Decode attention on the tensor cores | |
| [Dnn/Components/Attention/GQA/GqaAttentionExtent.md](Dnn/Components/Attention/GQA/GqaAttentionExtent.md) | Design | Attended length against physical stride in unbounded prefill | The cuBLASLt fallback's design alone (FP32 builds, head sizes the fused kernel does not serve). Read 2026-12-22: live code still follows it, so it is not archived; it retires with that pipeline |
| [Dnn/Components/Attention/GQA/GqaMemory.md](Dnn/Components/Attention/GQA/GqaMemory.md) | Design | Reducing GQA's buffers (Llama 3.2 3B era) | Read 2026-12-22: Phases 1 and 2 complete, Phase 3 deferred (`Issues/Future.md`). Archive candidate once training's expanded layout is settled; code cites it for that |
| [Dnn/Components/Attention/GQA/RopeInAttention.md](Dnn/Components/Attention/GQA/RopeInAttention.md) | Design | RoPE fused into attention, and what the cache would store | Draft; no code. Its two measurements passed 2026-10-01; section 6's design awaits agreement |
| [Dnn/Components/Embeddings/WeightTying.md](Dnn/Components/Embeddings/WeightTying.md) | Design | One table for a tied embedding and output head | Built for Gemma; Llama 3.2 still loads two |
| [Dnn/Components/FFN/FfnAndMoE.md](Dnn/Components/FFN/FfnAndMoE.md) | Design | The feed-forward component family, and the MoE decision (grouped GEMM over stacked experts) it constrains | The MoE design itself is `MixtureOfExperts.md` |
| [Dnn/Components/Linear/Fp8ActivationPrefill.md](Dnn/Components/Linear/Fp8ActivationPrefill.md) | Design | The FP8-activation prefill GEMM for FP4 weights | |
| [Dnn/Components/MixtureOfExperts/MixtureOfExperts.md](Dnn/Components/MixtureOfExperts/MixtureOfExperts.md) | Design | The MoE path: router, stacked expert bank, execution, kernels per weight format, expert residency | Family-neutral; Gemma 4 26B-A4B (`Gemma.md` §10) and Qwen 4 35B-A3B (`Qwen4-MoE.md`) run on it |

### Dnn/Core

`Components/` and `Generation/`.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Core/Components/MemoryFootprint.md](Dnn/Core/Components/MemoryFootprint.md) | Design | Predicting what a load allocates, without allocating it | |
| [Dnn/Core/Generation/PromptCaching.md](Dnn/Core/Generation/PromptCaching.md) | Design | KV prefix reuse across calls | Section 4.8: the two positions a family that cannot rewind can return to |
| [Notebooks/TransformerApiReadiness.md](Notebooks/TransformerApiReadiness.md) | Notebook | Pre-v0.20 review of `GemmaTransformer`'s public API | Findings only; item 6 answered by `Observability.md`; `LanguageModelNetwork.ixx` cites items 2, 7 and 8 for its shape |

### Dnn/Models

What covers every family is at its top; `Gemma/`, `Qwen/` and `Qwen4/` hold a family's own.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Models/ModelFamilyParity.md](Dnn/Models/ModelFamilyParity.md) | Plan | The parity matrix, each family's stages, and their open decisions | Decisions carry to each area's design (rule 1). Qwen 4's column since 2026-12-27. Candidate to split: the matrix is standing, the plan drains |
| [Dnn/Models/Gemma/Gemma.md](Dnn/Models/Gemma/Gemma.md) | Design | The Gemma 4 chassis; §10 the Gemma 4 26B-A4B — configuration, topology, Q4_0 format, memory, the bar | |
| [Dnn/Models/Gemma/GemmaChatProtocol.md](Dnn/Models/Gemma/GemmaChatProtocol.md) | Design | Gemma 4's turn and tool protocol, and Chat's implementation of it | The library implements it; Chat no longer has a copy |
| [Dnn/Models/Gemma/Gemma4Modality.md](Dnn/Models/Gemma/Gemma4Modality.md) | Design | Image, video and audio input for Gemma 4: the 12B's embedders, the 26B-A4B's vision tower, bidirectional image spans, and how every application passes media | On CUDA the 12B answers about a picture's file in Mila Assistant on Windows, and the 26B-A4B about one in the library, its tower whole on the card; the tower in host memory, the published packages, Chat, the inference server and Metal are not built. In v0.21.0 every application takes images, for every model that accepts them (5.7); video is done last, if there is time (5.8), and audio is v0.22.0's. Both vision towers are in: the 26B-A4B's here, Qwen 4 35B-A3B's in `Qwen4-MoE.md` 2.1 |
| [Dnn/Models/Gemma/Gemma4Experts.md](Dnn/Models/Gemma/Gemma4Experts.md) | Design | Gemma 4 26B-A4B with part of its experts in pinned host memory: what it is worth on 16 and 12 GB cards, the planner's rule, what Qwen 4's split shares with it, and every file it touches | Context before experts and the order of work are decided; nothing built, and the model runs only whole |
| [Dnn/Models/Gemma/Gemma4Mtp.md](Dnn/Models/Gemma/Gemma4Mtp.md) | Design | Speculative decoding of Gemma 4 12B and 26B-A4B with Google's draft models | Built and measured on both; both packages carry their drafter, and a 16 GB card leaves the 26B-A4B's out unless asked for a short context. Supersedes `SpeculativeDecoding.md` for Gemma |
| [Notebooks/Gemma4MoE.md](Notebooks/Gemma4MoE.md) | Notebook | Gemma 4 26B-A4B, phases 1-9 | Decisions owned by `Gemma.md` §10 and `MixtureOfExperts.md`; carries the map from the section numbers it cites to where they moved. Keeps its name because code cites it by name |
| [Dnn/Models/Qwen/Qwen3.8.md](Dnn/Models/Qwen/Qwen3.8.md) | Design and notebook | The Qwen 3.8 27B chassis, and its measurements | Deprecated (2026-12-27): Qwen 4 27B replaces it; the v0.20 package still loads |
| [Dnn/Models/Qwen4/Qwen4.md](Dnn/Models/Qwen4/Qwen4.md) | Design | The Qwen 4 architecture (`qwen4_exp`): gated residual, sparse attention, n-gram embedding, and what a Qwen 4 27B port builds | Written from the Qwen3.8-Flash-Next preview. Its operations are built and serve the 35B-A3B (`Dnn/Models/Qwen4/Qwen4-MoE.md`); the 27B, which replaces Qwen 3.8, has no official release yet, and section 10 waits for its config |
| [Dnn/Models/Qwen4/Qwen4-MoE.md](Dnn/Models/Qwen4/Qwen4-MoE.md) | Design | Qwen 4 35B-A3B, a general-purpose model: the model, its vision tower (2.1), its fit on DEV-BUILDER, the n-gram table on the SSD, the experts in pinned host memory, the expert cache that keeps decode replayable, expert trades in the background of a reply and copies of experts in the KV cache's empty rows (6.1, both built), and its phased plan | Phases A to C built, and the model runs by its store name on CUDA; its vision tower is built on CUDA, and Mila Assistant answers about a picture with it on Windows; its Metal operations are built and the whole model has not run on a Mac; D to G in progress. Decisions marked; the architecture stays `Qwen4.md`'s and the bank `MixtureOfExperts.md`'s |

### Dnn/Quantization

The weights' formats, and in `KvCache/` the KV cache's policies and its storage.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Quantization/Quantization.md](Dnn/Quantization/Quantization.md) | Design | Weight policies (FP8, FP4, codebook, Q4_0, Q8_0, six bits) and KV-cache compression | Part III's *Decisions, 2026-09-28* are what is built; the draft sections after them are marked |
| [Dnn/Quantization/KvCache/SlidingWindowKvCache.md](Dnn/Quantization/KvCache/SlidingWindowKvCache.md) | Design | The bounded KV ring for sliding-window layers | |
| [Dnn/Quantization/KvCache/SequencePlaces.md](Dnn/Quantization/KvCache/SequencePlaces.md) | Design | Agents of different lengths in one network: a place for each sequence's state, a decode step whose rows name their place and position on the device, and several prompts in one prefill chunk | 2026-12-25; nothing built. The batch it starts from, with one position for every sequence, is measured in `Direction/DynamicDeployment.md` 14.6 |
| [Dnn/Quantization/KvCache/KvCacheGrowth.md](Dnn/Quantization/KvCache/KvCacheGrowth.md) | Design | A KV cache on any backend that reserves its address range at the plan's context and commits memory as the conversation fills it: the contract (no kernel reads a row nobody wrote, the network asks for rows before the work, the plan stays the ceiling), the device's reserve, commit and release, and each backend's way of providing them | Parked, 2026-11-12; nothing built. On CUDA `Dnn/Models/Qwen4/Qwen4-MoE.md` 6.1 proposes another way to use the same memory. Growth defers a plan's demand and does not make it fit the machine: the weights' load is fixed first, then the planner's budget where memory is shared (`Deployment.md` 12.10), and this comes back only if a measurement after both asks for it. Its section 4.2 (no read of an unwritten row) stands on its own |
| [Dnn/Quantization/KvCache/TieredKvCache.md](Dnn/Quantization/KvCache/TieredKvCache.md) | Design | One KV cache over device memory and pinned host memory, for a context the device alone cannot hold | Preliminary, 2026-10-18; no code, and no model Mila runs needs it today. Its section 7 lists what must be measured before it is a design |

### Dnn/Samplers

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Samplers/TokenSampling.md](Dnn/Samplers/TokenSampling.md) | Design | Sampling on the device | |

### Dnn/Serialization

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Dnn/Serialization/ModelSerialization.md](Dnn/Serialization/ModelSerialization.md) | Design | Checkpoints, and why weights are safetensors files | Distribution built; resuming a training run is not started |

### Agents

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Agents/Messages.md](Agents/Messages.md) | Design | What a message holds: text and pictures now, video later; how a picture is opened, checked, decoded on each platform, kept with a chat, returned by a tool and carried by compaction; what is pasted, dropped or attached as outside content; and the design held against *local*, *private*, *safe* and *secure* | Built for Gemma 4 12B and Qwen 4 35B-A3B on Windows, the picture's decoder not yet contained |
| [Agents/ToolCalling.md](Agents/ToolCalling.md) | Design | How a model's tool calls run through `Mila::Agents`: the tool, execution, permissions and the grant that contains a call, the loop and splice, and what the application brings | Agreed 2026-10-25, with no release attached; built to it. The models API has no tools; an MCP client for a project app's connectors is v0.21.0 work, not built. Replaces `ToolBroker.md` as the design of record. Open decisions in section 9 |
| [Agents/ContainedPrograms.md](Agents/ContainedPrograms.md) | Design | How a tool runs a program held to its grant through Microsoft's MXC -- the grant's container, the policy it makes, files with more than one name, a desktop of Mila's own, the switch -- and Mila Assistant's shell as its first use | Agreed, 2026-10-27 and 2026-10-31 (decisions in section 9); built on Windows (2026-10-31) and macOS (2026-12-02), Linux not. On by default in v0.21.0 on all three, not experimental (decision 16) |
| [Agents/AgentTasks.md](Agents/AgentTasks.md) | Design | How an agent carries a task to its end over many responses and knows how it ended: the task, its budget, the autonomy policy, the trace and the task folder, a plan whose steps are tasks, and the seam compaction must leave for them | Agreed 2026-11-03 (decisions in section 10; 8.1 is current thinking). No code but compaction's seam; phase 2 is v0.21.0's, for Mila Assistant's workers |
| [Agents/Scheduler.md](Agents/Scheduler.md) | Design | Many conversations over one model: who gets a place on the device, whose prompt is read and who takes part in each batched step, by a priority for each; for the inference server's requests and Mila Assistant's agents alike | Draft, 2026-12-25; nothing built. `SharedModel`, which it grows from, takes turns (`Apps/Assistant/AssistantMasterSession.md` 8.3) |
| [Agents/Compaction.md](Agents/Compaction.md) | Design | How an agent carries a conversation past its context or its model's reliable depth: the policy, the boundaries it runs at, the summary, what the conversation holds afterwards, and what it costs on each family | Agreed 2026-11-03 (decisions in section 9). Built in `Agent`; the depth that triggers it waits on `ContextProfile.md` |
| [Agents/QuestionAside.md](Agents/QuestionAside.md) | Design | How an application asks its model one short question that never joins the conversation: a chat's name in a prompt of its own, and the conversation set aside for it and put back | Built 2026-12-22 in Mila Assistant, which names a chat with it as the first reply ends |
| [Agents/RepetitionGuard.md](Agents/RepetitionGuard.md) | Design | How Mila notices a model looping inside a response -- the same lines thought over, the same call made over -- and gets it out, in the agent and in the inference server: the two detectors, closing the thought and holding its close, Mila Assistant's thinking budget beneath them, what is reported, where each piece lives | Decided 2026-12-05 (section 11); phases 1 and 2 built and run on Windows, Metal written and not built, the server's phase 3 after v0.21.0. Takes in-response detection from `Agents/AgentTasks.md` 5.2 |
| [Notebooks/MxcConformance.md](Notebooks/MxcConformance.md) | Notebook | What MXC v1.0.1's policy accepts and refuses on Windows and Linux, 2026-10-26 and 2026-10-27, and how Codex and NVIDIA OpenShell set it | Evidence for `ContainedPrograms.md` |
| [Notebooks/CompactionSummaries.md](Notebooks/CompactionSummaries.md) | Notebook | How long a compaction summary runs and what its prompt costs on Gemma and Qwen, at each thinking setting, 2026-11-03 | Evidence for `Agents/Compaction.md` section 9 |
| [Notebooks/AgentLoops.md](Notebooks/AgentLoops.md) | Notebook | How often Gemma 4 26B-A4B loops on a HelloWorld message at `+178` (3 of 50), that Mila's distribution follows HuggingFace's on the stopped run's tokens, and what closing the thought and holding its close do on saved states, 2026-12-01; the guard's phase 0 over every saved conversation, 2026-12-05 | Evidence for `Agents/RepetitionGuard.md` |

### Deployment

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Deployment/ModelHandle.md](Deployment/ModelHandle.md) | Design | How a model's name becomes the object that runs it | Draft; decisions in its section 10 |
| [Deployment/Deployment.md](Deployment/Deployment.md) | Design | The deployment planner: context length, prefill chunk, devices | 12.10: how the machine's memory is shared (desktop or dedicated), a direction of 2026-11-12, not decided. 12.12: a device has one owner program, decided 2026-12-26, not built |
| [Deployment/ModelSelection.md](Deployment/ModelSelection.md) | Design | How the planner uses Mila's measurements of a model: the reliable depth as the automatic context's ceiling, and models ranked for a use case | Round 1, 2026-11-13: recommendations as provisional answers, nothing decided, no code |
| [Deployment/LayerSplit.md](Deployment/LayerSplit.md) | Design | One model's blocks across several devices | Draft; `Deployment.md` Phase 5, after v0.21.0 |

### Distribution

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Distribution/ModelDistribution.md](Distribution/ModelDistribution.md) | Design | Naming, packaging, the manifest and the local store | |

### Networking

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Networking/Network.md](Networking/Network.md) | Design | `Mila::Networking`: the library's outbound networking as a folder of its own below `Distribution` and `Agents`, the platform transports under it, what moves there, and every request through one client | Phases 1 to 4 built 2026-11-15 |
| [Networking/HttpClient.md](Networking/HttpClient.md) | Design | The HTTP transport behind fetching | Built. Its layer is `Networking/Network.md` |

### Bindings

`Lib/Bindings`.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Bindings/PythonBinding.md](Bindings/PythonBinding.md) | Design | The Python binding as a product, and its samples | Built and published; on a Mac it is `BACKLOG.md` work |
| [Bindings/DotNetBinding.md](Bindings/DotNetBinding.md) | Design | The C ABI over the binding surface (`MilaNative`, `mila.h`), and the C# library that projects it through P/Invoke | Draft, 2026-10-21; experimental until v0.22.0 or later. Phase 1a (the contract and the C# library against a mock) is built; 1b, over the real library, is not; open decisions in section 8 |

### Tests

`Lib/Tests`.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Tests/Testing.md](Tests/Testing.md) | Design | Component test methodology | |
| [Tests/Testing.LoadedModels.md](Tests/Testing.LoadedModels.md) | Design | How the tests of the whole Qwen 4 35B-A3B load the published package once and share it | |
| [Tests/Testing.Tensors.md](Tests/Testing.Tensors.md) | Plan | Coverage worklist for the Tensor suite | Core `Tensor.ixx` done; the wider `Tensors/` tree open. Ten test files cite it for the value-type archetype. Drains when every row is covered |

### Tools

`Lib/Tools`: what its measuring tools measure, and how.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Tools/ContextProfile.md](Tools/ContextProfile.md) | Design | Measuring a model configuration at each context length it holds: fit, loss by band, recall, instruction retention, tool calls, turn cost | The fit, loss, recall and tool-call arms built (`Lib/Tools/ContextProfile`) and run; section 8 holds the results |
| [Tools/ModelEval.md](Tools/ModelEval.md) | Design | Standard task benchmarks run paired against a reference engine: arms, controls, statistics, the noise floor, and the model card's quality claim | Draft; the tools for Phases 1 to 4 built (`Tools/Evaluation`: IFEval, GSM8K, RULER, BFCL; transformers, MIS and llama.cpp arms), only a smoke run on real weights so far; Phase 8 (Qwen 3.8 for agentic work) planned, its BFCL handler built 2026-10-18 and run at the model's defaults |

### Profiling

`Lib/Profiling`: how Mila's rates are measured beside another engine's.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Profiling/PerformanceComparison.md](Profiling/PerformanceComparison.md) | Design | The website's comparison with llama.cpp: its cells, what makes one fair, and what the page may claim | The script runs two of the five models |

### Apps/Assistant

Mila Assistant.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Apps/Assistant/MilaAssistant.md](Apps/Assistant/MilaAssistant.md) | Design | What Mila Assistant is and how it is built: its features and the spec that decides each (1.1), the window and the session as two processes, the JSON-lines message schema between them, the tools of the whole app, settings, and what is shipped on each platform | Current 2026-12-27; the features, the schema and the two processes built, the limits panel (3.6) not |
| [Apps/Assistant/AssistantInterface.md](Apps/Assistant/AssistantInterface.md) | Design | How a person works with Mila Assistant: the workspace, a project's page, going somewhere by asking, search over past chats, what content may cause and what leaves the computer, what was made and where it came from, and the store as it is on disk. Its working prototype is `Apps/Assistant/AssistantInterface.prototype.html` | Current 2026-12-27; the window's look and layout are left to live sessions; section 12 says what is built |
| [Apps/Assistant/AssistantMasterSession.md](Apps/Assistant/AssistantMasterSession.md) | Design | One conversation the person has with Mila, with full autonomy, its chats each in one context; the workers it decides to use; the long session a person starts and can interrupt, and the project's saved plan; a chat's end; and a model's state saved and restored so conversations take turns on one cache | Decided (section 2), in v0.21.0; phases 1 and 2 built on Windows, phase 3 (workers) not; the supervisor later |
| [Apps/Assistant/AssistantWhatTheModelIsTold.md](Apps/Assistant/AssistantWhatTheModelIsTold.md) | Design | What a model starts with, what it looks up by its own calls, and in whose name each thing is said: the person, the app, the master, a worker; one search over the workspace; the person's actions; a project's instructions; and what must hold before search runs without asking, commands with the network first | Decided 2026-12-30; steps 1 to 3 built at `0.21.0-dev+247` and the search at `0.21.0-dev+249`; the setup's greeting and which agents know each other are open |
| [Apps/Assistant/AssistantConversationMemory.md](Apps/Assistant/AssistantConversationMemory.md) | Design | How Mila makes memories from a conversation that is kept whole and never changed: bookmarks, entries and permanent memory, how they come back to the model's context, how a memory is revised and the mark an old passage then carries, and the words Mila and the person share | For discussion, 2026-12-31; that the conversation is fixed and memories are revised is decided, the rest is current thinking or proposed, and nothing is to be built from it yet; what to measure is in section 10, questions in section 11 |
| [Apps/Assistant/AssistantProjectJournal.md](Apps/Assistant/AssistantProjectJournal.md) | Design | One session with the master across every project, the events the app records in it, and a journal each project shows in place of its list of chats: what an entry holds, who writes it and when, the supervisor's part, and the decisions of other specs it would reverse | For discussion, 2026-12-29 and 30, and in part overtaken by `AssistantConversationMemory.md`, which has no journal as a page; the direction is current thinking, everything else proposed, and nothing is to be built from it yet; questions in section 8 |
| [Apps/Assistant/AssistantProjects.md](Apps/Assistant/AssistantProjects.md) | Design | A Mila Assistant project as one root folder: history of every change in it with restore, the Project Explorer showing the root and the programs its builds made, two dock sites, the structure worked on with Mila, what a chat leaves in its project, and where a project's records are kept | In v0.21.0; the root, the explorer, the dock sites and history's recording built, restoring not; section 11 lists what is open |
| [Apps/Assistant/AssistantProjectApps.md](Apps/Assistant/AssistantProjectApps.md) | Design | A project's app: a view Mila writes from a kit of its parts and changes in sessions, its input conversational, the frame that holds it (MCP Apps' protocol), the project's data and the data tools it reads, and connectors, files first, then MCP servers and devices | Round 1, 2026-12-11, in v0.21.0; steps 1 to 4 of section 12's plan built on Windows; questions in section 13 |
| [Apps/Assistant/AssistantWorkspaceNodes.md](Apps/Assistant/AssistantWorkspaceNodes.md) | Design | The Workspace and its projects as nodes: what a node fixes, its journal's envelope, the record rebuilt from it, the tree of `within`, the Workspace Explorer, and Mila changing the workspace by its tools | Built but for the dashboard, search between nodes (6) and the memory's move into `.mila` (7); questions in section 11 |
| [Apps/Assistant/AssistantOnboarding.md](Apps/Assistant/AssistantOnboarding.md) | Design | Mila Assistant's first run, and the model the planner suggests for the computer | Built through round 13 (2026-11-26); iterated round by round |
| [Apps/Assistant/AssistantMenu.md](Apps/Assistant/AssistantMenu.md) | Design | Mila Assistant's menu: in the window's title bar on Windows and Linux, the system's menu bar on macOS, one definition drawn both ways, its keys, its menus | Round 1, 2026-11-29: File, Edit, View and Help decided; built on Windows at `0.21.0-dev+173`, macOS and Linux not yet |
| [Apps/Assistant/AssistantPersonRecord.md](Apps/Assistant/AssistantPersonRecord.md) | Design | What Mila knows of the person: learned in chats and by processes, each entry said or inferred, seen and deleted in Settings | Direction decided 2026-12-06; phase 1 (during a chat) built, phases 2 and 3 not |
| [Apps/Assistant/AssistantStoreProtection.md](Apps/Assistant/AssistantStoreProtection.md) | Design | What Mila remembers, sealed at rest | Undecided (2026-12-27), and not expected in v0.21.0; the design is proposed, its choices open in section 9 |
| [Apps/Assistant/AssistantWindowPrograms.md](Apps/Assistant/AssistantWindowPrograms.md) | Design | A program with a window that a Code Project builds, run contained beside Mila on the person's own desktop: the grant and its warning, the ways out that stay open and what narrows them, the `run_program` tool, the host's window mode, and the tests to run on Windows | Round 1, 2026-12-16, beside Mila on the person's desktop decided; Windows part built at `0.21.0-dev+201`, automated tests passing, hand measurements (`Notebooks/MxcConformance.md` 7.9) not made; macOS and Linux missing |

### Apps/Chat

Mila Chat.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Apps/Chat/ChatConfiguration.md](Apps/Chat/ChatConfiguration.md) | Design | Chat's layered configuration | Built |

### Apps/Server

Mila Server.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Apps/Server/InferenceServerWire.md](Apps/Server/InferenceServerWire.md) | Design | How the inference server turns each API's request into one conversation and one parsed reply back, with no family knowledge | Phases 1 to 3 built from `+68`. Section 1 describes the server before it |
| [Notebooks/MilaCommandLineReview.md](Notebooks/MilaCommandLineReview.md) | Notebook | Review of the `mila` command line utility, 2026-10-10 | What the user's commands are and where they live: `Apps/` (Chat, Server, Tools/Store), the `mila-` lowercase-hyphen names, `mila-store`'s scope, no front door to the apps, and `mila-package` not shipped in v0.21.0. Open: how a MIS-only user gets a model, the fit column |

### Publishing

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Publishing/ReleaseAutomation.md](Publishing/ReleaseAutomation.md) | Design | Where each check runs | Draft; the library's wheels and images alone, not macOS or Mila Assistant's packages |

### Writing

How Mila writes for its users. No source folder.

| Document | Role | Decides or records | Notes |
|---|---|---|---|
| [Writing/EndUserProse.md](Writing/EndUserProse.md) | Design | How to write for the people who run Mila: the reader each surface serves, five rules, and the words to search a draft for | Who counts as a user is `CLAUDE.md`'s, *End-User Prose* |

---

## Archive

`Archived/`, by the same folders. Documents that no longer decide anything: read one as history or evidence, and read what superseded
it for how things work now.

| Document | Was | Superseded by, or finished | Archived |
|---|---|---|---|
| `ToolCalling.md`, version 0.1 (git history; the name is now the live design's) | Plan for tool calling in the inference server, against Llama 3.1 8B FP8 at alpha.4 | What shipped instead of it. Its central decision — parse Llama's calls in C++ through a pybind11 `parse_tool_call`, gated by `MILA_TOOL_CALLING_ENABLED` — was not built: the server parses Llama's calls in `protocols/openai/tool_bridge.py` (`MilaISCodexAgent.md`), and Gemma's and Qwen's through the library's grammar bindings, `gemma_parse_tool_call` and `qwen_parse_tool_call` (`GemmaChatProtocol.md`; `ModelFamilyParity.md` 3.3). Neither the binding nor the flag exists | 2026-09-29, after a reading |
| [Archived/Agents/ToolBroker.md](Archived/Agents/ToolBroker.md) | The per-user tool broker, one local MCP service running every tool in a worker process, as built 2026-10-24 | `ToolCalling.md` (2026-10-25). Its code was deleted at `+100`; its approval round trip and its path and address checks were carried over | 2026-12-22, after a reading |
| [Archived/Dnn/Core/Generation/SpeculativeDecoding.md](Archived/Dnn/Core/Generation/SpeculativeDecoding.md) | A drafter as a compile-time axis with a KV cache of its own, starting from prompt lookup | `Gemma4Mtp.md` (2026-10-04) for Gemma, and `ModelHandle.md` 3.8, which makes a drafter a feature built or not. None of its modules exists, and no ROADMAP theme or backlog entry plans on it | 2026-12-22, after a reading |
| [Archived/Apps/Server/MilaISCodexAgent.md](Archived/Apps/Server/MilaISCodexAgent.md) | The inference server's bridge from OpenAI Responses tools to Llama 3.2 3B's call format, 2026-05-15 | `InferenceServerWire.md`: `tool_bridge.py` was deleted at `+68` (2026-10-14), and the library's protocol reads and writes every family's calls | 2026-12-22, after a reading |
| [Archived/Agents/LocalToolService.md](Archived/Agents/LocalToolService.md) | How the tool broker was reached, 2026-10-23 to 2026-10-24: placement, identity, secrets, prior art on Windows, and the cost of a round trip | `ToolCalling.md`, which replaced its placement decisions. Its reading and measurements stand: a warm named-pipe round trip at about 7 us median against about 14 ms to start a process per call | 2026-12-26 |
| [Archived/Agents/SessionInventory.md](Archived/Agents/SessionInventory.md) | Every job of Chat's session library (`MilaChatSession`) and where each goes once an agent is a model and a session, 2026-10-27 | Finished: the library was dissolved at `0.21.0-dev+108`. Decisions carried to `Direction.md` 4.3 and `MilaAssistant.md` 7 | 2026-12-26 |
| [Archived/Agents/AgentsTargetMerge.md](Archived/Agents/AgentsTargetMerge.md) | What it costs to build `Mila::Agents` inside the `Mila` target, MSVC and Clang, 2026-11-03 | Finished: merged the same day (`Direction.md` decision 2) | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Cpu/CpuOperationsRetirement.md](Archived/Dnn/Compute/Devices/Cpu/CpuOperationsRetirement.md) | Retiring the CPU compute operations, 2026-10-11, and the test coverage moved to CUDA for it | Finished at `0.21.0-dev+60`. The CPU device and the CUDA-off build stay | 2026-12-26 |
| [Archived/Dnn/Models/Gemma/Gemma4InferenceReview.md](Archived/Dnn/Models/Gemma/Gemma4InferenceReview.md) | Review of the Gemma 4 12B generation path, 2026-07-02 | Its recommendations went to `BACKLOG.md`. Five specs and a test cite its sections as evidence | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalPrecisionTiming.md](Archived/Dnn/Compute/Devices/Metal/MetalPrecisionTiming.md) | FP16, BF16 and FP32 math timed on the M1 Pro, with TensorOps and own kernels, 2026-11-04 | `MetalBackend.md` sections 2 and 3 carry what it decided; `Lib/Tools/MetalMatrixTiming` replaced its program | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalDeviceAndMemory.md](Archived/Dnn/Compute/Devices/Metal/MetalDeviceAndMemory.md) | Phase 1 of the Metal backend: device and memory | Passed 2026-11-04 (`MetalBackend.md` section 9) | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalLlamaOperations.md](Archived/Dnn/Compute/Devices/Metal/MetalLlamaOperations.md) | Phase 3 of the Metal backend: each of Llama's operations against a reference in FP16 and BF16 | Passed 2026-11-05 (`MetalBackend.md` section 9) | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalFirstModel.md](Archived/Dnn/Compute/Devices/Metal/MetalFirstModel.md) | Phase 4 of the Metal backend: Llama 3.2 3B in FP16 and BF16 against HuggingFace and Mila's CUDA run | Passed 2026-11-05 (`MetalBackend.md` section 9). Later notebooks take their method from its sections 1 and 4 | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalDecodeAttention.md](Archived/Dnn/Compute/Devices/Metal/MetalDecodeAttention.md) | Attention's decode on Metal rebuilt in two passes, measured against the kernels before it, 2026-11-05 | Built and carried to `MetalBackend.md` 4.4 | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalQwen.md](Archived/Dnn/Compute/Devices/Metal/MetalQwen.md) | Phase 6 of the Metal backend, Qwen 3.8 27B: the operations it adds, and its four-layer build's gate | Passed 2026-11-07 on four layers (`MetalBackend.md` section 9). The whole model never ran on a Mac, and was dropped from 0.21 | 2026-12-26 |
| [Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md](Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md) | Plan for Gemma 4 12B's global-layer (head 512) prefill attention at depth on Metal | Built at `0.21.0-dev+133` and carried to `MetalBackend.md` 4.5 and `Deployment.md` 5. The code cites its facts 13 and 14 and sections 7 and 8. Not run: the rates beside llama.cpp with the built change | 2026-12-26 |
