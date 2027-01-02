# Vnext

**The seed corpus for the next release's backlog.** When the release in flight goes to production,
this is what `BACKLOG.md` is rewritten from, so an item here carries a real intention to do it in
that cycle. That is the difference from [`Future.md`](Future.md), which carries zero commitment:
"we mean to do this next" belongs here, "someday, if the hardware or the reason arrives" belongs
there.

A shortlist, not a plan — tasking happens on promotion, when the next release has a ROADMAP section
and its items can face the real admission test. Triage flow and categories are in
[README.md](README.md); the tag set is [Tags.md](Tags.md).

---

## Warnings-as-errors ratchet

`build` · `ci` · `blocked`

Enforce in **CI only**, never locally; ratchet on the count *not increasing* before demanding zero;
**MSVC first**, since `/WX` across three compilers means the union of three opinions must be zero.
Dormant-but-retained code warns by nature — suppress per-file in CMake pointing at the owning task,
never with `#pragma warning` in module code.

Blocked on isolating third-party warnings first: `/external:I` + `/external:W0` (`-isystem` for
Clang/GCC), targeting third-party header text pulled into Mila's own TUs rather than their sources
— `/W4` at `Lib/CMakeLists.txt:87` is `PRIVATE` and never reached them. Two frictions: those
headers enter through module global module fragments, and `/external:` does nothing for nvcc
diagnostics.

`GroupedQueryAttention.ixx:216`'s C4702 is the case that decides the shape. It is left deliberately —
it self-clears when the GQA training path is built, where a suppression would have to be remembered.
A blanket `/WX` forces it silent; escalating only the defect-class codes leaves it visible.

**Only `RelWithDebInfo` reports C4702, and no watched preset is `RelWithDebInfo`.** Eleven
`unreachable code` warnings appeared there and in no other build type on the identical tree, and only
with testing, samples, adaptors, tools and profiling enabled. Ten were the `copyFromBlob`
fall-through fixed at `+42`; the eleventh was `GroupedQueryAttention::backward`, resolved at `+43` by
refusing at the component boundary — unverified whether MSVC now deduces never-returns through
`attn_->backward` at `Llama.Block.ixx:373` instead. `x64-validate` is Release, so the ratchet has to
decide which build type it watches.

**Clang warns on two operations' `setParameters`.** Clang 22, a library build: it overrides but is not marked `override` in both
operations (`-Winconsistent-missing-override`). MSVC gives neither warning.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/CudaCausalConv1dOp.ixx:58`, `.../DeltaNet/CudaGatedDeltaRuleOp.ixx:64` @ 0.21.0-dev+114

## v0.20 library-frozen tails

`api` · `mila-src`

What is left of the work v0.20's freeze deferred: `contextLength()` is on the Gemma and Qwen models and not on Llama's, the
eager sampler, and the optimizer dispatch, which still does not go through `OperationTraits`. The sampler configuration
and seedable sampling landed with `TokenSampler`.

## A component can declare one workspace and allocate another

`architecture` · `mila-src`

`BuildContext::withInstalledOutput` (`Component.BuildContext.ixx:208`) promises that what a
component says it needs is what it goes on to allocate, and nothing checks that it is. The
workspace factories describe the set of slots and allocate them in the same act, so the two can
only be kept in step by hand: the rule deciding which slots are pooled is written out three times
in `Qwen.ixx` (`:382`, `:602`, `:626`), and the ~6.5 GiB the DeltaNet layers were under-reported by
was one of those sites existing while another did not.

The proposed fix — bind the slots unallocated before `build()`, materialize them inside it — is
written up in `MemoryFootprint.md` §4.5. It changes a core component base class, which is why it
waits.

## Footprint predictions are only checked at whole-model level

`models` · `blocked`

A model's predicted footprint is compared against what it actually built; the blocks and components
underneath it are not, so an error inside one is only caught if it happens to be large enough to
show in the model total. Two cases are owed and neither can be written today.

**Gemma**, per block kind — the local-attention and global-attention blocks share one
max-geometry workspace, and `Gemma.Block.Cuda.cpp` never calls `getRequiredMemory`. Blocked on
Gemma building its workspace inside the private `GemmaTransformer::allocateBlockWorkspace`
(`Gemma.ixx:1110`), so a test has no way to construct one; it needs an exported factory.

**`Rope`**, at leaf level — and it cannot be a plain predicted-equals-built assertion.
`RopeCacheRegistry` keys on (theta, built sequence length, head_dim) and only the first component to ask for
a given key allocates, so the answer depends on the order the test builds things in. Deduplication
at transformer level is already in place.

## GPT-2 cannot report what it would allocate

`gpt` · `mila-src`

Every other family answers "will this fit on my card" before loading anything; GPT-2 does not
implement `getRequiredMemory`, so installing `gpt2-small` and asking Chat about it gets silence.
Eight of its components still throw the base class's by-design "not implemented" error — Gelu,
MultiHeadAttention, Lpe, MLP, SoftmaxCrossEntropy, LayerNorm, Softmax, GptBlock — and the
contract has been landing one family at a time (`Core/Components/Component.ixx:615`), with GPT-2 the one left.

Its footprint is the simplest of the four: no quantization policy, no sliding-window ring, and
learned positional embeddings sized exactly to `context_length`.

**GPT-2 cannot be opened by name, because it has no deployment planner.** Found 2026-10-25 building the architecture list (`ModelHandle.md` 3.3): GPT-2 has a model and a tokenizer, but
its one `load` takes a config and no deployment request, so it cannot be an entry and `gpt2-small` cannot be
opened through the model handle. The spec's proof that adding an architecture is one list entry was GPT-2 (H5).

`Lib/Src/Dnn/Models/Gpt/GptModel.ixx` (`load`); an absence -- no `planDeployment`, no `load( path, request )` @ 1f310d50

## Footprint predictions have never been checked on an unquantized load

`models`

Both footprint suites predict what a model will allocate, load it, and compare against what the
card reports — and both use FP4. An unquantized load, which is what a store name carrying no
`-fp4`/`-fp8` suffix gets, has never been confirmed against real VRAM at all.

The case to add is `llama-3.2-3b-it` at BF16: predicted around 6.3 GiB, fits the 12 GB card, and
must not spill.

## Predicted and measured VRAM disagree, and the Windows counters cannot settle it

`models` · `measured`

The prediction and the measurement differ by about 1.0 GiB on Gemma and 0.45 GiB on Llama, with no
explanation. Scratch memory was measured and is not the cause. The cheap next step is per-allocation
rounding — read `MemoryAllocationStats::allocationCount` and divide, importing
`Compute.MemoryResourceTracker` directly since `Mila.ixx:95` comments the re-export out. Anything
under ~0.1 GiB is noise. (The larger Qwen gap was a different defect — un-pooled per-layer
transients — and its numbers must not be folded in.)

The instrument is part of the problem. On Windows `cudaMemGetInfo` cannot see memory the driver has
spilled to system RAM, so every measurement reads low; settling the gap means measuring with the
per-process counters Task Manager reads, `\GPU Process Memory(pid_N*)\Dedicated Usage` and
`\Shared Usage`. `MemoryFootprint.md` exists to answer "will this model fit" and does not yet say
which counter to trust.

**Gate B's residual bound fails in the dev container, and points at driver rounding.** Both families
on the 5060 Ti at context 8192: Gemma predicted 8.314 GiB against 8.604 consumed, residual
**0.290 GiB**; Llama predicted 9.811 against 10.078, residual **0.267 GiB**. The bound is 64 MiB.
What fails is only that bound — `predicted == reported` and `predicted <= consumed` both hold, so
the Models criterion (a reported footprint matching what a load allocates) is not what broke. Both
residuals sit at the rounding magnitude `MemoryFootprint.md` §11.8 records for Gemma 4 12B (0.27 GiB
at 1024 rows), and §11.10 flags Linux driver rounding as the one thing in that rule never measured.
First step is one reading: what `cuMemGetAllocationGranularity` returns in the container, against
the 2 MiB both Windows cards report. If it is coarser, the prediction is low by construction and the
bound is innocent.

Two things made this weaker evidence than it looked. The bound was **skipped whenever every visible
CUDA device drove a display** (`GemmaModel.Footprint.Cuda.cpp:290`), so a green Windows run may never
have executed it and the container may have been the first place it ever ran. And Docker Desktop is
WSL2-backed, which reaches the GPU through the Windows driver — §11.10 rules WSL2 out as a stand-in
for native Linux, so this is not the native-Linux number that section is waiting for.

**The first suspicion is confirmed: the bound had never run on native Windows, and it fails there
too.** Measured 2026-09-20, RTX 4070 pinned alone by UUID with `display_active: Disabled`, context
8192: Gemma 4 12B FP4 predicted 8.314 GiB against 8.572 consumed, residual **0.257 GiB**; Llama 3.1
8B **0.238 GiB**. Against the bound of 64 MiB.

Four measurements now exist and no single cause fits them:

| Card | Platform | Display | Gemma 4 12B | Llama 3.1 8B |
|---|---|---|---|---|
| RTX 4070 | native Windows | attached | 354-1180 MiB | 321, 369 MiB |
| RTX 4070 | native Windows | **disabled** | **257 MiB** | **238 MiB** |
| RTX 5060 Ti | native Windows | headless | 6-20 MiB | 21 MiB |
| RTX 5060 Ti | dev container | — | 290 MiB | 267 MiB |

Two axes are unexplained rather than one. **The display is not the whole account on the 4070** — a
quarter of a gigabyte survives turning it off, which is what 11.5's table attributes entirely to the
Windows budget cut. And **the platform matters on the 5060 Ti** — 6-20 MiB natively against 290 in
the container, on the same card. Driver rounding would explain the container and the 4070; it does
not explain why the 5060 Ti reads twenty times lower natively for the same model.

The bound was removed at `rc.1+27` (`MemoryFootprint.md` 11.5, superseding note), so this entry is
now the only thing tracking the number, and the 64 MiB figure never held anywhere except the one
card-and-platform combination the old test happened to select. The cheap reading named above --
`cuMemGetAllocationGranularity` on both cards and in the container -- is now the first step for both
axes, not just the container.

## Llama's Q, K and V views may not be contiguous

`llama`

The three splits of `qkv_out` at `Llama.Block.ixx:132` are taken as views, and the attention kernel
assumes a layout they may not have. Held to be benign rather than fixed: Llama's token-for-token
agreement with the HuggingFace reference is the evidence — a live aliasing defect could not produce
matching output. Worth confirming directly if that parity is ever re-established at a different
precision or on a different attention path.

## Nothing pins the training primitives independently of the samples

`training` · `ci`

v0.20 ships MNIST and Bard running and tested — that is the training claim, and it is met. What a
working sample cannot show is *which* piece is right: it proves the parts connect, not that the
optimizer steps in the right direction or that a loader hands over what it promises. When one of
them breaks, the sample says so and nothing says where.

The suite underneath is what closes that, and it is the whole of what was deferred:

- **Data-loader contracts.** `TokenSequenceLoader` is done. `MnistDataLoader` is not — normalization,
  one-hot targets, shuffle-on-reset, and the IDX magic number. Pin the TokenId signedness contract
  in the same pass (`TokenSequenceLoader.ixx:44`).
- **The AdamW debug output.** Strip or gate the debug `printf`s in `CudaAdamW.cu` — a shipped
  optimizer should not print to stdout.
- **A sample-independent training-loop integration test.** The MNIST spine is covered by
  `Network.Cuda.cpp`; a GPT-2-stack analogue for the Bard spine is not, nor is the
  `Core/Network.cpp` delta.
- **Mode-transition coverage.** Assert that moving between training and runtime mode allocates and
  skips gradient buffers correctly. Three `REVIEW:` markers are the invariant, each guarding a state
  believed unreachable: `TokenEmbedding.ixx:221`, `Lpe.ixx:187`, `Lpe.ixx:495`.
- **CI gating.** None of the training-path tests run in CI, so coverage can rot silently the way it
  did the first time.

Scope stays FP32 GPT-2 / MLP. BF16 and GQA training are a later release entirely — see
[`Future.md`](Future.md).

- **The backward kernels the samples do not reach.** `Gelu.Fp32.cu:65` records that the shipped
  backward is not the numerically stable `sech^2` form. Sweep the *unmarked* kernels precision twin by
  precision twin too — the RoPE FP32 backward was wrong while its BF16 sibling was correct, in a file
  carrying no marker at all.

## Chat configuration phase 7 — the two `ModelRecord` fields

`apps` · `distribution`

Phases 1 through 5 of the layered resolution have landed and Chat's configuration works. What is
left is the last phase, which reaches into Model Distribution for two fields on `ModelRecord`.
Design and phasing are in `Specifications/Apps/Chat/ChatConfiguration.md`.

## Saving never followed loading to safetensors

`architecture` · `mila-src` · `breaking`

Reading a model is safetensors end to end — `WeightsReader.ixx` and `SafeTensors.ixx`, neither of
which touches a serializer. Writing one is still the original archive stack:
`save_( ModelArchive&, SerializationMode )` is **public and pure virtual** on `Component`
(`Component.ixx:406`) and again on `Network` (`:344`), so every component must implement it — 24
`save_` and 5 `load_` today. Behind it sit
`Serialization/{ModelArchive,ArchiveSerializer,ZipSerializer,SerializationMetadata}.ixx` and
`Tensors/Tensor.Serialization.ixx`: roughly 1,800 lines whose only concrete backend is
`ZipSerializer`, whose only dependency is miniz, and whose only caller in `Lib/Src` is
`GptModel::fromCheckpoint` / `saveCheckpoint` (`GptModel.ixx:177`, `:231`).

**The writer already exists and is already used**, so this is not new machinery — it is pointing
`save_` at the machinery beside it. `LanguageModel::save` (`:173`) writes through
`Serialization::SafeTensorsWriter`. The hierarchical scopes `Network::saveComponentGraph` already
builds — `components/<name>/...` at `Network.ixx:516` and `:609` — flatten to safetensors keys the
way every other framework's checkpoints do, and `__metadata__` already carries the JSON that
`SerializationMetadata` carries now.

Doing it retires ModelArchive, ArchiveSerializer, ZipSerializer and miniz together and leaves save
and load speaking one format. **Do not substitute another container.** Tar was proposed and rejected
 — safetensors is the format, and no zip or tar will ever be needed.

Two things to settle first. Whether component-level checkpoints survive at all: training is the only
thing that wants them, `GptModel` is the only model exposing them, and `save` already
refuses a model reconstructed from a checkpoint (`LanguageModel.ixx:364`). And where the ~46 test
usages across 10 files that construct a `ZipSerializer` go — that round-trip coverage is real and
should move rather than evaporate. `ModelSerialization.md` is the design of record and needs amending
either way.

**miniz goes with it** (moved from the v0.20 backlog at `rc.1+21`; the pin at 3.1.2 is current
upstream, which already meets the release's vendored-dependency criterion). Delete `ZipSerializer.ixx`
(the only `ArchiveSerializer` implementation and the only file naming miniz), the CPM block at
`CMakeLists.txt:228`, the `Mila.ixx:309` re-export, and the `PUBLIC` link plus the two `INTERFACE`
include directories at `Lib/CMakeLists.txt:962` and `:971-973` — which is what makes every
consumer's `import Mila;` recompile a module that includes `<miniz.h>`. Pinning before removal was
declined: a different miniz revision fails the build loudly or yields a
serializer no published path reaches, so it cannot silently change a shipped artifact.

## `gpt2-small`'s installed record predates the licence role

`gpt` · `distribution`

The store copy declares weights and tokenizer only, so the hub repository carries LICENSE and the
local disk does not — the exact split the legal-files change exists to close. The obligation is met
where it is published; only the installed copy is short.

Reinstalling from `Data/Models/Packages/gpt2-small` fixes it, and both blobs are already adopted, so
it costs one small file.

## Editing `mila/__init__.py` alone leaves the build directory stale

`build` · `binding`

`Lib/Bindings/Python/CMakeLists.txt:121` stages it with `copy_if_different` off
`add_custom_command(TARGET MilaPy POST_BUILD)`, which runs only when `MilaPy` relinks — so a change
to `__init__.py` and nothing else leaves `<build dir>/python/mila/` holding the old copy, and a
sample fails with a missing attribute. `add_custom_command(OUTPUT ...)` with `DEPENDS` on the source
is the fix.

Local development only: the wheel packages `__init__.py` from `Bindings/Python/Package/src/mila/`, where
the file is tracked, so nothing stale can reach a published wheel.

## Two models cannot share an execution context

`api` · `mila-src`

`GemmaModel::load` takes a `DeviceId` (`GemmaModel.ixx:130`), not an `IExecutionContext`, so two
models loaded in one process cannot share a stream. `IExecutionContext.ixx:66-74` documents this as
deliberate: an overload would make the activation observer a cross-model leak.

Here to be confirmed or changed rather than because it is known wrong. The type is reachable — it is
the parameter type of the public `TensorOps` transfer functions (`TensorOps.Transfer.ixx:90`) and of
`Component::setExecutionContext` (`Component.ixx:896`), and `MnistClassifier.ixx:84` builds a network
on one.

## CI installs the container's toolchain again instead of building `FROM` the image

`ci` · `build`

`build-pipeline.yml:47` starts from the bare `nvidia/cuda` devel image and apt-installs clang, gcc,
CMake and the rest on every run — the same set `Docker/Dockerfile` already bakes into the dev image.
Two definitions of one toolchain that can drift. Moved from the v0.20 backlog at `rc.1+21`.

## The C++ quick start is not built in CI

`ci` · `build`

CI's CUDA job compiles the library, its tests and the samples in the tree under Clang. The C++ quick start is not among them,
and it is a published surface the website's Get Started tabs link to. It is a standalone FetchContent project, so neither
`x64-validate` nor CI adds it, and `packaging_fetchcontent_consumer` compiles its own `main.cpp`
rather than this one. Its only builder is `Dockerfile.runtime`, which copies it into the devel image.
Configuring it with `-DFETCHCONTENT_SOURCE_DIR_MILA=<tree>` needs no network, which is what a gate
would do. `Samples/QuickStart/Cpp/main.cpp`

## Public Doxygen still describes a world that was refactored away

`docs`

Mechanical drift — `@file`, `@param`, `@tparam` names disagreeing with signatures — is what
Doxygen's own warnings catch and is v0.20 work. This is the half no tool can see: prose that reads
correctly and describes the pre-`OperationTraits` design, on the API a consumer calls.

There is no bounded worklist, which is why it is not release work. It is cleared opportunistically —
a file's prose gets fixed while the file is already open for another reason.

**Chat's tool definitions are documented as written into the system prompt by Chat.** Since `+94` every family's template places the tools itself, and Chat writes none into the system turn; the
comment still says Chat serializes them, with Llama's pythonic wording. Fixing it brings the module under the
one-type rule, and it holds five types.

`Apps/Chat/Src/Chat.SystemPrompt.ixx` (`ToolDefinition`'s comment) @ 5e7de360

## There is no guided reading path through the source

`docs`

Mila's positioning is the stack you can read, and nothing shows a reader where to start. One token's
journey — embed, attend, sample, decode — through the real source, followable by a strong C++
developer unaided. Moved out of v0.20 at `+25`; the ROADMAP criterion and `MilaProductFamily.md`'s
release boundary were narrowed in the same commit.

Shape proposed then: Llama 3.2 3B, BF16, CUDA, the plainest architecture, with short detours to
where Gemma, Qwen and FP4 differ. About ten stops from QuickStart through `LlamaModel::load`,
tokenizer, `TokenEmbedding`, the block, `Linear`'s `OperationTraits` dispatch, lm_head, sampler,
decode loop and detokenize. Link file plus symbol, never `file:line`. Validate by handing it to a
reader with no context. No anchor: the finding is an absence.

## Counting a prompt's tokens needs Python

`api` · `tokenizer`

A C++ user asking whether a prompt fits the context has no command for it. `Lib/Tools/Tokenize`
trains and applies its own `--vocab` file and cannot take a store name. The binding answers it in
one line -- `BpeTokenizer.from_store( name ).encode( text )` -- so the library already carries the
capability and only the C++ surface lacks it. Found while measuring prefill rates, where the prompt
length had to be established before any rate meant anything. The verb once proposed on the `mila`
CLI is out: that tool is `mila-store`, and counting tokens is not a store task
(`Specifications/Notebooks/MilaCommandLineReview.md` section 4) -- where the command lives is open.

## One template parameter, two spellings

`api` · `docs` · `mila-src`

The compute-precision axis is `TPrecision` in most of the tree and `TComputePrecision` in nine files
— 122 occurrences, split along no principle, with `Linear` and `GroupedQueryAttention` each
differing from their own siblings. It has already cost compile errors. The larger half is
`TWeightQuant` where CLAUDE.md mandates `TWeightQuantization`: 97 occurrences over 12 files, three
of them specifications.

`TWeightQuantization` is part of `Linear`'s public template signature, so a consumer meets both
spellings of one axis. Not a blind sweep — `GroupedQueryAttention.ixx` and `CudaRopeOp.ixx` use
both. Same files throughout, so it is one pass.

**`TPrecision` is named for no one thing, and documented six ways where it is documented at all.** The decision is `OperationDispatch.md`'s: the activations' element type and the compute precision, the operation owning anything it widens internally, and through `TWeight`'s default the element type of unquantized weights. The `@tparam` lines say "compute and activation precision", "logits precision", "tensor data precision for this component", "abstract tensor precision", "tensor element type and cuBLASLt compute type" and, in `CudaMoeOp`, "activation and weight precision". `Linear` calls the same parameter `TComputePrecision`. No rule asks for `@tparam` lines; CLAUDE.md's Doxygen rule is the file comment's. 2026-11-07: document it to that meaning and rename it for its context, after the device decisions.

`Lib/Src` (about 109 files declare `TensorDataType TPrecision`, about 38 carry a `@tparam` for it); `Specifications/Dnn/Compute/OperationDispatch.md` line 40 @ 0.21.0-dev+125

## Forty-two module files export more than one type

`architecture` · `apps` · `binding` · `mila-src`

CLAUDE.md requires one exported type per module file, and 46 of 367 `.ixx` files predated the rule
— about 105 new files to split fully (2026-09-19): `Lib/Src` 33 files (~60), Chat 8 (25), Bindings
1 (16, all in `Mila_py.Wrappers.ixx`), Tools 2 (4). `Weight/Policies` was split in the Q4_0 work
(`0.21.0-dev+12`) and `Mila_py.Wrappers.ixx` into partitions in `0.21.0-dev+73`; `Logger` and `DeviceRegistry` in `0.21.0-dev+231`, leaving 42. `Metal`/`Rocm` `MemoryResource` define one type twice across
`#if`/`#else` and are not violations.

Src shapes: a class plus its request/result structs (`ModelStore` has nine types); an enum beside
the one class it configures (seven files); families of one idea
(`LearningRateScheduler`); four `*Registrar` pairs, which should be deleted with
the registrar pattern rather than split. Qwen's two blocks define their workspace inline where
Gemma uses a partition. **Ruled 2026-09-26 (CLAUDE.md):** a type other modules must name gets
its own file; a type only its own file uses is not exported; a nested type is part of its owner only when
it is never used apart from it. An enum only its class's own methods take may be nested, so Src lands
between the ~25 and ~60 estimates, and each file is counted when it is touched. Any module a change
touches is brought under the rule in that change, so this entry drains without a sweep of its own.

## The wider `Tensors/` tree has no coverage beyond `Tensor` itself

`architecture`

Distinct from "The authored test suite is green except for the files still commented out", which is
revival. This is the layer underneath, which
the old suite never covered at all — `TensorBuffer`, the `TensorDataType*` maps, `Partitioning`, and
`Serialization`, plus the `TensorOps.Transfer` device split. New coverage rather than revival.

Eight `REVIEW:` markers already name the exact contracts to pin; `Specifications/Tests/Testing.Tensors.md`
carries them.

## A dispatch row that lies still fails as a constraint cascade

`architecture` · `api` · `mila-src`

The friendly primary-template assert — `OperationDispatch.md` §12 **A** — landed, so a *missing*
`(Op, Device, Precision, Policy)` specialization now reads as a sentence naming the unsupported
combination instead of an incomplete-type puzzle. That is the half v0.20 claims.

What remains is the worse failure mode: a specialization that **exists** but maps to a kernel whose
own constraints fail, so the dispatch table advertises a capability the backend does not have and
the diagnostic is a cascade deep inside the kernel that never names the cause. The fix is the rest of
§12 **B**. Its predicate, `OperationSupported`, exists and the weight and KV-cache dispatches ask it, but
no kernel constraint references it, so the row and the kernel can still drift apart. §12's motivating
case, a BF16 row for a `cuda_gelu_impl` constrained to `float || half`, has been removed from the table. §12 **C**, naming the kernel concepts, is marginal and free as
each op is touched.

**It needs a pass of its own.** §12's Adoption note once paired this with the FP16 removal; FP16 stays, since
Metal computes in it.

## The authored test suite is green except for the files still commented out

`architecture`

v0.20 ships the revival: 153 test sources on disk, the concrete component, tensor and tokenizer
suites re-aligned to the post-refactor API, the redundant per-op mirror tests retired down to three
files covering the dispatch mechanism itself, and the CPU arm running in CI as a ratchet
(`build-pipeline.yml`, clang-21, `MILA_ENABLE_CUDA=OFF`). That is the claim, and it stops at what is
compiled.

What is left is the tail that was never re-enabled — the entries still commented out in
`Lib/Tests/CMakeLists.txt`'s disabled section and its CUDA block: `Network.cpp`,
`CrossEntropy.Config.cpp`, `Model.cpp`, `ModelArchive.cpp`, `ZipSerializer.cpp`,
`TensorBuffer.Tracking.cpp`, `SoftmaxCrossEntropy.Cuda.cpp`, `CudaDevice.cpp`.

Several are not simply switch-on work and should not be estimated as if they were.
`SoftmaxCrossEntropy` waits on loss moving onto the device, and `Network.cpp` belongs with the
training primitive suite rather than here — see "Nothing pins the training primitives independently
of the samples", which owns the backward-numeric cases skipped for the same reason.

## The load-time quantization kernels have no coverage

`quantization` · `llama`

Both were built during the test drought and the authored suite never reached them. `OperationTraits`
dispatch is now covered; the first gap below is not.

**The load-time quantization white-box** — `PerChannelFp8`, `PerGroupFp4` and the decode matvec
kernels. This is the one legitimate op-layer test in the tree, because the packed path cannot be
reached through the public component at all, which is why retiring the op-layer mirrors does not
retire it.

**The Llama path** is covered since for its context limit (`LlamaModel.Generation.Cuda.cpp:193`).

## A download that fails part-way does not say that running it again resumes

`distribution`

`install` died at 35% of a 2.86 GiB transfer with `Transferred a partial file (TransportError)`
(`ModelStore.ixx:457`). The partial is named by digest precisely so the next run resumes (`:342`),
but the message says none of that, and on the evaluation path a raw transport error reads as broken.
Whether resume engages on the container's named volume is untested — `verify-image.sh` uses a
throwaway volume by design.

## A CUDA allocation failure is reported four ways, and in five places not at all

`architecture` · `api` · `mila-src`

`CudaDeviceMemoryResource` throws `CudaBadAlloc`; the pinned (`CudaPinnedMemoryResource.ixx:101`,
no message) and managed (`CudaManagedMemoryResource.ixx:89`, builds a message and discards it)
resources throw bare `std::bad_alloc`; `CudaExecutionContext`'s scratch, staging and cuBLASLt
workspace and the `CudaTensorOps.Random` buffers throw `std::runtime_error`; `RopeCacheRegistry`
throws `CudaError`. So "the model does not fit" cannot be caught as one type, and `import Mila;`
does not export `CudaBadAlloc` at all.

Underneath, two exception classes carry the same CUDA runtime error: `cudaCheck`
(`CudaUtils.h:31`, 157 kernel launch sites) throws `CudaException`, `cudaCheckStatus` /
`cudaCheckLastError` (`CudaError.ixx:133`, `:145`) throw `CudaError`, with different message formats,
and only `CudaException` exposes the code. And five allocations ignore `cudaMalloc`'s result entirely
— `CudaLinearOp.ixx:1509`, `:1510`, `TensorOps.Fill.cu:112`, `:133`, `CudaLinearGelu.cu:62` — so a
failure leaves a null pointer for the next kernel.

## `CudaExecutionContext` allocates its buffers without selecting its device

`architecture` · `mila-src`

The forward scratch, load staging buffer and scratch reservation call `cudaMalloc` without
`Cuda::setCurrentDevice`, where `CudaDeviceMemoryResource::do_allocate` selects first
(`CudaExecutionContext.ixx:274`). The constructor selects once, so in a two-GPU process a buffer lands
on the wrong card only if something changes the current device in between. Latent today; the layer
split (`LayerSplit.md`) makes it live.

## A 4 GiB single-tensor limit marked DEBUG ships in `TensorBuffer`

`architecture` · `mila-src`

Any tensor whose storage reaches 4 GiB throws `std::length_error` from the constructor
(`TensorBuffer.ixx:224`). The check sits between `// DEBUG:` and `// END DEBUG:` with no condition, so
every build carries it, and a tensor large enough to fail on the device never reaches `cudaMalloc`.

## The FP8 per-tensor weight quantizer has no caller and still stages the whole tensor

`quantization` · `mila-src`

`Detail::quantize_fp8_per_tensor` (`CudaLinearOp.Quantize.ixx:106`) and
`cuda_quantize_fp8_per_tensor` (`CudaFp8WeightQuantization.cu:251`) are exported and documented as
the Ada cuBLASLt path, and called from nowhere. When the per-channel path moved to row blocks it was
left alone, so it is the one quantizer that still needs the whole BF16 tensor on the device. Delete
it, or give it row blocks with a running maximum if a per-tensor path is wanted.

## A cuBLASLt plan with no algorithm defers the choice to every execution

`perf` · `mila-src`

When the heuristic succeeds with no algorithm, the builder logs "will use default at execution" and
returns `has_algorithm = false`, and execution passes a null algorithm to `cublasLtMatmul`
(`CublasLtPlan.ixx:333`, `:383`; also `CublasLtLinearPlan.ixx:441`, `:514`, and the FP8 prefill
builder at `:646`, `:681`). A plan built without a decision looks like one built with one, except for
a warning at build. `Deployment.md` §7 rules the same shape out for deployment plans.

## No test catches a scratch reservation larger than any request

`models`

Phase 6 step 2's negative — scratch summed across the tree instead of taking the maximum — reserved
12,386,304,000 bytes for Gemma 4 12B against a largest request of 121,901,056, and every permanent
test passed: predicted equals reported, nothing throws, memory does not grow. A per-model literal of
the reserved bytes in `ScratchReservation.Cuda.cpp` would fail on it, as the other footprint literals
do.

## A consumer's path budget is about thirty characters, spent by one seven-level include

`build` · `mila-src`

`ElementwiseActivation.cu:21` includes an 86-character `../../../../../../../` path, and MSVC applies
MAX_PATH to the unresolved string, so a FetchContent consumer with a source root deeper than about 97
characters gets C1083 on a header that exists. It tipped the CPM gate over at beta.3 (264 against
260). `Geglu.cu:17` (seven levels), `Moe.cu:13`, `MoeGather.cu:12` and `MoeGrouped.cu:18` (six) include the same header. Fix: one `PRIVATE`
include directory, `Lib/Src/Dnn`, on the `Mila` target, and the five includes shortened to
`"Components/Activations/Activation/Kernels/ElementwiseActivation.h"`. Moved out of v0.20 at `rc.1+24`:
if the v0.20.0 CPM gate trips on it, it is fixed then, in the release.

## No Ampere or Turing card has ever run Mila

`build` · `binding`

The supported architecture list is `80;86;89;90;120` on the reasoning that SM 8.0 is the floor
Mila's kernels draw — the FP4 GEMM gates on `major >= 8` (`CudaLinearOp.ixx:661`) and both GQA
flash prefill paths throw below it (`Gqa.Flash.Fa2.cu`, `Gqa.Flash.Packed.cu`). No one has
observed it: the dev box has only sm_89 and sm_120. At `rc.1+24` the published "what you need" lines
(website x5, `getting-started.md`, `Publishing/dockerhub/overview.md`) were narrowed from RTX 30-series
to RTX 40-series, so a rented A10G or A100 hour is what widens them again.

The Turing half is closed: at `rc.1+27` `MILA_LIBRARY_CUDA_ARCHITECTURES` dropped 75, so nothing in
the tree compiles for it and the non-WMMA `cuda_fp4a16_gemm` fallback (`CudaLinearOp.ixx:882`) is
unreachable by construction rather than by argument. What remains is whether that fallback should be
deleted outright, which needs someone to confirm no non-GQA path can still dispatch to it. **Ampere
is the live question** — sm_80 and sm_86 ship in every artifact and have never run.

## Nothing now catches the footprint prediction drifting while it still fits

`models` · `perf`

Gate B used to bound the unmodelled residual at 64 MiB, which is how a prediction that quietly
worsened became visible. That bound was removed at `rc.1+27`: the residual varies by card and by
platform for reasons not yet understood (see the table in the entry above), so an absolute figure
cannot hold portably, and the old test reached green by selecting the one device where it did. The
tests now assert the decision a user depends on -- Mila read the VRAM actually free, said the model
fits, and it loaded -- which holds on any card but does not notice a prediction worsening by 300 MiB
on a card with room to absorb it.

The residual is still printed by both Gate B tests and by `QuantizeOnLoad.Footprint.Cuda.cpp`. What
is missing is anything that compares it with last time. It only means something against a stated
card, so it wants a measurement surface that records card and figure together, not an assertion in
a unit test. `MemoryFootprint.md` 11.5 carries the superseding note.

## A model listing that cannot price a row gives no reason for it

`apps`

`verdictFor` (`Chat.ModelCatalog.ixx:768`) distinguishes measured-and-too-big from
could-not-predict, but `RowVerdict` (`:596`) carries only the cell text and a tint, so the reason
is discarded at the point it is known. The load pre-flight now keeps its own reason —
`predictFootprint` returns one beside the optional — which leaves the listing as the one surface
that still shows an unexplained blank.

It belongs at `/verbose all`, matching `reportFootprintBeforeLoad`. The listing does not currently
receive the detail level, so that has to be threaded through first.

## Sampling knobs are reachable in a session but not from the command line

`apps`

`temperature`, `top_k` and `top_p` are settable with `/set` and readable from `session.json`, so a
`-p` one-shot — the invocation most likely to want a fixed temperature — cannot vary them at all.

`main.cpp:1006` already reads all three from settings, so this is three flag producers rather than
a design.

## GPT-2's end-of-text token is a literal in the model rather than tokenizer metadata

`gpt` · `mila-src`

`Lib/Src/Dnn/Models/Gpt/GptModel.ixx:409` holds `static constexpr int32_t eos_token_ = 50256`. It
should come from the tokenizer.

## The Llama converter writes a metadata key the reader never parses

`llama` · `docs`

It emits `norm_eps` (`Lib/Tools/Converters/Llama/convert_weights.py:188`); `parseMetadataJSON`
extracts `norm_epsilon`, which is what Gemma and the packer both emit. Harmless only because
`LlamaModel::configFromMetadata` never reads the epsilon — so the guard against it becoming harmful
is an accident rather than a decision.

## A wrapped list item reads as a new paragraph

`apps`

A continuation line starts at the bullet's own indent rather than under the item text.
`wordWrap` (`Chat.RichText.ixx:192`) preserves a line's leading indent but has no notion of a
continuation indent, so the hanging indent a list needs cannot be expressed.

## `actions/setup-python@v5` still declares Node 20, which GitHub has deprecated

`ci`

It warns on every clean-room run (`.github/workflows/wheel-cleanroom.yml:60`). Every other action
in the tree is on `@v5` and clean; bump it and re-check the rest, since the deprecation applies by
action version rather than by repository.

## `Docker/README.md` credits Chat with a compiled-in models directory it does not have

`docs`

`Docker/README.md:58` says the Chat build compiles `MODELS_DIR` in. `docker-compose.yml:9` repeats it. The only `MODELS_DIR` in the
tree is `Lib/Profiling/ProfileModel/CMakeLists.txt:24`. Chat resolves models through
`MILA_CACHE_DIR` and its config through the executable's own directory, which is why the published
image can drop the bind mount — so the claim reads as a hard dependency on `/mila` that is not
there.

## Thirteen `REVIEW:` markers have a recorded disposition and only need removing

`mila-src`

No analysis left, only removal: the 12 in `CudaGqa.Dispatch.ixx` answered by that file's own banner
at `:36`, plus `CudaOps.h:30`.

Three markers previously counted here do not belong to it. `Linear.cuh:97` is scoped by the
"Remove FP16" decision in [`Future.md`](Future.md) and goes when that does; `Component.ixx`'s
markers are at `:692` and `:841`, neither with a recorded disposition; and
`CudaDeviceMemoryResource.ixx` has none at all. 73 `REVIEW:` markers remain in `Lib/Src`, so this
is a first pass rather than the sweep.

## `Version`'s accessors are non-const

`api` · `mila-src`

`getMajor()`, `getMinor()` and `getPatch()` (`Lib/Src/Version.ixx:56,62,68`), so the version-skew
comparison needs a mutable copy of something it only reads.

## Nothing documents that CUDA's device 0 is not `nvidia-smi`'s

`docs` · `api`

`load`'s default `DeviceId{ Cuda, 0 }` picks whichever card CUDA enumerates first, which on a
mixed-capacity machine can be the smaller one. A load sized for the larger card then aborts in
about two seconds with no diagnostic, and reads as a model defect rather than a device choice.

The finding is an absence, not a location: a note wherever the default device is documented.

## Mila cannot import the format most quantized models on the Hub are published in

`quantization` · `distribution` · `mila-src`

Moved out of v0.21.0 on 2026-09-23 when the release widened. The Gemma 4 QAT build it was first meant
for was admitted to v0.21.0 on 2026-09-27 without it: `google/gemma-4-12b-it-qat-w4a16-ct` (read
2026-09-17) is `pack-quantized`, `int`, `num_bits` 4, `symmetric`, group 32, `lm_head` and the embedders
ignored, and the release made that build from Google's BF16 QAT checkpoint instead (`Quantization.md`, "Q4_0").

compressed-tensors (the vLLM project's format) is safetensors plus a `quantization_config` in
`config.json`: a `format` (`pack-quantized`, `int-quantized`, `float-quantized`,
`nvfp4-pack-quantized`), per-group schemes (bits, `int`/`float`, symmetric, strategy tensor/channel/
group/block, `group_size`), and `targets`/`ignore`. A packed int4 Linear carries `weight_packed` (int32,
eight values each), `weight_scale` per group, `weight_shape`, and `weight_zero_point` only when
asymmetric. Packing order and scale dtype are from memory — settle them with a safetensors header read
before code.

Import it in `ExportArtifact` only, as a transcode into Mila's own safetensors with
`mila_quantization` metadata; the load contract, loaders, store and applications stay untouched, and a
layout mismatch surfaces at export rather than at load. Mapping, per format: `pack-quantized` int4
symmetric -> a new `PerGroupInt4<G>`; `float-quantized` FP8 per-channel -> the existing
`PerChannelFp8` (check scale shape and dtype agree); `nvfp4-pack-quantized` -> the native NVFP4
direction on SM120 (`Fp8ActivationPrefill.md`). Refuse any scheme with no matching policy, naming the
scheme.

## Prefilling in 2048-token chunks may be worth the context it costs

`models` · `perf` · `mila-src` · `measured`

Every family's largest prefill chunk is 1024. On Llama 3.1 8B at FP4 (RTX 5060 Ti, one build), 2048 prefilled
5,206 tokens/s at an 8K prompt against 4,763 at 1024 (+9.3%), and 2,766 against 2,559 at 32K (+8.1%), for 184 MiB
more activation memory, about 1,400 tokens of context. The planner holds context back to keep the largest chunk,
so adding the size costs that context on every card where memory binds. Measured with the chunk test in
`Llama.LogLikelihood.Cuda.cpp` (`DISABLED_PrefillRateByChunk_Fp4`, which already runs 2048); the full table is in
`ModelFamilyParity.md` 8.4, L4.

Not yet measured: Gemma 4 12B and Qwen 3.8 27B, whose activation widths and attention costs differ, so the gain
and the context price there are unknown; and the 12 GB card, where the context given up is a larger share. The
decision is one table for all three families or a per-family top chunk, and it is made on those numbers.

## Gemma's small kernels between the large ones are 4 to 7% of its time

`gemma` · `perf` · `mila-src` · `measured`

Raised 2026-10-01: if RoPE is fused into attention, fuse more. Measured the same day (nsys kernel time, Q4_0,
RTX 5060 Ti, a 32,512-token prompt then 256 tokens at that depth; 26B-A4B with the FP8 global cache, 12B with BF16
caches, chunk 1024). Every kernel that is neither a weight GEMM nor attention's main kernel, summed -- the ceiling on
what fusing them could save:

| | 26B-A4B | 12B |
|---|---|---|
| Prefill | 422 ms of 8.28 s, 5.1% | 995 ms of 14.14 s, 7.0% |
| Decode | 0.64 ms of 9.0 ms a token, 7.1% | 0.75 ms of 20.5 ms a token, 3.7% |

The largest parts: in decode, RMSNorm, launched about 330 times a token at about 1.4 us each (5.0% of the 26B-A4B's
decode, 2.2% of the 12B's), mostly fixed cost per launch; in prefill, the 12B's GeGLU (2.7%), whose BF16 output the
down projection's INT8 quantize (1.1%) reads straight back. So GeGLU -> quantize and RMSNorm -> quantize are the
natural pairs. On the 26B-A4B's routed branch the router's norm and `pre_feedforward_layernorm_2` both normalize the
same unnormalized residual (`Gemma.Block.ixx`, `Gemma4MoE.md` Phase 1), so one reduction could feed both, 30 layers a
token, unmeasured. RoPE is 0.3 to 0.7% everywhere (`RopeInAttention.md` 4.5). Method: ProfileModel under
`nsys profile --cuda-graph-trace=node`, decode read as the kernels after the last prefill kernel.

## Qwen's DeltaNet prefill kernel has not been measured against FlashQLA's three ideas

`qwen` · `perf` · `mila-src`

Netra Runtime's write-up of FlashQLA (`github.com/QwenLM/FlashQLA`, MIT, TileLang, Hopper only), shared
2026-10-03: forward 2.2 to 2.9 times FLA Triton 0.5.0 for one 32,768-token sequence on an H200. Three ideas:
segments of one sequence run in parallel, each warmed up only over the preceding chunks whose accumulated gate
exceeds -10 (below what BF16 holds) -- an approximation, not bit-exact; the gate's cumulative sum computed once per
chunk and one triangular inverse shared by the output and state paths; warp-specialized fusion, a TMA producer beside
three consumer warpgroups. Mila's `gated_delta_rule_chunked_kernel` (`GatedDeltaRule.cu:399`) is 1.8 s of the
2.82-bit build's 8K prefill (37 ms a layer) on a 36-SM card for 48 value heads; its efficiency and how its blocks
fill the card are unmeasured. With Qwen's other tuning, it waits for the 24 or 32 GB card.
`ModelFamilyParity.md` 8.3, Q9 lever 6.

## The FP4 prefill computes by different arithmetic than decode, and its fallback path is probably wrong

`quantization` · `models` · `mila-src` · `measured`

Three findings on `CudaLinearOp`'s compile-time switches. **W4A8:** with `kUseFp8ActivationPrefill` on (the
default), the FP4 prefill rounds activations to FP8 per token and the FP4 weights to FP8 under one scale per
tensor, 2.0e-2 to 3.6e-2 relative L2 from W4A16 per projection on Gemma 4 12B layer 0 against exact FP64; decode
computes W4A16. It buys 1.285x prefill and shipped on short-prompt token parity; whether it costs quality on text
the model is built for is unknown (`Fp8ActivationPrefill.md`). **The fallback:** switched off as an experiment on
2026-09-26, the BF16-staging prefill landed far from decode (argmax against decode 20 of 32, mean KL 1.2), though
W4A16 is what decode computes -- a probable defect, in a path no shipped build takes. **Dead branches:**
`kUseW8A16Gemm` and `kUseFusedFp4Gemm` are false, so `cuda_w8a16_gemm` and the fused FP4 GEMMs are reached by no
build. One decision covers all three: which prefill arithmetic each 4-bit policy keeps, measured, and the rest
deleted. Gemma's 12B leaves the path for Q4_0 in v0.21; Llama's FP4 packages stay on it.

## What a plan was decided against is called a `DeviceReading`

`api` · `mila-src`

2026-09-23: `DeviceReading` is a poor name, kept for Phase 3. It carries one device's identity, free and
total memory and allocation granularity, taken once after the graph is built; every plan and refusal holds one,
Chat's `-p` JSON reports its fields, and `Deployment.md` 3.3 and 9 use the word. The name waits on the rest of
`Deployment.md` 12.5, planning for hardware that is not present: a described device is not a reading. (The model
list's pricing against whole memory, once part of this entry, was built with `Deployment.md` 8.1.)

## A process's second automatic load chooses a shorter context than its first

`models` · `binding` · `mila-src`

Four `GemmaModel.from_store( "gemma-4-12b-it-fp4" )` loads in one process on the RTX 4070, each deleted before the
next, chose 121856, 120832, 120832, 120832; a fresh process always chooses 121856. Stable after the first, so not
a leak: memory the first load leaves held (lazily loaded kernel modules or a library workspace are candidates,
unmeasured). Reaches Chat's `/model` switching and any Python program that loads twice. `DeviceReading::take`.

## The scratch reservation test measures the driver loading kernels, not Mila

`models` · `build` · `measured`

`ScratchReservationCudaTests.Gemma4_12B_Fp4_Context8192` (`ScratchReservation.Cuda.cpp:150`) bounds device memory
growth during generation at 64 MiB on the current device. On the RTX 4070 the reading is bimodal, 262.6 or 10.0
MiB: under `CUDA_MODULE_LOADING=LAZY` (the default) five of six fresh processes read 262.6, under `EAGER` every run
reads 10.0. That was read as the driver loading kernels inside the measured window. Predicted and reported scratch
were identical in every run.

2026-12-28: the step is probably Windows lowering the process's budget on a card that drives a display, not kernels: a lazy run without
it does the same work and ends with 252.6 MiB more free (`MemoryFootprint.md` 11.5). That would explain why identical runs differ and why
the 5060 Ti never shows it. Warming the kernels would then not fix the test; reading the budget beside free memory would.

## An out-of-range token id is an illegal memory access, not an error

`models` · `api` · `mila-src`

Found 2026-09-26 through a test bug: uninitialized ints reached the FP8 embedding gather
(`TokenEmbedding.Fp8.cu:122`) as token ids, and the CUDA context died with `cudaErrorIllegalAddress`, reported first
as a cuBLAS error in the next GEMM. Nothing between a caller's ids and the gather checks them against the
vocabulary, and a dead context takes the whole process's CUDA state with it. Checked on the host where ids enter a
prefill, not per token on the device.

## A multi-line paste into Chat becomes one turn per line

`apps`

Raised 2026-10-01. The loop reads input with `std::getline` (`Chat.ConsoleFrontEnd.ixx`), so a pasted block arrives as
one turn per line: the model answers each line before the next is read, empty lines are skipped, and a pasted line
starting with `/` runs as a command. How a user writes a multi-line message by hand is the same question.

## A user cannot measure Mila's rates on their own card

`perf` · `distribution` · `docs`

Raised 2026-10-01: promote ProfileModel to `mila-bench`. Discussed, no decision: a separate shipped binary
beside `mila-chat`, not a rename -- `mila-bench <model>` naming a store model, planned through `planDeployment`,
prefill and generation rates at a depth, `--kv-cache`, machine-readable output -- with ProfileModel kept as the
profiler and the timing core (salted prefill, decode timed first token to last) shared. A binary rather than a
`mila` verb, by the August rule. It would let a reader reproduce the published comparison rows. A user surface:
end-user prose, the wheel and the image, tests.

## Only GPT-2 trains, and training has no row in the family parity matrix

`training` · `models` · `mila-src` · `blocked`

2026-09-26: training is first-class, and asked for a second model with full training in v0.21; shelved the
same day. Blocked on GQA backward, which does not exist (`CudaGqaOp::backward` throws). Candidates: SmolLM2-135M,
with 360M as a step up (Llama architecture, about 2.2 and 5.8 GB of mixed-precision state; recommended, licence
unverified); Qwen3-0.6B (about 9.6 GB, a new chassis); Pythia-160M (MHA, so no GQA backward, published loss
curves); GPT-2 124M at full scale. Llama 3.2 1B full training is about 20 GB, a LoRA model on 16 GB. Proposed rows
for `ModelFamilyParity.md` section 3: backward, gradient parity against PyTorch, mixed precision, optimizer,
checkpoint save and resume, loss-curve parity. The choice also decides FP32's future (`Future.md`, "Remove FP16").

## Llama and Qwen rebuild the library's gated feed-forward inside their blocks

`llama` · `qwen` · `architecture` · `mila-src`

Raised 2026-09-30: the symmetry is broken. `Components/FFN/GatedMLP` is a fused `fc_gate_up`, a gate
activation and `fc_down`, with any gate and weight policy, backward, and shared-output pooling; Gemma uses it. Llama
(`Llama.Block.ixx:27`) and Qwen (`Qwen.AttentionBlock.ixx:244`) compose the same three children inline, each with its
own slot installation and footprint code. Moving them onto `GatedMLP<Silu>` renames their tensors (`fc_gate_up` to
`mlp.fc_gate_up`), so every published Llama and Qwen package needs a load alias under the compatibility rule
(`ModelDistribution.md` *Compatibility*), as Gemma's `ffn` names got. Smaller asymmetries found the same day:
`Router` and `MixtureOfExperts` sit beside `FFN/` rather than in it, and Gemma's sublayers report their child's
`ComponentType`. Discussed, not decided: `FFN/` holds feed-forward functions, a family directory holds the sublayer.

## A drafted reply runs one fixed K, though the best K changes with the kind of text

`gemma` · `perf` · `mila-src` · `measured`

Found 2026-10-06 measuring the speculative sampler: best K is 2 to 3 on prose, 3 to 4 on code, 4 to 5 on chat,
and a K too high costs prose far more than one too low costs chat. adaptive K will be needed eventually -- a
default from the measured costs, then a heuristic that updates it. `Gemma4Mtp.md` 4.8 holds the shape and the
offline greedy simulation that prices it before anything is built.

## A Debug CPU-only MSVC build cannot compile the weights metadata module

`build` · `mila-src`

`out/build/x64-claude-cpuonly` (MSVC 14.51.36231, Debug, `MILA_ENABLE_CUDA=OFF`) fails on
`WeightsMetadata.ixx` (`import nlohmann.json;`) with `json.hpp(20512): error C2678: binary '!=': no operator found
which takes a left-hand operand of type 'nullptr'`; the Release CUDA builds compile the same file, and a Release
build of the same directory passes. Not isolated: whether Debug or CUDA-off is the variable, and whether it is the
module/header interaction of GitHub #30, before every module took `import std;`. Found 2026-09-29.

## A model loads with every feature its loader supports, and the caller cannot choose which

`models` · `api` · `mila-src` · `breaking`

A deployment request fixes or leaves to the planner the context, the weight format and the cache format,
and nothing else. A unified Gemma 4 package can carry image and audio paths, and the 26B-A4B a vision tower
of about 573 million parameters; Gemma 4 ships a draft model; and today the converter drops every
modality tensor (`convert_weights.py`, `SKIPPED_PREFIXES`) and the loader builds what the code supports.
So a use case cannot spend the card's memory on what it needs: on the 26B-A4B, a tower's 1.15 GB at BF16 is
more than its whole context on a 16 GB card.

Work: the manifest declares the features a package carries (`ModelHandle.md`); the request selects from
them, each fixed or left to the planner; the planner prices the selection exactly -- `PlanEqualsBuild`
holds a selection as it holds the rest -- and refuses it naming the feature and what fits without it; a
feature not selected is not built and allocates nothing. Each feature is a component built or not, never
a template axis of the core blocks, so a selection is not a new instantiation. Raised 2026-09-27
(modality as an axis of the request) and decided 2026-10-04: `Mila::Agents` can deploy a model for a specific
use case, with full control of the model features loaded.

Gemma 4's drafter is not part of this: v0.21.0 ships it in each package, on by default where it pays
(`BACKLOG.md`, Gemma 4 Complete), and choosing it in a request is this entry's.

`ROADMAP.md`, Future, v0.22.0 Deployment Planning · `Specifications/Deployment/Deployment.md`

## Gemma 4 12B can take sound, and no application can give it any

`gemma` · `mila-src` · `agents` · `apps`

Moved from v0.21.0 on 2026-12-28. The model's part is small: 40 ms frames through `embed_audio`, one projection of about 2.5
million parameters that `convert_weights.py` skips, with ordinary causal attention; its weights, about 5 MB, arrive as a file
of their own in the package. The work is the applications': reading a WAV
at any rate and resampling it, a player in Mila Assistant's transcript, Chat's `/audio`, the inference server's audio blocks in
both protocols over the binding, and the gates on CUDA and Metal. No other model Mila publishes takes sound, Qwen 4 35B-A3B
included, so an attached clip would work with the 12B alone.

First, what a person needs: to talk to Mila, or to have a recording written down. The model hears at most 30 seconds a clip, and
how well it follows a longer recording cut into clips is not measured. Talking needs a microphone and live speech, and may be
better served by a small speech model that works beside any chat model. A `Mila::Agents` message is designed in v0.21.0 to hold
other media than images, so none of this changes it.

`Specifications/Dnn/Models/Gemma/Gemma4Modality.md` section 3 and 5.7 · `ROADMAP.md`, Future, v0.22.0 Audio Input

## Other people's tool servers and code an agent writes cannot run held to a grant

`agents`

In v0.21.0 a tool runs in the application's process, held by the grant it works through (`ToolCalling.md` 3.4),
and one kind of tool runs a program through the grant's container: Mila Assistant's commands, on by default and on
Windows, macOS and Linux in v0.21.0 (`BACKLOG.md`, `ContainedPrograms.md` decision 16, 2026-11-26). What waits:
other people's MCP servers started as processes, and tools an agent writes, through the same container
(`ContainedPrograms.md` phase 4).

`Specifications/Agents/ContainedPrograms.md` section 8; `Notebooks/MxcConformance.md`

## A program cannot reach a tool in a process of its own, or offer its tools to other agents

`agents` · `api`

`Mila::Agents` starts with in-process tools only. An MCP client would add local servers started as
processes over stdio and remote servers over HTTP, their tools joining the same registry so the loop and the
permissions treat them alike; everything a server says is untrusted, and a changed tool list withdraws its
approvals. An MCP server would let an application offer its tools to other agents. Remote servers' sign-in
tokens must be held where neither the model nor the agent's text reaches them. The approval round trip MCP
specifies is the one `ToolBroker.md` section 5 built.

`Specifications/Agents/ToolCalling.md` section 6

## A program cannot ask for a model set up for its use case

`agents` · `api`

Choosing a model's features -- an image path, a draft model, a context and a cache format -- is a
decision every program would make again, and the right defaults are measurements, not guesses: what
context a model is reliable to (its context profile), what a draft model buys (its measured speedup).
`Mila::Agents` names use cases -- a coding agent, a vision assistant, a long-document reader -- as
selections over the deployment request, each overridable before creation. A preset is a convenience,
never a second path: it produces an ordinary request, and the plan it produced reads like any other.

The finding is an absence; nothing selects features yet (the entry under Deployment Planning).

`ROADMAP.md`, Future, v0.22.0 Use Cases

## A program cannot give an agent a task and have it carried to the end

`agents` · `apps`

An agent works only while `respond()` runs, and a reply with no call ends that, whether the model finished, gave up or
asked a question. Nothing holds a goal across responses, spends a budget across them, sees a loop or keeps a record, and
Mila Assistant's plan is private to it. The library owns the answer: a task, its budget and policy, a
versioned trace and a task folder, with `agent.run( task )` on top of `respond()`. The design is agreed. The task itself
(its phase 2) comes in v0.21.0 with Mila Assistant's workers (`BACKLOG.md`); the rest comes after v0.22.0.

`Specifications/Agents/AgentTasks.md` · `Lib/Src/Agents/Agent.ixx`

## The inference server holds code that knows which model it is running

`apps` · `build` · `breaking`

Rebuilt as a consumer of `Mila::Agents`, reaching anything beneath it only through `model()`: the server keeps the
wire shapes and per-request statelessness. Chat is not part of this: its tool calling and model-specific code go in v0.21.0
(`BACKLOG.md`, *The Desktop Agent*; Chat's half moved there 2026-10-27). Gate: the server contains no
model-specific code, and the Codex CLI and Claude Code CLI tool flows still pass unchanged.

## The inference server chooses each model's session class from a table of family names

`apps` · `binding`

The enum is gone. What is left in `model_worker.py` is two tables keyed by the record's family name: `SESSION_FOR`, the
binding's session class for each, and `DRAFTING_FAMILIES`, those that may carry a draft model. Three latent `else means
llama` sites in this shape were fixed at `rc.1+31`, each correct only while there were exactly two
families. It serves the families Chat runs, so the gap is the second copy of the
erasure rather than a model it refuses.

GPT-2 is not in it, and not by oversight here: it is a base model, Chat refuses base models by
decision, and the binding has no GPT-2 session. Whether the server serves a
base model is not this release's question. Gate: both tables are gone and the server reads what it needs
from the handle.

## MIS tool calling beyond the three flows the release names

`gemma` · `apps`

N sequential distinct tool calls within one turn, and channel-content parser polish. Moved from the
v0.20 backlog at `rc.1+21`: the release criterion names plain-chat, single-tool and
tool-result-resume only.

## The smaller dense Qwen members were never built

`qwen` · `mila-src`

The family shipped as the 3.8-27B hybrid alone, so "Qwen 3.8" names one model rather than a family.
The dense members reuse the Llama blocks rather than the DeltaNet chassis, which is what makes them
cheap next to everything already landed. Qwen 3.8 has since been deprecated (2026-12-27), so whether this is still
wanted is to be decided.

The finding is an absence — there is no partial implementation to point at. Gate: a dense member
decodes token-for-token against HuggingFace at BF16 and FP8.

## Qwen 4 27B, which replaces Qwen 3.8, has not been released

`qwen` · `architecture` · `mila-src`

Qwen 3.8 27B is deprecated and Qwen 4 27B, the dense model, replaces it (2026-12-27). It has no official release yet, so no release of
Mila can be named for it. The Qwen 4 architecture is built and runs the 35B-A3B MoE on CUDA (`Dnn/Models/Qwen4/Qwen4-MoE.md`); a dense
27B would need the dense feed-forward in the same blocks and `Qwen4.md` section 10's questions answered from its `config.json`.

Two defects in the tiny reference:

- **It never exercises the n-gram hash's negative branch.** Mutation-checking the CUDA n-gram hash, a truncating `%`
  in place of the floor mod passed the capture gate, and only the hand-built `Hash_NegativeMixedValueMapsIntoTheHead`
  caught it. The capture's largest token id is 239 and its largest multiplier 3.5e16, so every product stays below
  2^63 and no mixed value is negative; Qwen 4's real vocabulary (about 250K ids) wraps them. The header says the
  n-gram base near 1,000 exercises the floor mod; it exercises collisions, not the negative branch. Token ids above
  about 2^63 / max(multiplier), 260 here, would. `hf_qwen4_tiny_reference.py`
- **Its generator refuses its own capture under transformers 5.19.** The dense-exact prefix check requires the
  selected and dense passes to agree exactly, and they differ by 1.192e-7, one float ulp; every file is written
  before the check raises. The capture used 5.16, and had only been made in a cloud session, so the CPU gates had
  been skipping locally. Whether the check is too strict for a different version or machine, or 5.19 changed the
  indexer, is not known. 5.19 did change `qwen4_exp`: its config names the sparse layer type `indexed_attention`
  where 5.16 wrote `qwen_sparse_attention` (`convert_weights.py` treats every non-linear type as full attention, so
  the converter is unaffected). The tracked `hf_checkpoint/*.json` are at their 5.16 contents; the local capture is
  5.19's. `hf_qwen4_tiny_reference.py:392`

`Specifications/Dnn/Models/Qwen4/Qwen4.md` · `Lib/Tools/Converters/Qwen4/hf_qwen4_tiny_reference.py`

## Nobody knows whether NVFP4 would make an FP4 model's prefill faster on Blackwell at a quality it can keep

`models` · `quantization` · `perf` · `measured`

Raised 2026-10-20, to be measured. cuBLASLt multiplies NVFP4 natively on the RTX 5060 Ti at
329-361 TFLOP/s against 183-197 for the FP8 path Mila's FP4 prefill takes today, Gemma 4 12B shapes at M = 1024, CUDA
13.3 (`MixtureOfExperts.md` 7.1a, `Profiling/Microbenchmarks/CublasLtScaleModes.cu`): about 1.8x at the matrix
multiply, through one descriptor attribute rather than a kernel. That number is the GEMM alone. Native NVFP4 is
W4A4, where Mila's FP4 prefill rounds activations to FP8 per token, so the open question is numerics, not throughput.

What has to be measured before anything is designed around it, on an FP4 model with no quantization-aware release
(Qwen 3.8 `fp4-cb3`'s FP4 roles, Llama 3.1 8B's FP4 default): the whole prefill's rate, since only the FP4 roles'
matrix multiplies gain; long-context loss against BF16 by band (Gemma's G2 protocol, Llama's L3), and for Qwen the
closing-bracket and KL arms `fp4-cb3` was chosen by (`Qwen3.8.md` section 5); and decode, where NVFP4's 4.5 bits per
weight against `PerGroupFp4<128>`'s 4.25 (arithmetic) says it reads more, not less. Not checked: whether cuBLASLt
pairs FP4 weights with FP8 activations under a block scale, which would keep today's activation precision.

What it would be: a sibling weight policy, not a retuning of `PerGroupFp4<128>` -- block-16 E2M1, an FP8 E4M3 scale
per block and a per-tensor FP32 scale, its scale plane carried by the companion-tensor traits the codebooks use
(`MixtureOfExperts.md` 7.1). Blackwell only: the RTX 4070 has no FP4 tensor cores, so the same weights need an Ada
path. Step 0 is the architecture list: block-scaled MMA needs `120f`, and plain `120`, which Mila builds, omits it
silently (`MixtureOfExperts.md` 7.2(b); `Future.md`, the `120f` entry). It never displaces a producer's trained
format: Gemma 4 stays on Google's Q4_0.

`Specifications/Dnn/Components/MixtureOfExperts/MixtureOfExperts.md` 7.1-7.2 · `Lib/Profiling/Microbenchmarks/CublasLtScaleModes.cu`

## The deployment planner cannot choose a model's bit allocation for the context asked of it

`architecture` · `quantization` · `mila-src`

Raised 2026-10-19, with the agentic formula: 64K is the floor, the context is pushed up along a measured
quality curve, and the bit-allocation recipe is picked from it -- ideally chosen dynamically by the
planner, tying directly into v0.22's harness that serves a model, a card and a workload with the best
recipe the measurements support. Today a precision plan is a compile-time type and a package carries one allocation;
the planner chooses context, chunk and KV format for it. FP4 and FP8 roles quantize at load, so recipes that differ
only there need no second package; codebook roles are fitted offline, so a recipe that differs there does;
`dispatchKvCacheCompression` is the existing runtime-to-compile-time bridge such a choice would follow. Not decided;
2026-10-19: Vnext, possibly Future.

`Specifications/Deployment/Deployment.md` · `Lib/Src/Deployment/`

## A deployment request cannot fix the prefill chunk; the planner always chooses it

`architecture` · `mila-src`

`Deployment.md` decides "the chunk is not a request knob: the planner always chooses it", so a caller fixes the
context and takes whatever chunk fits; there is no way to ask for a chunk, or a floor under one, and the agentic
target is at least 64K at a chunk of at least 512 (`Qwen3.8.md`). 2026-10-18: the planner needs to work around
provided settings -- a value the caller gives is a constraint the plan honours, as the fixed context already is. Not
checked: what the request, Chat, the server and the binding would each carry.

`Lib/Src/Deployment/Planning/Request.ixx` · `Specifications/Deployment/Deployment.md` section 5

## Nobody can tell a user when a smaller model beats a larger one quantized harder on their card

`models` · `measured`

The question, 2026-10-18: for a given use case and card, when is a smaller model of a family the better choice
than a larger one at aggressive quantization -- Gemma 4 26B-A4B against 12B, for one? Captured as `ModelEval.md`'s
choice matrix: fit at the use case's minimum context first (the planner's answer), then quality at that context at
the model's defaults, then rate by bytes read per token. Only one card answers it today, for one pair (Qwen 3.8 at 12
and 16 GB). Not measured: any smaller model as an agent at 64K, or a smaller model at higher precision against a
larger one at low bits on the same tasks. Open: the use cases, their thresholds, the candidate set.

`Specifications/Tools/ModelEval.md` section 12

## Model evaluations are not published, and a user cannot rerun them

`models` · `apps` · `docs`

Raised 2026-10-18: publish the results on the website, and give end users a tool that reproduces them. Today
the evaluations live in `Tools/Evaluation`, which never ships, and the results only in specs and `Data/Evaluation`.
A shipped tool is a new app with a `mila-` command, help text and tests; the lm-eval, bfcl-eval and
inspect-ai arms bring heavy dependencies and the hf and llama.cpp arms need transformers or a llama.cpp build, while
the Hermes task set is standard library only and talks only to the server. Not decided: which suites the tool
carries.

`Lib/Tools/Evaluation/` · `Web/` · `Specifications/Tools/ModelEval.md`

## Nothing shows whether Mila keeps pace with llama.cpp in agentic use

`perf` · `models` · `measured`

2026-10-19: add full agentic-use metrics against llama.cpp -- at parity or
better. The Hermes task set already ran Unsloth's UD-Q2_K_XL on llama-server (2026-10-18, 8/8 twice), so that
harness has a llama.cpp arm; Claude Code and Codex have none. The rate comparison is `BACKLOG.md`'s Performance Next
to llama.cpp item. Internal runs; published numbers only at a release.

`Lib/Tools/Evaluation/run_hermes_tasks.py`

## Hermes Agent's session-title request is refused for its response format

`apps`

Once per task Hermes 0.22.2 sends a Chat Completions request with `response_format` `json_schema` (name
`session_title`, `reasoning_effort` `none`), and the server refuses it because it has no constrained decoding (found
2026-10-18 in the Hermes task-set runs). The task itself goes on; not checked what Hermes does with the session after
the refusal.

`Apps/Server/src/mila_llm_server/routes/factory.py`

## A network a developer composed cannot be put to work through `Mila::Agents`

`agents` · `api` · `architecture`

The model handle opens an installed model by name (`0.21.0-dev+96`); a network built from components has no way
in. `adopt` was to take it, and its shape waits on one question: what `plan()` is for a model the planner did not
load. The planner needs the package's weights metadata and trained maximum, which a composed network lacks, and a
network handed over already built has been priced against nothing. Options and the finding are in
`ModelHandle.md` 10.4; gate H6 (a test composes a small `LanguageModel`, adopts it with no registration, and
generates through the handle). Moved out of v0.21.0 2026-10-25, so that release finishes Mila Assistant,
which opens only installed models; the two ROADMAP criteria and the `Mila::Agents` object's gate clause that promised
it went with it.

`Lib/Src/Deployment/ModelHandle.ixx` · `Specifications/Deployment/ModelHandle.md` 3.7, 10.4 · `Direction.md` decision 7

## The library's own generation statistics

`api` · `apps` · `observability` · `mila-src`

**Leaning, not a design; the work is secondary and waits.** The library is the authority of its own
statistics. Today it keeps no times: `LanguageModel::generate` returns why it stopped and the prompt tokens reused
(`GenerateResult`, where these would go), and each consumer times
itself from the token callback (Chat's `RoundTimer`, Mila Assistant's session, `mila-metal-model-timing`). That rests on
`722fb7d1` (2026-07-01, `0.20.0-alpha.6+79`), which deleted `GenerationStatistics` on the premise that callback
timestamps reconstruct the model's time. They do not: the callback runs inside the decode loop, so a consumer's
per-token work is counted as model time and also delays the next step, and a consumer can never see GPU time. Found
diagnosing Gemma 4 12B's 2 tokens/s in Chat on the Mac, which the callback stream could not attribute (it was
sampling).

The leanings:

- **What the library reports** is what a consumer cannot reconstruct: prefill and decode time with the callback's own
  time taken out and reported apart, and GPU time once a backend reads it (a Metal command buffer's GPU times, CUDA
  events).
- **Returned with each call's result**, never held in a member: what `722fb7d1` was right to delete was
  `last_generation_statistics_`, per-call state on the object.
- **Chat shows throughput only when the user asks.** `/stats` stays as the way to ask, in plain terms (how fast the
  reply came, the time to its first word), read from the library; nothing is printed after each reply. The
  diagnostic detail (gaps, stalls, percentiles, rounds) goes to `-p`'s JSON output and the log, not to the command.
- Mila Assistant follows the same split: the window shows only what is asked for, the protocol carries the detail.

Open: whether the agent (`Mila::Agents`) adds per-round totals over its tool calls, or passes the model's through.

`Lib/Src/Dnn/Core/Models/LanguageModel.ixx` (`generate`'s "the model keeps no stopwatch") ·
`Apps/Chat/Src/Chat.Session.ixx` (`RoundTimer`) · `Specifications/Archived/Agents/SessionInventory.md` decision 4

## Metal cannot quantize BF16 weights to Q4_0 or six bits at load

`quantization` · `mila-src`

CUDA's `CudaLinearOp` and `CudaTokenEmbeddingOp` quantize BF16 weights to Q4_0 and to six bits at load
(`Int4Packing.ixx`, `Int6Packing.ixx` are the rule); `MetalLinearOp::quantize` and `MetalTokenEmbeddingOp::quantize`
refuse them with the tensor's name. On CUDA the path serves `ExportArtifact --quantization q4_0`, which writes Gemma's
published packages, and the Gemma 4 26B-A4B, quantized at load from Google's unquantized QAT checkpoint. Gemma 4 12B's
package is stored Q4_0, so a Mac running it needs neither.

## Metal has no FP8 sliding-window cache and no FP8 token embedding

`quantization` · `architecture` · `mila-src`

CUDA specializes `SlidingWindowKvFp8` and a `PerChannelFp8<>` token embedding; Metal has neither. No model's load
path builds either on CUDA: Gemma's sliding layers keep the BF16 ring under an FP8 request (`GemmaModel.ixx`,
`GemmaSlidingKvPolicy`), after the FP8 ring lost the 2026-09-30 measurement on the 26B-A4B (`Quantization.md`, decision
6's second arm), and no family asks for an FP8 embedding table. Only CUDA tests reach them
(`CudaGqaOp.Fp8Cache.Cuda.cpp`, the disabled `Gemma.LogLikelihood.Cuda.cpp` arms, `TokenEmbedding.Cuda.cpp` section F).
Whether CUDA keeps them is a question of its own.

## Metal has run only on an M1 Pro, so which chips have native BF16 and which matrix path wins on each is unknown

`architecture` · `perf` · `blocked`

`Specifications/Dnn/Compute/Devices/Metal/MetalBackend.md` Phase 7: the capability report and the matrix timing program on each M-series
generation, filling the chip rows of section 3.3 from each chip's own run, and the M5's accelerators measured. Blocked
on hardware: the development Mac is the only one.

## Every Metal operation runs on the GPU, and none has been measured on the Mac's CPU

`architecture` · `perf` · `mila-src`

The backend is not limited to the GPU (`Dnn/Compute/Devices/Metal/MetalBackend.md` section 1): each operation runs where
measurement says the whole path is fastest, over the memory the CPU and GPU share. Every operation built so far is a
GPU kernel, and no CPU placement has been designed or timed. MLX is prior art, read so far from its docs and Apple's
posts only, nothing run: MLX chooses CPU or GPU per operation over unified memory,
with its scheduler ordering work across the two; its docs halve a long chain of small operations on an M1 Max by
moving them to the CPU. On the M1 Pro in Phase 1, a commit and wait costs about 220 us and a further dispatch about
3 us, on kernels doing almost nothing. Sampling is the first candidate, since it already sits outside the decode step
(`DecodeGraph.md` 4.5).
## A program that watches two parts of a model at once has both sent to its second callback, and nothing says so

`api` · `observability` · `mila-src`

Found 2026-12-23 recording Qwen 4's routings and its last layer with a callback each: the execution context holds one sink, so a second `observe()` replaces it while the first call's components go on publishing, and every activation reached the last callback. The recording had the right number of files with the wrong contents. `CompositeComponent::observe` documents it; `LanguageModel` and `ILanguageModel`, the calls a program makes, do not. Likely fix: each `observe()` keeps its own sink and its own matches, and `stopObserving()` clears them all; the alternative is a second call that throws until `stopObserving()`. `Gemma.LogLikelihood.Cuda.cpp:492` calls it twice with one sink and works under the first.

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`observe`), `Lib/Src/Dnn/Compute/ExecutionContext/IExecutionContext.ixx` (`setActivationObserver`), `Lib/Src/Dnn/Core/Models/ILanguageModel.ixx` (`observe`) @ 0.21.0-dev+212

## A program can find a component inside a network by its path, but gets it back without its type

`api` · `mila-src`

Found 2026-12-23 pricing a several-token Qwen 4 pass from outside the library: `findComponent` is public, reaches any depth and returns the base type, while the typed `getComponentAs` is protected and reaches direct children only. A caller has to `dynamic_pointer_cast` and write its own error, though `Direction.md` 1 has every component reachable from the model. Likely fix: a public `findComponentAs<T>( path )` that throws naming the path and the type asked for.

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`findComponent`, `getComponentAs`) @ 0.21.0-dev+212

## After a network's resetKvCache, the next prefill throws "KV cache must be initialized before prefill()"

`models` · `mila-src`

Found 2026-12-20 writing Qwen 4's network test: `resetKvCache` clears `cache_initialized_`, `prefill` refuses while it is clear, and only `forward()` initializes the cache again, though the class comment says "The cache self-initializes on the first prefill/forward". Nothing in `Lib/Src` calls a network's `resetKvCache`, which is why no path has met it. Likely fix: `prefill` initializes the cache as `forward()` does. The Qwen 4 test builds a network per prompt instead.

`Lib/Src/Dnn/Components/Attention/GQA/GroupedQueryAttention.ixx` (`resetKvCache`, `prefill`), and so `resetKvCache` on `GemmaTransformer`, `QwenTransformer` and `Qwen4Transformer` @ 0.21.0-dev+207

## Qwen 4's layer-stream reference needs transformers 5.27.1, and no environment in the repository has it

`qwen` · `build`

Found 2026-12-20 making the FP32 reference for the 35B-A3B parity: `transformers.models.qwen4_moe` first ships in 5.27.1, while `Lib/Tools/Converters/.venv` has 5.12.1 and `Lib/Tools/Evaluation/.venv` 5.19.0. Both references were made with a scratch install of 5.27.1 (`tf527`) on `PYTHONPATH` over the Evaluation venv's torch, which nobody else can repeat. Likely fix: the Converters venv's requirements raised to 5.27.1, once the Qwen 3.8 and Gemma tools are checked on it.

`Lib/Tools/Converters/Qwen4/hf_qwen4_layer_stream.py` @ 0.21.0-dev+208

## A parked conversation's state takes pinned host memory that the deployment planner does not count

`agents` · `perf` · `mila-src` · `measured`

Found 2026-12-14 measuring `AssistantMasterSession.md` 8.4: Llama 3.2 3B BF16's state is 8 GB at 73,712 positions, Gemma 4 12B's 4.7 GB at 262,128, one per parked agent. Spill to disk was deferred until these numbers existed (8.2).

`Lib/Src/Agents/SharedModel.ixx`, `Lib/Src/Deployment` @ 0.21.0-dev+194

## Host accessors on a pinned or managed FP16 or BF16 tensor read elements as `float`

`api` · `mila-src`

`TensorHostTypeMap` maps FP16 and BF16 to `float`, and the accessors cast the buffer to it, so element i reads 4 bytes at 4i of a 2-byte array. Found by reading while deciding that a Metal tensor has no host accessors (`MetalBackend.md` 5). Not run on CUDA, and which callers use these on a reduced-precision tensor has not been looked at. `Tensor::outputBuffer` uses the same map.

`Lib/Src/Dnn/Tensors/Tensor.ixx:351` `item`, `:386` `operator[]`, `:509` `data`; `TensorHostTypeMap.ixx:80` @ 0.21.0-dev+117

## CUDA's quantize at load writes codes for weights that are not finite, where Metal's refuses the tensor

`quantization` · `mila-src`

Found writing Metal's quantize to CUDA's bytes, from reading, not run. `fmaxf` passes over a NaN, so a row holding one gets the scale of its other weights and the NaN becomes E4M3's not-a-number code; an infinity makes the scale infinite and every code of its row a NaN. Nothing is refused and nothing is logged, so a damaged checkpoint quantizes into a model that runs and is wrong. Metal counts such weights and refuses the tensor by name (`MetalLinearOp::quantize`, `Notebooks/MetalQuantizedWeights.md` 2.1), as its BF16-to-FP16 load already refuses a value FP16 cannot hold.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp8WeightQuantization.cu` (`quantize_fp8_per_channel_kernel`), and the FP4 kernel beside it @ 0.21.0-dev+122

## Llama 3.2 3B at BF16 on Metal scores a sequence further from HuggingFace than either accepted BF16 run

`llama` · `mila-src` · `measured`

Mean negative log-likelihood over 1024 wikitext tokens: +1.25e-3 from HuggingFace FP32, against a bar of 8.97e-4, the further of HuggingFace's own BF16 (+9.0e-4) and Mila's CUDA BF16 (-5.5e-4). Its logits and greedy pass, at the same distance as the other BF16 runs, and FP16 on the same Mac is within 6.8e-5. The M1 selects FP16, so no model runs this path today. Not looked for: which operation loses it. A first step would compare per-layer outputs against CUDA BF16 on the same tokens.

`Lib/Tests/Dnn/Models/LlaMa/LlamaModel.HuggingFaceReference.Metal.cpp` (`Bf16.SequenceLogLikelihoodAndRanges`, fails); `Specifications/Archived/Dnn/Compute/Devices/Metal/MetalFirstModel.md` 2 @ 0.21.0-dev+121

## A reply written at temperature 0 spends 0.37 ms a token choosing the largest logit

`perf` · `mila-src` · `measured`

Found 2026-12-23 profiling Qwen 4: one thread block walks the whole vocabulary, 248,320 logits, on one of the card's processors. About 2% of a token on Qwen 4; the sampled path already spreads over many blocks. Every model written at temperature 0 pays it.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Sampling/Kernels/Sampling.cu` (`argmax_kernel`) @ 0.21.0-dev+212

## Any device memory taken and returned inside a reply makes the card wait at the next synchronize

`perf` · `architecture` · `mila-src` · `measured`

Found 2026-12-25 tracing Qwen 4's draft head: CUDA's default pool gives its memory back to the system at every synchronize, so each later allocation maps it again, about 0.65 ms, and the synchronize itself returned about 0.18 ms late. The draft head no longer allocates in a round, which was worth 1.6 ms of each. A copy that converts between formats still takes its staging memory this way, in every family. Likely fix: a release threshold on the pool, 64 MiB in the trial, to be weighed against the memory it keeps; or no conversion on a path that repeats.

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Transfer.ixx` (`cudaMallocAsync`) @ 0.21.0-dev+222

## A Qwen 4 plan held at the automatic ceiling says the model's trained maximum limited it

`qwen` · `api` · `mila-src`

Found 2026-12-23 in `mila-chat --output-format json`: `"context_limit": "TrainedMaximum"` at 262,144 tokens, where the model was trained to 1,048,576 and the limit is `kAutomaticContextCeiling`. A caller reading it concludes the model cannot go further.

`Lib/Src/Deployment/Planning/DeploymentPlanner.ixx`, `Lib/Src/Dnn/Models/Qwen4/Qwen4Model.ixx` (`withContextCeiling`) @ 0.21.0-dev+215

## Rope's angle loses accuracy far into a context, on CUDA and on Metal

`models` · `architecture` · `mila-src` · `measured`

**Rope's angle loses accuracy far into a context, on both backends.** Both compute position times frequency in single precision before taking the cosine and sine. Arithmetic, not measured: at position 8192 and a frequency of 1, the angle's own rounding is about 5e-4 radians, and at 128000 about 8e-3. Found writing Metal's Rope test against a double-precision reference, which holds the bar only to position 2048. Reducing the angle before the multiplication would remove it.

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Angle.cuh`; `Lib/Src/Dnn/Compute/Devices/Metal/Operations/Encodings/Rope/Kernels/Rope.metal` @ 0.21.0-dev+120

**Rotary angles lose accuracy on Metal at long positions.** Found 2026-12-24 beside Qwen 4's indexer: the table is made with the fast `cos`, `sin` and `pow`, and at position 262,141 a rotated FP16 value is off by up to 2.71e-3, against 8.5e-4 with the precise functions. Every family on Metal rotates with this table. Not measured: what it does to a long conversation's logits. The table is made once a load, so the precise functions would cost no decode time.

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Encodings/Rope/Kernels/Rope.metal`, `Lib/CMakeLists.txt` (`-fmetal-math-fp32-functions=fast`) @ 0.21.0-dev+221

## On a 16 GB Mac an automatic plan takes nearly the whole working set, so the first prompt waits or fails

`perf` · `architecture` · `mila-src` · `measured`

The design that would settle both is `Deployment.md` 12.10, whose budget is a direction and not decided.

**On a 16 GB Mac, Gemma 4 12B's first prompt at automatic context waits 1 to 8 seconds for macOS to free memory.** Found 2026-11-11 timing mila-chat's first reply. Automatic context takes 262,144, the model then holds 12.8 GB, and `getMemoryInfo` offers the planner the whole of `recommendedMaxWorkingSetSize` (12.71 GB) as though nothing else on the Mac needed memory. Metal stops holding idle buffers in place about 2 s after their last use, so between the load and the first prompt the weights become ordinary memory; the first prompt then pins 12.8 GB with almost nothing free, and macOS compresses 2 to 9 GB (part of it the weights) and swaps up to 0.9 GB before it can. First prefill of "Hello": 948 to 8423 ms at 262,144, 652 to 1154 ms at 8192. Since `0.21.0-dev+137` the load leaves no copy of the weights in the file cache (11 s to 1.7 s), and a trial of that read at +135 left this unchanged. Not measured: a prompt after the model has sat idle, and what context the Mac's real free memory would allow. Scripts and logs `metal\first-prompt`. Measured since, 2026-11-12: idle, other applications, a renewed residency set and coming back after another app (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, W3a and W3b; `metal\sweep`). At `0.21.0-dev+138`, 2026-11-13, in the packaged Mila Assistant (its settings at `auto`): the plan came to 12,250,639,620 bytes, and the lock while Mila is in front held 11.4 to 11.5 GB of it before macOS refused the rest at the system's lock limit, leaving 0.06 GiB free. Each time Safari was in front macOS compressed 3 to 4 GiB of the let-go model, so each return re-read it. Logs `mac\desktop138`.

`Lib/Src/Dnn/Compute/Devices/Metal/MetalDevice.ixx` (`getMemoryInfo`) @ 0.21.0-dev+135

**On a 16 GB Mac, Gemma 4 12B planned at 98.5% of the working set loads and then fails its first prompt for want of GPU memory.** Found 2026-11-10 checking the plan of the build with prefill score rows (`Specifications/Archived/Dnn/Compute/Devices/Metal/MetalGlobalAttentionPrefill.md` fact 14). Q4_0, FP16, context 262,144: 11.408 GiB of an 11.840 GiB working set (96.4%) runs; with a 32-row score block, 11.658 GiB (98.5%), the load succeeds, device allocation equals the plan, and the first prefill of 512 fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Reproduced twice with the +131 binary run before, between and after. Not found: what the run needs beyond the plan, and whether a fused plan at 98.5% fails the same way (BACKLOG's Mac item says the planner takes a context at 99% of the working set and the model runs, measured on Llama). Worked around in the rule, which takes a block only where it fits twice over; that margin goes when the cost is priced.

`Lib/Src/Deployment/Planning/PrefillScoreRowsRule.ixx` (`choosePrefillScoreRows`) @ 0.21.0-dev+133

## Where Mila still loses time on a Mac

`perf` · `architecture` · `mila-src` · `measured`

Measured on the M1 Pro and not followed up. `Notebooks/MetalRates.md` section 7 has the rates they belong to.

**Mila's prompt on a Mac is about 250 ms slower after 30 s of idle, its memory wired or not.** Found 2026-11-12 measuring residency (`Dnn/Compute/Devices/Metal/MetalBackend.md` 5, W3a). Gemma 4 12B Q4_0 at 32K, Safari and Xcode open: a prompt at once after the first took 637 to 669 ms, and after 30 s of idle 885 to 1012 ms, with the weights and cache held wired by a renewed residency set or not. Not known: where the time goes (host encoding, GPU clocks, a lazily rebuilt object, the console path). LM Studio's time to first token stayed at 261 to 284 ms on the same schedule, but through its server with a different request, template and reply cap, against mila-chat driven through pipes: not a comparison. Like for like is MIS against LM Studio's server, the same request, one streaming client. Logs `metal\sweep\switch` and `lmstudio`.

`Lib/Src/Dnn/Compute/Devices/Metal/MetalExecutionContext.ixx` @ 0.21.0-dev+137

**Nobody has measured what the first load of a model on a Mac pays to prepare its kernels.** Found 2026-11-11 moving the kernels' compile into the build (`MetalBackend.md` 4.3). The first time the Mac saw the new library, preparing all 217 pipelines took 12.4 s; every run after took 7 ms, and after one kernel changed, 72 ms. A model prepares only its own kernels, when its operations are constructed, and that first load was not timed: every kernel was already prepared by the time a model ran. Not known either: whether a Mac that compiled the same kernels from source at run time paid the same, since those readings may all have found pipelines already prepared.

`Lib/Src/Dnn/Compute/Devices/Metal/Implementation/MetalKernelLibrary.cpp` (`pipeline`) @ 0.21.0-dev+134

**On a Mac under memory pressure, the first prompt timed after a held one reads up to a fifth slow, and the kernels' time does not.** Found 2026-11-10 measuring Gemma 4 12B Q4_0 beside llama.cpp (`Specifications/Notebooks/MetalRates.md` 7.1). 512 tokens after 4096 held read 133.0 tokens a second in eight readings of four loads with 0.5 GB of swap in use; with 1.1 GB in use, after a full-context planner load, the first timed reading of a load was 106.5 and 117.0 and the next three 133.0. The profiled GPU time was the same throughout, so the time is on the host, where is not known. The session of 2026-11-09 that gave 0.89 and 0.75 of llama.cpp read 140 and 106 to 110 in every reading, with 0.76 GB in use. A comparison takes several readings a cell and says how much swap was in use.

`Lib/Tools/MetalModelTiming/ModelTiming.cpp` (`depthRates`) @ 0.21.0-dev+131

**Metal's one-row FP4 and codebook products shift every code, and read their weights well under the M1 Pro's 200 GB/s.** Q4_0 and six bits left the lanes for a kernel that masks its codes in place (`Specifications/Notebooks/MetalMatrixPath.md` 7.1, 7.2), and Q4_0 now runs within 2 to 7% of reading its bytes. FP4's one row still reads about 138 GB/s on Llama 3.1 8B (`MetalRates.md` 7), slower in the one-row shape than on its lanes with its codes decoded by arithmetic or by a table; the codebooks' lanes are unmeasured on a model.

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`linear_quantized_lanes`, `linear_codebook_lanes`) @ 0.21.0-dev+134

**Gemma 4 12B's six-bit head reads at about 140 GB/s in a decode step, where the same kernel alone reads 164.** Found 2026-11-11 (`Specifications/Notebooks/MetalRates.md` 7.4): 5.39 ms a token for 755 MB in the model's profile; 1.245 ms for a quarter of the outputs alone, in a form that held the activations as vectors. Not separated: the form, the full head's size, or what runs before it. A wide RMSNorm launch likewise takes 7.3 us in the model against 4.1 alone.

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`linear_quantized_row`, `Int6Row`) @ 0.21.0-dev+134

**About 510 small kernel launches take 5.4 ms of Gemma 4 12B's 47 ms decode step on a Mac.** Found 2026-11-11 (`Specifications/Notebooks/MetalRates.md` 7.4): each already gives a thread one value, and a launch that does nothing costs 2.2 us, so only fewer launches would move them: CUDA's fusions, not yet on Metal. RoPE's decode takes 16 us a launch and the sliding layers' merge 20, neither looked at.

`Lib/Src/Dnn/Compute/Devices/Metal/` (`split_columns`, `rope_decode`, `gqa_decode_merge`, `residual`, `geglu`, `scale`, `gqa_write_decode`) @ 0.21.0-dev+134

## Four small defects in the Metal backend

`architecture` · `mila-src`

**Sampling's Metal kernel draws two compiler warnings in every build.** Found 2026-11-11, once the build compiled the kernels and printed what the run-time compile had kept to itself. Both are threadgroup variables written by thread 0 and read by every thread after a barrier, reported as used uninitialized whenever the `if` is false (`-Wsometimes-uninitialized`). Not looked into: whether the read is always after the write, and how to say so to the compiler. With them gone the kernels could build with warnings as errors.

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Sampling/Kernels/Sampling.metal`:703 (`shared_base`, `shared_start`) @ 0.21.0-dev+134

**Metal's kernel files share one scope, and all but one leave their macros defined.** Found 2026-11-11 reviewing the kernel library. The 23 kernel files compile as one source (`MetalBackend.md` 4.3), each repeating `#include <metal_stdlib>` and `using namespace metal;` as if it were alone. Every struct, constant and helper is in one global scope, kept apart only by an operation's prefix; no collision exists today. Only `Moe.metal` undefines its macros; the other 13 `MILA_` macros stay defined for every file after. A collision stops a Mac build.

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`MILA_QUANTIZED_LANES` and 12 more across the kernel files) @ 0.21.0-dev+134

**A small Gemma network's weights are priced 9,216 bytes under what it allocates on a Mac.** Found 2026-11-10 writing the test of a build with a block of prefill score rows. The tiny Gemma network of `Lib/Tests/Common/TinyDecodeNetworks.h` (FP16, unquantized, context 256, chunk 64), priced by `getRequiredMemory` at the device's allocation granularity, reports 6,029,312 parameter bytes and allocates 6,038,528, with or without a block; its state and scratch match to the byte. Not looked into: which parameter, and whether a published model's plan carries the same gap. The test compares state and scratch only and says so.

`Lib/Tests/Dnn/Components/Transformers/Gemma/Gemma.PrefillScoreRows.Metal.cpp` @ 0.21.0-dev+133

**On a Mac, a sliding layer that prefilled unfused would be given score buffers narrower than the op strides them by.** Found 2026-11-10 reading the unfused prefill for the block loop. `prefillScoreWidth` sizes the score buffers to the ring (window + chunk - 1) when only the sliding layers miss the fused kernel, which is what CUDA's op reads; `MetalGqaOp` strides its score rows by the context whatever the cache holds. No model reaches it: Metal fuses a head of 256 at every precision it runs. Since +133 the op refuses score buffers narrower than the context (`scoreBlockRows`) where it would have written past them, so the gap is a refusal and not a wrong answer.

`Lib/Src/Dnn/Components/Transformers/Gemma/Gemma.ixx` (`prefillScoreWidth`) @ 0.21.0-dev+133

## Compaction summarizes old tool results that could be cut without asking the model

`agents` · `mila-src`

Tool results are most of the tokens in the sessions measured (`Notebooks/CompactionSummaries.md`), and every one but the latest
goes to the model to summarize. Hermes first replaces long old outputs with a stub, with no model call
(`agent/context_compressor.py`, read in part). A step here would sit after clearing reasoning and before the summary: if it
brings the prompt below the trigger, no summary is written, which on Qwen 3.8 could replace minutes of generation. Against it:
it changes the prompt from the first result cut, so what follows is read again, from zero on Qwen; and whether a model reads a
file again after losing it is unmeasured. Measured on the captured sessions first, as its own change (2026-11-03).
Beside it: Codex keeps recent user messages word for word along with its summary (`codex-rs/core/src/compact.rs`), where here
only the message being answered and the policy's `kept` list are sure to survive.

`Lib/Src/Agents/Agent.ixx` `compactConversation` · `Specifications/Agents/Compaction.md` section 4 @ 0.21.0-dev+116

## An agent does not know how much of its context it has left

`agents` · `mila-src`

The model is told nothing of its budget, so it cannot plan around it: whether to read a large file, or finish now. Claude Code 2.1.300
sends `<total_tokens>N tokens left</total_tokens>` after every tool result. The agent could add one line to a result as it renders:
no tool, which would cost a round and be asked only when the model already suspects a problem; no new turn; and only the end of the
prompt changes, so the cached prefix holds. The number should be the reliable depth, not the context limit. It informs and never
enforces: the runtime keeps every limit. Unmeasured whether a model uses it or rushes because of it, every round or only at
thresholds; no evidence found beyond blogs. Measured on the captured sessions, with the pruning entry above (2026-11-03).
Master and worker streams would need this and more (`.internal/Ideas/AgentStreams.md`).

`Lib/Src/Agents/Agent.ixx` `addResult` · `Apps/Server/src/mila_llm_server/conversation.py`, `InferenceServerWire.md` 3.6 @ 0.21.0-dev+116

## Compaction runs again and again when each pass frees only a few thousand tokens

`agents` · `mila-src`

Found 2026-11-30 in the same run: at 18,432 tokens, Qwen building the Hello World plan compacted repeatedly, each pass recovering a few thousand tokens, which may be a general issue. Nothing stops a compaction that cannot make enough room, or tells the person. It was let try once more; the run is in that Mila folder (`%LOCALAPPDATA%\Mila\Assistant`) for the chain of events.

`Lib/Src/Agents` (compaction) and the session @ 0.21.0-dev+174

## An agent cannot start a process and keep working while it runs

`agents` · `apps` · `mila-src`

2026-11-05: the case that matters is long-lived, an agent running a process across its tool calls. `ProgramContainer::run` starts a program and waits for it, and nothing it starts outlives the run, so a dev server cannot stay up while later tool calls test against it, except inside one command. The model sees output only when the run ends, and nothing can be typed into a running program. `run_command` caps a run at 600 seconds. Under the wait, `MxcProgramContainer` already uses `mxc_spawn_json`, reads each output stream on its own thread and polls `mxc_sandbox_try_wait` (`ContainedPrograms.md` 4.8), so MXC gives what a handle would stand on. Not designed: a handle that lasts across calls, how long it may live, when the person is asked, and how a model reads its output and stops it. Windows only, as all of the container is.

`Lib/Src/Agents/Programs/ProgramContainer.ixx`; `Lib/Src/Agents/Grants/ToolGrant.ixx` (`runProgram`); `Specifications/Agents/ContainedPrograms.md` 4 @ 0.21.0-dev+119

## Four limits of the grant and its container, kept for v0.21

`agents` · `mila-src`

**A grant opens a device a link leads to before it refuses it, on every platform.** Found 2026-11-17 designing the Linux grant. A symbolic link in a granted folder to a device (`/dev/...` on macOS and
Linux) is followed and the device opened, and only then is it refused as not a file or folder; on Linux a device whose
open has an effect of its own is reached the same way. Windows' path form refuses device names, but a link to a device
was not looked at there. Linux could open with `O_PATH` and open again through `/proc` once checked; macOS and Windows
have no such call, so whether it is worth one platform's design differing is not decided.

`Lib/Src/Agents/Grants/GrantFileSystem.*.ixx` (`openExisting`, `openChild`); `Specifications/Agents/ToolCalling.md` 3.4 *Files on Linux*, *Not chosen* @ 0.21.0-dev+153

**With MXC built in, opening the container from an empty path throws instead of returning why there is none.** Found 2026-11-17: `MxcProgramContainer::open( {} )` throws `absolute: The filename, directory name, or volume label
syntax is incorrect`, where its contract and the absent twin's return the reason. It made the 14 `ContainedRunTest`
tests fail instead of skip until 0.21.0-dev+156, whose tests no longer open an empty path. No caller passes one today
(the session opens the file beside itself), so it is only the contract.

`Lib/Src/Agents/Programs/MxcProgramContainer.Windows.ixx:221` (`std::filesystem::absolute( library )`) @ 0.21.0-dev+155

**On NTFS a contained run walks its folders whole before every run.** 2026-10-31 (`ContainedPrograms.md` decision 7, narrowed): `ReadDirectoryChangesW` on NTFS reports no name made
outside for a file inside, so off ReFS every run walks the granted folders whole -- about 115 ms for 7,500 files,
5.5 s for 358,000 (`Notebooks/MxcConformance.md` section 7). NTFS's change journal records a link added
(`USN_REASON_HARD_LINK_CHANGE`); whether it can be read without an administrator is unmeasured.

`Lib/Src/Agents/Programs/SecondNameWatch.ixx` (`watcher_reports_every_name_`) @ 7b5248a2

**The grant refuses a file with a second name even when every name lies inside the folder.** 2026-10-27 (`ContainedPrograms.md` decision 5): kept for v0.21.0. `FindFirstFileNameW` and
`FindNextFileNameW` list a file's names, so the grant could accept a file whose names all lie within granted
folders giving at least the access asked, as the container's walk does (`ContainedPrograms.md` 4.3). A project
whose files are linked between two of its own folders is refused today.

`Lib/Src/Agents/Grants/ToolGrant.ixx` (`requireOneName`) @ 7b5248a2

## A command run through the grant reaches every public host or none, never only the hosts a project needs

`agents` · `apps` · `mila-src`

2026-10-31: after phase 3 (network per call), a list of hosts allowed per project in Mila Assistant, and a
question for each new host. MXC's egress rules match address, protocol and port only; names are out of its scope
(`docs/backends/process-container/networking.md`). Its proxy mode (`runtimeConfig.networkProxy`, "Model 2") sends
WinHTTP traffic and `HTTP_PROXY`/`HTTPS_PROXY` to a loopback proxy the host runs, and asks for `egress.default: deny`
with `ingress.default: allow`. Unmeasured: what that ingress opens, and which tools (npm, git, pip, curl, dotnet)
go through the proxy inside the container. The proxy would decide the grant's network, so it is `Lib/Src`.

Seen again 2026-11-18 (`Specifications/Notebooks/MilaVisionEvidence.md` 4, G6): the question for such a command shows the
command and cannot show what its program will send, so it cannot meet the vision's "approve that specific thing".

Checked 2026-12-26: Mila now has a loopback proxy of its own (`Networking/PublicProxy.ixx`, `ContainedPrograms.md` 11.4), which refuses private addresses; it filters no names, so the list and its question are what is left.

2026-12-30: it is part 4 of how what leaves is held, `Specifications/Apps/Assistant/AssistantWhatTheModelIsTold.md` 9, and the only part that stops a downloaded package's script sending a project's files anywhere.

`Specifications/Agents/ContainedPrograms.md` decision 11; an absence -- no allow list by host name @ 7cf45bdd

## Microsoft has not been told of three accesses MXC's policy accepts that no grant gives

`agents` · `docs`

Measured 2026-10-27 on MXC v1.0.1, Windows 11 build 26300.9711: with the UI on, a contained process reads the
person's screen in every `processContainer.ui.isolation` mode, and no policy field refuses it; and a file with one
name inside a read-write folder and another outside it, or in a denied folder, is accepted for read and write through
its inside name (bubblewrap on Linux the same). MXC's `SECURITY.md` sends security reports to MSRC, never to public
GitHub issues, and Codex ships with the UI on (`codex-rs/mxc-sandbox/src/policy.rs`), so a public issue would tell
everyone first. 2026-10-27: report after the design spec; filed under the maintainer's account.

Also measured 2026-10-27 (`ContainedPrograms.md` phase 1): with no folder granted, a contained process reads much of
`HKCU` -- `Environment`, `Software`, `Software\Classes` -- and the policy has no registry field. 2026-10-31
(`ContainedPrograms.md` decision 8): a known gap for Mila Assistant, and told to Microsoft with the other two.

`mxc-cpp` (`policy-conformance-2.ps1`, `-3.ps1`); an absence -- no report made to Microsoft @ 7b5248a2

## Two of the agent's answers to a stop or a cut have no test that fails without them

`agents` · `ci`

Found 2026-10-25 writing the limit tests: a round with several calls, stopped at its first, gives every call after
it a stopped result -- the tests' model makes one call per round, so nothing reaches them. And a result cut between
two bytes of one character drops the character's leading bytes; the test's result is ASCII, so no cut lands inside
a character.

`Lib/Src/Agents/Agent.ixx` (`respond`, `dropIncompleteLastCharacter`) @ 6f077474

## A result that carries no outside text still marks a chat as having read from outside

`agents` · `mila-src`

**Listing an empty folder marks a chat as having read from outside.** Found 2026-11-28 in the twelfth walk: Mila's first call in the new project's empty folder was `list_folder`, which returned "(empty)" and exposed the chat, so every command after it was asked each time. Nothing came in; a result that names no file carries nothing that could direct Mila.

`Apps/Assistant/Session` and `Lib/Src/Agents` (`FileTools`' `list_folder`, whose every result exposes) @ 0.21.0-dev+169

**A tool call that fails on what it met still marks the chat as having read from outside.** Found 2026-11-19 at phase T2; narrowed 2026-11-20 at phase 5, where a refusal by the grant alone (`GrantRefusal`) no longer exposes. Every other failure still does, though many are the tool's own words with no outside text (*there is no file*, a path outside the folder). Telling those from an error that carries outside text, such as an HTTP error body, is undecided.

`Lib/Src/Agents/Tools/ToolGate.ixx` (`answer`); `Specifications/Agents/ToolCalling.md` 3.3 *What a result may cause* @ 0.21.0-dev+160

## What Llama's models do when they are offered a tool

`llama` · `agents` · `measured`

The evidence `BACKLOG.md`'s *Tool calling has never been driven through an app's task on Llama* starts from.

**Llama 3.1 8B FP4 answers as though a tool's result were made up.** Measured 2026-10-25 through `Mila::Agents::Agent`, the publisher's sampling, seeds 1 to 6, one question about the weather
in Paris and a tool returning "Sunny, 17 degrees Celsius." The rendered prompt is Meta's template: the result is an
`ipython` turn, quoted as the template quotes a string. With the tools in the first user message, the template's
default, it called once every time and then used the result once in six: "This is just an example response and may
not reflect the actual weather", "The function `get_weather` is not defined in the given code snippet". With them in
the system message, two of six; with that and Chat's when-to-call system prompt, one of six, three runs making no
call. Its manifest says `agentic: false`, so the agent's gate does not ask it to. 3.2 3B in the same runs: zero of
twenty-four. Data `agent\llama_sweep.txt`, `llama_sweep2.txt`.

`Lib/Tests/Agents/Agent.Cuda.cpp` (`askForTheWeather`); scratch-store package `Llama-3.1-8B-Instruct-fp4` @ efa24591

**Llama 3.2 3B offered a tool in the system message says it will call it and does not.** Measured 2026-10-25 at temperature 0, ten questions that need no tool and six about the weather now. With the
tools in the system message and the system prompt saying when to call, as Chat now renders them, 3B FP4 and BF16
alike answered all ten directly and called `get_weather` for none of the six: "I'll check the current weather
for Berlin." and stop, or a sentence and then the call, which the Llama grammar reads as text. With the tools in
the first user message, the template's default, it called for all sixteen. Meta's documented 3.2 prompt, with
pythonic calls (llama-models `text_prompt_format.md`), plus the same sentence: ten of ten, three of six. Data
`llama-tools\` (`mila-3b-*`, `meta-3b-fp4.jsonl`, `chat-live-Llama-3.2-3B-Instruct-fp4.jsonl`).

`Apps/Chat/Prompts/tools-weather.json`; scratch-store package `Llama-3.2-3B-Instruct-fp4` @ e8df2aef

**Llama 3.1 8B FP4 writes some tool calls in a shape its template does not define.** Measured 2026-10-25 through the server at temperature 0, tools in the system message
(`chat_template_kwargs.tools_in_user_message: false`) and a system prompt saying when to call: of six weather
questions, three became calls, two were written `{"type": "function", "function": "get_weather", "parameters":
{...}}`, and one was a sentence and then the call. The server answered those three as text, as it does any call
that does not parse. The same questions on Q4_0 weights, Mila's and llama.cpp's alike, gave six well-formed calls,
and on FP8 weights quantized on load six as well. In Chat, which now renders that way, two of six (the answers
used the result) and two answered empty. Data `llama-tools\mis-8b-fp4-guidance.jsonl`,
`mila-8b-fp8-guidance.jsonl`, `chat-live-Llama-3.1-8B-Instruct-fp4.jsonl`.

`Lib/Src/Dnn/Models/LlaMa/Llama.ChatProtocol.ixx` (`templateReplyGrammar`); scratch-store package `Llama-3.1-8B-Instruct-fp4` @ e8df2aef

**Both call again, or doubt the result, whoever made the call and at any precision.** Measured 2026-12-27 at the
publisher's sampling, 20 seeds a case, on a note holding the answer and on the weather in Paris, with the tools in the
user message and in the system message. 3.2 3B FP4 and BF16: it called again 20 times in 20 in all four cases, and the
BF16 weights' logits are held to HuggingFace's by test. FP4 did so after a call it had made itself too, and with the call
written behind `<|python_tag|>`, ended with `<|eom_id|>` or not. 3.1 8B FP4: from the note it answered 8 and 19 times in
20, from the weather 0 and 0, saying the result was an example. 3.1 8B FP8: it called again 20 in 20 in three of the four
cases, and answered once in 20 in the fourth. The prompt is Meta's template (`LlamaChatProtocolParity`). Data
`triage232\` (`p3.log`, `p8.log`, `v3.log`, `v8.log`, `f3.log`, `f8.log`).

`Lib/Tests/Agents/Agent.Cuda.cpp`

## Making a project in a chat has Gemma read the whole conversation again, about 40 s on the Mac

`agents` · `apps` · `perf` · `measured`

Measured 2026-12-02 with round recording on (Mac M1 Pro, Gemma 4 12B Q4_0, `mac\mxc\measure.mjs`, log kept on the Mac as `~/mila-work/mxc-checks/measure-app.log`): the round after `make_project` waited 39.6 s for its first token. The project brings its tools and changes the system prompt, both at the prompt's start, so everything after them is read again. The round before it, the person's "yes", waited 24.7 s: the chat had been named, which takes the naming passage out of the prompt, and the reply before it was long with thinking (`BACKLOG.md`, *A Gemma reply longer than about 1,024 tokens*); which of the two made it was not separated. A new chat's first message waits 26 s for about 3,750 tokens of prompt and tools; on 2027-01-02, 31 s for 4,374, and 33 s with a picture in it. Likely: the parts that change kept after the parts that do not, the tools a project brings declared from the start, and the prompt's start kept ready for a new chat.

`Lib/Src/Agents/Implementation/Agent.cpp` (`nextRound`, a changed framing); `Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`systemPrompt`, `refreshTools`) @ 0.21.0-dev+178

## What one conversation leaves unsettled in Mila Assistant

`apps` · `agents`

**A new chat in the Workspace is not added to the Chats list, nor named.** 2026-12-16, in the dev window: a new Workspace chat did not appear under Chats and was not named. Not looked into (the week's tokens ran out): whether the session stores and names it and the page does not list it, or it is never stored.

`Apps/Assistant/Session` (`beginChatIn`, `askForChatName`), `Apps/Assistant/Ui/views/workspace-explorer.js` @ 0.21.0-dev+199

**An unfinished setup interview cannot be taken up again once Mila Assistant has one conversation.** Found 2026-12-15 moving the page to phase 2 step 1 of `AssistantMasterSession.md`: an earlier chat opens only to be read, the setup's included, so a person who quit part way through the interview sees it under *Needs you* but cannot answer it; what they write goes on in a new chat, with the general prompt. How the setup goes on in the one conversation is undecided. The page test for it is skipped with that reason.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`conversation.open` views only), `Apps/Assistant/Ui/tests/onboarding.test.js` (skipped test) @ 0.21.0-dev+195

**What a chat, a session and an "active" chat are, and when a chat is active, is not settled.** 2026-12-12, removing the green mark for now: chats, chat sessions and when a chat is active are still to be discussed. In the first project-app runs a stopped chat, a chat whose reply had ended and the one in use all read alike in a project's Sessions, each "New session", one with the dot.

`Specifications/Apps/Assistant/AssistantInterface.md` 4.7, `Apps/Assistant/Ui` (the `active-chat` mark) @ 0.21.0-dev+191

**While a reply waits on a card, a new chat, a project made from the window or a setting changed waits behind it.** Found 2026-12-06 in the walk, where opening Greetings showed the frogs chat; opening a chat is answered at once since 2026-12-07 (`AssistantInterface.md` 4.7). From the code, not reproduced: `conversation.new`, `project.new`, `settings.set` and the rest still go to the worker's queue, which is blocked inside the turn until the card is answered.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the reader queues every request but a few for the worker) @ 0.21.0-dev+181

**Loading a model in Mila Assistant starts a new conversation, though the conversation is meant to outlive the model.** Found 2026-12-01 fixing the walk (a launch part way through the Greetings chat): the chat opened before the model loaded was cleared by the load, so the onboarding path now opens it again after `switchModel`, and the page clears its transcript whenever the state names a new model (`state.js` `reduceSessionState`). `Direction.md` 4.3 has the session's conversation outlive the model, and `Mila::Agents::Session` keeps it apart; the app's clear ("Model switched. Conversation history cleared.") predates that and is Chat's behaviour carried over. Not decided: whether switching models in an open chat should keep it.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`switchModel` calls `startNewConversation`) @ 0.21.0-dev+177

**A message typed straight under a project chat's answer went to the workspace, as a new chat.** Found 2026-12-21 with Qwen 4 35B-A3B as the master: the first message, about the Hello World project, became a chat in that project; the reply typed straight under its answer was saved as a new workspace chat (`New chat`, no project). A message written in another context begins a new chat by design (`AssistantMasterSession.md` 4.2), so the question left is why the window's context was the workspace while the project's answer was on screen. That its prompt was read again from the start (5.1 s to the first token) was another defect, a call's arguments rendered in another order than the model wrote them, since fixed.

`Apps/Assistant` @ 0.21.0-dev+208

## Mila is not told what its app knows: which model it runs on, and what became of a project

`apps`

**A project made from a chat keeps none of that chat's folder, and its note is never brought up to date.** Found 2026-11-27 in the same walk: the folder was given after the chat moved into the HelloWorld project, yet the project's `folders` is empty, so a new chat in it starts with no folder. Its understanding note, written once when the project was made, still says the next step is to ask the person how to begin, after the files were written, built and run; the model called `note_understanding` once and not after the plan or the build. In the replay the same day it was never called, so the project has no note.

`Data/TestUser/Mila/Assistant/Projects/project-20261127151632-dd1c55` (`project.json`, `understanding.json`) @ 0.21.0-dev+166

**After setup downloads a model, the first chat on it does not know it is that model, and asks whether the person means a machine learning model.** Found 2026-11-26 reading the walk of the interview. The first chat on Gemma 4 26B-A4B after setup downloaded it opened "Are you ready with the new model?"; the model searched the person's chats for "new model", found nothing (the interview offered "a download" and never said "model"), and asked whether they meant a model for a project or a machine learning model. The system prompt says nothing of which model is running, that it was just downloaded, or what setup did.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the system prompt); `Apps/Assistant/Prompts/interview.json` (`assess_needs`, "do not name any model") @ 0.21.0-dev+165

## What Gemma 4 gets wrong when it builds something in Mila Assistant

`gemma` · `apps`

Each seen in one run or a few between 2026-11-19 and 2026-12-19, on prompts since rewritten in part. Mila Assistant is tested with Qwen 4 35B-A3B now, so each is looked for again before it is worked on.

**Mila rewrote a whole file five times around the same compile error, then ended the reply inside its thinking with no words, the build still failing.** Found 2026-12-19 in the first windowed-calculator run (`conversation-20261219180343-4b0f19`, Gemma 4 26B-A4B Q4_0): after fixing the first build's wide-string errors, `cl` reported C2664 "argument 9 from 'const int' to 'HWND'" on `CreateWindow("BUTTON", b.label, b.id, ...)` (one argument too many); Mila replaced the whole 6 KB `main.cpp` with `write_file` five times, each keeping the stray `b.id`, built four times, and once called a tool that does not exist (`cmake_build`). Round 22 thought for 57 s, wrote the program inside its reasoning, never closed it, and stopped: no answer, no call, so the reply ended empty over an unbuilt write. The page showed nothing to say it failed. Not looked at: what the window drew for the empty reply.

`Apps/Assistant/Session` (a reply whose last round closes no reasoning and gives no answer), `Apps/Assistant/Prompts/general.json` (`write_file` against `edit_file` after a build error) @ 0.21.0-dev+201

**A project-app reply's first round wrote a tool call that could not be read, beside naming the chat.** Found 2026-12-13 in the successful household spending run (conversation-20261213164820-4615e7): round 1 ended with one call made (`name_chat`) and one unreadable; the reply went on to keep an app. What the unreadable call was, and what the person saw of it, has not been looked at.

`Apps/Assistant/Session` (`unreadableCall`), `Lib/Src/Dnn/Models/Gemma` (`describeUnreadableToolCall`) @ 0.21.0-dev+192

**Gemma 4 26B-A4B writes the same two JavaScript mistakes in most project apps, and the check's refusal names neither fix.** Found 2026-12-12 on the first-run drives: `.map( [ a, b ] => ... )`, a destructured parameter without its parentheses, in runs 5, 7 and 9 (the parser's "Malformed arrow function parameter list"), and in run 9 a `context.format.currency` the kit does not have. Run 9 spent its three versions on them and made no app; runs 6 to 8 made one. A refusal for a known parser message could carry the fix in words.

`Apps/Assistant/Ui/app-checks.js` (the problems told back), `Apps/Assistant/Prompts/general.json` @ 0.21.0-dev+192

**A project's page says the work is done and waiting on the person, while its plan says it stopped part-way.** Found 2026-12-08 in the screenshot of Hello World App: the plan reads 3 of 5 done, stopped at "Build the project using Ninja"; *What Mila understands* says the application "was successfully built with Ninja and verified"; *Next* says "No further steps required for this task" and offers *Answer and continue*; the header says *Waiting on you*. Likely, not checked: Mila did the work and never marked steps 4 and 5 done, so the plan counts as stopped.

`Apps/Assistant/Ui` (the project page's *Summary* and *Next*) and the session's plan record @ 0.21.0-dev+183

**Mila ran the same failing build again with nothing changed, and never looked up why it failed.** Found 2026-12-07 reading the Hello World App session (`conversation-20261207200440-14caa6`, Gemma 4 26B-A4B Q4_0): asked to use `import std;` with CMake and Ninja, Mila changed only `cmake_minimum_required` and `CMAKE_CXX_EXTENSIONS`, and `cl` said `C2230: could not find module 'std'`. CMake 4.4.4's own help says `import std` needs the experimental `CMAKE_EXPERIMENTAL_CXX_IMPORT_STD` gate, whose value is built into `cmake.exe` and in none of the installed documentation, and `CXX_MODULE_STD` on the target; the way without the gate is the toolset's `modules/std.ixx` built as a module library, as `cmake/StdModule.cmake` does. Mila reverted to headers, rebuilt, then ran the identical failing build again (its `edit_file` of `CMakeLists.txt` refused as unchanged), ran `cl` alone, used neither `web_search` nor CMake's help, and asked the person. Discussed, not decided: a command's result saying, as a fact, that the same command failed before with nothing changed since; and a general word in the prompt to look a failure up before trying again.

`Apps/Assistant/Prompts/general.json` and `Apps/Assistant/Session` (`run_command`'s result) @ 0.21.0-dev+181

**Mila names a project "Hello World Project", and its chat the same as the project.** Found 2026-11-28 in the eleventh walk: a project called "XXX project" is redundant, named so after the person called the work a project; the setup's chat was named "Hello World Project" too, as its first message after the setup names it (`AssistantOnboarding.md` 4.4). Also in the replays: Mila closes the project question with a second "Would you like it?", and missed `name_chat` in 2 of 9 chats. Walk 16 (2026-11-29, `+171`): the setup's chat is no longer renamed (it ends with the setup), but Mila still names the project and its first chat the same, "Hello World C++ 23" for both, calling `name_chat` and `make_project` in one round.

`Apps/Assistant/Prompts/general.json` (the `make_project` and `name_chat` passages) @ 0.21.0-dev+170

**A C++ modules project fails to configure, and Mila marks the failed step done and skips the rest.** Found 2026-11-28 replaying the eighth walk on Gemma 4 26B-A4B Q4_0 (`helloworld\walk8.log`): asked for "a simple c++23 module based project", Mila wrote a `CMakeLists.txt` with `FILE_SET CXX_MODULES` and ran `cmake -S . -B build`, which chose NMake Makefiles and failed: "modules are not supported by this generator ... supported only by Ninja" (exit code 1). Mila then marked the configure step **done**, though the prompt says never to mark a failed step done, skipped build, run and commit, and asked whether Ninja is installed. Nothing tells it which generators the computer has (VS 2026 ships Ninja) or to try another before giving up. Its `hello_module.cppm` would not have compiled either (`public:` at namespace scope, `import <iostream>;` in the global module fragment).

`Apps/Assistant/Prompts/general.json` (the commands passage) and `Apps/Assistant/Session` (`ProgramSetup`, the tools a command finds) @ 0.21.0-dev+169

**The model wrote its reply twice around `note_understanding`.** Found 2026-11-27 reading the HelloWorld walk on Gemma 4 26B-A4B: turn 16 is the reply and the `note_understanding` call together, and turn 18, after the tool's result, is the same reply word for word. The page showed it once. A call always gets a round after it, so "end the turn by calling" cannot be done as written, and the result ("Noted for the project ...") does not say the reply was already given. Prompt and result changed the same day (call it before the reply; the result says to write the reply once); not yet seen working, since the 26B replay of the walk never called `note_understanding` at all.

`Apps/Assistant/Prompts/general.json` (the `note_understanding` passage, "end the turn by calling") @ 0.21.0-dev+166

**Gemma 4 12B FP4 often sends a file tool's path as `="."`, and some of its calls are not understood at all.** Found 2026-11-19 checking `AssistantInterface.md` phase 8 on the real session. Asked to read `notes.txt` and write
`summary.md` in a project's folder, the model's calls were stored with arguments `{"path":"=\".\""}` and `{"path":"=\"\""}`,
and two more were refused as `[tool call not understood: <|tool_call>call:list_folder{path:,"."}<tool_call|>]`; the
turn ended with no file written. The same prompt run again wrote the file with clean calls. Phase 4's run on the same
model stored `{"path":"=\".\""}` and `{"path":"=\"notes.txt\""}` before recovering. Not
seen on the Mac's Q4_0 in one run. Whether the model writes this or the reading takes it so is not known.

`Lib/Src/Dnn/Models/Gemma` (Gemma's chat protocol, its tool-call reading); `Apps/Assistant/Session` @ 0.21.0-dev+158

## Mila Assistant's commands: four things that can mislead the model

`apps` · `agents`

**A script the model writes and runs hides a failed step from the command's exit code.** Found 2026-11-27 in the second HelloWorld walk (Gemma 4 26B-A4B, `conversation-20261127171128-ecad1e`, turn 29): the model wrote `build.ps1` (cmake, cmake --build, `./build/Debug/HelloWorld.exe`) and ran `.\build.ps1`. The last line failed (NMake has no `Debug` folder) and the result read `Exit code: 0`, the error only under standard error: the wrapper runs the command's statements one at a time, and the script is one statement, whose cmdlet errors do not fail it. A program failing inside the script is not stopped at either. The prompt now asks for steps as commands of their own; the wrapper still lets a script through.

`Apps/Assistant/Session/Src/Tools/Assistant.CommandTool.ixx` (`script`) @ 0.21.0-dev+166

**Every CMake build in a command warns that `/Zi` is overridden by `/Z7`.** Found 2026-11-27 in the same replay: `cmake --build build` on a default Debug project printed `cl : Command line warning D9025 : overriding '/Zi' with '/Z7'` on standard error. The 26B read past it; it is on every build, and a model told to fix warnings may chase one it cannot fix.

`Apps/Assistant/Session/Src/Tools/Assistant.ProgramSetup.Windows.ixx` (`_CL_=/Z7`) @ 0.21.0-dev+166

**A command's output names a different folder from the one the person gave Mila.** Found 2026-11-27 reading the HelloWorld walk on Gemma 4 26B-A4B. The folder given was `C:\Users\...\Src\Mila\HelloWorld`, and `request_folder`'s result said so, but `New-Item`'s output inside the container read `Directory: D:\Mila\HelloWorld`. The model let it pass this time; a model that writes an absolute path, or a person reading the tool card, meets two names for one folder.

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the folder mapped into the container) @ 0.21.0-dev+166

**A pnpm project may not build under Mila Assistant's commands, which tell Node to keep links as named.** Measured 2026-10-31 (`Notebooks/MxcConformance.md` 7.1): in MXC's container Node's resolving of a script's real
path stats the drive's root, which is refused, so every `node` and `npm` run failed; `--preserve-symlinks
--preserve-symlinks-main` lets them run. pnpm lays `node_modules` out as links into its store and relies on real
paths; a pnpm project under those options is not measured. `dotnet build`'s first run in the container also reports
installing a development certificate; where it lands is not measured.

`Apps/Assistant/Session/Src/Tools/Assistant.ProgramSetup.Windows.ixx` (`NODE_OPTIONS`) @ 7cf45bdd

## A Python program with a tkinter window does not start beside Mila on Windows: Tcl says it cannot find init.tcl

`agents` · `apps`

Found 2026-12-19, measured the same day (`Specifications/Notebooks/MxcConformance.md` 7.10): Tcl lists every folder from the drive root down to its library, the container refuses those listings, and given a plain path Tcl takes the refusal for `init.tcl` missing. `enumeratePaths` helps only on the drive root, and being inherited it then lets the run list every folder on the drive. `TCL_LIBRARY` set to the library's `\\?\` path lets tkinter and ttk start with Mila's request unchanged; whether to take it is still to decide. The Mac and Linux are not measured.

`Lib/Tests/Agents/ToolGrant.Programs.cpp` (`ATkinterProgramRunsBesideThroughPythonwAndWhatItPrintedIsReturned`, failing, with diagnostic prints), `Apps/Assistant/Session` (the environment a `.py` run is given) @ 0.21.0-dev+201

## Mila is never told that an app it made failed while shown, and what an app shows never reaches Mila

`apps` · `agents`

2026-12-16: Mila, as the assistant, needs to hear from the harness or a tool when something has not worked and action is needed. `write_app`'s check feeds problems back before a version is kept, but an app already kept that fails while shown (Ants' app, kept under the kit before +198's rule for pages no one can reach) is known only to the window, which shows "There was a problem opening ..." and an *Ask Mila to fix it* button. Found the same day: `AssistantProjectApps.md` 4.7's "what the app tells Mila the person sees" is kept in the page and never sent. Seen the same day: asked by the button, Mila got only the person's words, and `read_app` gives the document, not why it failed, so it guessed, and its new version kept the fault. Proposed, not decided: the window tells the session with the kit's reason; Mila says in words what happened and fixes it, the button going; 4.7 wired in the same change. still to decide: Mila starting a reply of its own at once, or raising it with the person's next message (leaning to at once when nothing else runs). Also open: a waiting note (from a chat that read outside content) is no longer shown to the person at +198, so nothing accepts it and new chats never get it; what replaces the person's check (`AssistantInterface.md` 5.6) is undecided.

`Apps/Assistant/Ui/views/project-app.js` (`record`, `app.failed`), `Apps/Assistant/Ui/state.js` (`appViews`, whose comment says it goes "to Mila with the next message"), `Apps/Assistant/Session` @ 0.21.0-dev+198

## A project made inside another gets its folder beside the parent's, not inside it

`apps`

2026-12-16: Ants, within Creatures, has `Documents\Mila\Ants`, not `Documents\Mila\Creatures\Ants`, so the person's file manager does not match the tree. Section 5's rule was proposed, never decided. Leaning, not decided: a folder Mila makes for a new project inside another goes inside the parent's when that folder is one Mila made too; moving a project in the tree never moves files, so the two can still part after a move. Flagged for now.

`Apps/Assistant/Session` (where a made project's folder goes); `Specifications/Apps/Assistant/AssistantWorkspaceNodes.md` 5 ("The tree is a record, not the folders") @ 0.21.0-dev+197

## On the Mac, Electron's helper says it was not allowed to open its own Resources folder to its sandbox

`apps`

Found 2026-12-12 running `npm run test:frame` and scenario 23 on the Mac over ssh: each start prints `sandbox_extension_issue_file failed for .../Electron Helper.app/Contents/Resources: 1 (Operation not permitted)`. The 42 frame checks pass regardless. Not known: whether the helpers' renderer sandbox is weakened by it, or whether a signed, packaged Mila Assistant prints it; it bears on 4.5 of `Specifications/Apps/Assistant/AssistantProjectApps.md`, where the operating system's sandbox around a frame is not yet measured on any platform.

`Apps/Assistant/Window` on macOS (Electron 44.9.3, unpackaged; seen packaged in Mila Desktop at 0.21.0-dev+138) @ 0.21.0-dev+190

## A chat shows every call Mila made, and the person cannot choose to see less

`apps`

2026-12-07: everything is shown; chat settings come later, to let a person see only what they want. Every call is one quiet line today, a grant's card the only card (`MilaAssistant.md` 3.1's transcript). Not designed: which settings, chat by chat or for all.

`Apps/Assistant/Ui/views/transcript.js` (every call a line) and Settings @ 0.21.0-dev+181

## The Store package's taskbar icon sits on a grey square

`apps` · `distribution`

Found 2026-11-30 pinning the developer-signed MSIX installed 2026-11-28: a grey background where every other icon is transparent. Windows plates a packaged app's `Square44x44Logo` on the taskbar and Start unless the package carries `Square44x44Logo.targetsize-<n>_altform-unplated.png` variants (resolved through `resources.pri`); ours carries the four plain assets only. Not yet read: whether electron-builder copies qualified asset names and makes the `resources.pri` they need. The NSIS install's `Mila.exe` icon is transparent at every size (checked: corners alpha 0 at 16 to 256 px).

`Apps/Assistant/Window/icons/appx` and electron-builder's appx target @ 0.21.0-dev+174

## A project's code file opens as plain text, and nothing in the app edits a file

`apps`

Raised 2026-11-30; set aside to finish the Navigator. Today a file from the explorer opens read-only in the Made drawer, Markdown rendered and code as unhighlighted text. Candidates named from recall, documentation not yet read: Monaco (VS Code's editor; heavy, uses workers the page's CSP would have to allow) and CodeMirror 6 (modular, light). Leaning, not decided: CodeMirror 6, the file in the main view as the Navigator implies, viewing first and editing after, since editing meets the project's history (phase 2) and Mila writing the same file. Either adds a shipped dependency (NOTICE.md).

`Apps/Assistant/Ui/views/made.js` (`contentsOf`) and the explorer's open @ 0.21.0-dev+174

## What Mila remembers of a person and their work is kept on disk as plain text

`apps`

The person record, chats, round records and project notes are plain JSON, readable from any copy of the folder: a backup, a synced
folder, a disk taken out of the computer. Whether Mila Assistant encrypts them is undecided and needs more thought (2026-12-27);
v0.21.0 is not expected to have it. A design is proposed, a setting the person turns on or off, the same on Windows, macOS and Linux,
through the one layer that owns those files, and its section 9 lists what has to be decided first.

`Specifications/Apps/Assistant/AssistantStoreProtection.md`

## A chat cannot be shared with someone who does not have Mila

`apps`

2026-11-27, during the HelloWorld walks: the chat should have a share feature, so others can see a chat properly. Discussed the same day: a self-contained HTML file (the transcript as the window draws it, thinking and tool calls folded with `<details>`, no script, opens offline in any browser) as the main form; Markdown to paste into an issue or a message; PDF through Electron's own print to PDF. Made on this computer and sent by the person, never uploaded by Mila (AssistantInterface.md rule 7); what goes in (thinking, tool results, folder paths, file contents) shown and chosen before the file is made.

`Apps/Assistant/Ui` (the chat's menu) and `Apps/Assistant/Session` (the stored conversation) @ 0.21.0-dev+166

## Mila Assistant cannot install a gated model, since it no longer sends a token and has no step to ask for one

`apps` · `distribution`

Found 2026-11-18 building `AssistantInterface.md` phase T1. Listing and installing now send no token. The design has the person told and asked before a token found on the computer is used for a model that needs one; that question is not built, so such a model's install fails with the publisher's refusal.

`Apps/Assistant/Session/Src/Assistant.Models.ixx` (`installModel`); `Lib/Src/Distribution/Hub/HuggingFaceHub.ixx` (`makeAnonymousModelHub`); `Specifications/Apps/Assistant/AssistantOnboarding.md` 4.2 @ 0.21.0-dev+154

## Mila Assistant's web search has no test, and nothing lets one give it a scripted server

`apps` · `agents`

Found 2026-11-15 moving web search onto `HttpClient` (Network.md phase 3): its request, its status wording and the
new 1 MB cut run untested. `search` reaches the network only through the grant's own checked transport, which
connects to public addresses alone, and the endpoint is a constant, so no test can answer it from loopback or a
scripted transport. The page reader is tested through `read( arguments, transport )`; web search has no such seam.

`Apps/Assistant/Session/Src/Tools/Assistant.WebSearch.ixx` (`search`, `kEndpoint`), `Lib/Src/Agents/Grants/ToolGrant.ixx` (`transport()`); an absence -- no test names `WebSearch` @ 0.21.0-dev+145

## Three gaps in the session process's protocol

`apps`

**A session that fails as it starts hangs silently instead of saying why.** Found running the packaged session on the Mac, 2026-11-07: it found its prompts against the working directory (fixed the same day in `main.cpp`'s `executable_directory`), so `useActivity( "ask" )` threw before the request loop. The exception left `run` while the reader thread was blocked reading standard input, and the `jthread`'s destructor joined it, so the process answered nothing and printed nothing until its input closed; `main`'s "Fatal error" is reached only then. A stack sample shows the main thread in `~jthread` -> `join` and the reader in `getline`. Not Mac-specific: any throw before the loop does this.

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` (`run`, the `reader` jthread) @ 0.21.0-dev+126

**A client that sends on `turn.end` is refused as busy.** `turn.end` is sent from inside the turn and `busy` clears after it, so a `turn.send` written on reading
`turn.end` gets "A reply is still being written" (seen 2026-10-24 from a stdio script). The page waits for
`session.state`, so it does not hit this; `MilaAssistant.md` 4.1 does not say which message a client waits for.

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` `respond` @ a9087567

**The session sends a thought break when the model is not thinking.** Gemma 4 12B Q4_0 with thinking off, 2026-10-24: `turn.thought_break` after the tool result, with no thought
text before or after it. `MilaAssistant.md` 4.1 says it means the reasoning resumed. The page shows nothing for it.

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` `thoughtBreak` @ a9087567

## Mila Assistant can be built or packaged with an older part in it, and nothing says so

`apps` · `build`

**A change to Mila Assistant's prompts alone never reaches the session built beside them.** Found 2026-12-12 in the first project-app run: `general.json` edited after the last link of `mila-session`, and a build of the target did nothing, so `out/build/<preset>/Prompts/general.json` stayed the older text the session reads (hashes differed; copied by hand). The copy runs only when the program relinks, so an edit to prompts alone is invisible to a developer's session, and a run "with the new prompts" measures the old ones.

`Apps/Assistant/Session/CMakeLists.txt` (the `POST_BUILD` copy of `Apps/Assistant/Prompts`) @ 0.21.0-dev+191

**Mila Assistant's package can carry a session older than its page, and nothing says so.** Found 2026-11-27 installing the first Store package: it showed the model chooser instead of the onboarding, because `Window/session/` still held the session staged 2026-11-22, before onboarding (+164), beside the current page from `Apps/Assistant/Ui`, packed by `npm run build:windows:store` run alone. The `mila-app-store` target, added the same day, stages afresh as `mila-app` does; an npm build script run alone, on any platform, still packs whatever was staged last.

`Apps/Assistant/Window/package.json` (`prebuild:windows`, which checks only that the session exists) @ 0.21.0-dev+167

## No CI job builds Mila Assistant's installer

`apps` · `ci`

Removed 2026-10-26 when the installer began carrying the session (`MilaAssistant.md` 9.4): `npm run build:windows`
refuses to run without `Window/session/` staged from a C++ build, and the app's workflow (`assistant.yml`) has no C++ build. Before
that the job's upload was an installer that ran only the mock. Nothing builds the installer now but a person
with a Release build directory (`Apps/Assistant/README.md`, *Staging it for the window*).

`.github/workflows/assistant.yml`; an absence -- the `windows-installer` job removed @ 793bddb5

## A chat's preview of Mila's last reply can stop mid-word, with nothing to say it was cut

`apps`

Found 2026-11-16 checking AssistantInterface.md phase 2 on the real session with Gemma 4 12B: `reply_start` is cut at
160 bytes, which kept a character whole but ended "... at every step. This a". A wide window shows the whole 160
bytes in *All chats*, the overview and the risen conversation's lists, so the cut reads as the reply's own words. The
page cannot tell a cut from a reply that short; the summary could end a cut one at a word, or mark it.

`Apps/Assistant/Session/Src/Implementation/ConversationSummary.cpp` (`flattened`, `kReplyStartBytes`) @ 0.21.0-dev+149

## The setup picks one model for the computer, and could pick one for each role and fetch the rest while the person works

`apps` · `distribution`

Proposed 2026-12-22: read the computer once, choose the models for its roles (master, agents, supervisor), start on a suitable master, and download the rest in the background on a schedule. A fingerprint of the hardware says when to choose again. The roles beside the master and a machine profile measured at install and when the hardware changes are `Direction/DynamicDeployment.md` 13.3, open; `PinnableHostMemory`, kept in the settings by version, is a first piece of what the fingerprint would key.

`Apps/Assistant/Session/Src/Assistant.Models.ixx`, `Specifications/Apps/Assistant/AssistantOnboarding.md` 4.4 @ 0.21.0-dev+211

## The inference server's streamed chat reply arrives whole, after the model has finished

`apps` · `binding`

Every chat API, asked to stream, sends an opening chunk and keepalives while the model works, then the reply in one piece
once the turn ends (found by reading it; 2026-11-03: it is meant to stream). So a client shows nothing until the end,
however long the reply, and cannot time a prefill from its first token. Dated `+68`. The spec plans the fix as Phase 4 and
recommends it for v0.22.0, and nothing in `BACKLOG.md` or `Issues/` carried it. The reason it gives, that the parse runs
after the model finishes, no longer holds in the library: `Conversation::ReplyReader` has routed reasoning, answer and calls
as they arrive since Chat moved onto it. The binding does not expose the reader, and it knows no consumer, so that is
where the fix starts.

`Apps/Server/src/mila_llm_server/routes/factory.py` `_stream_chat` · `Specifications/Apps/Server/InferenceServerWire.md` 3.5, Phase 4 @ 0.21.0-dev+116

## The inference server and the bindings cannot name a shared prefix, so their new conversations read the system prompt again

`apps` · `binding` · `perf` · `measured`

`GenerateParams::shared_prefix` (`PromptCaching.md` 4.8) is set by `Mila::Agents::Agent` alone. A request to MIS on Gemma, Qwen 3.8 or Qwen 4 whose system prompt matches the last one's still reads it from the start when its messages differ: 3.8 s to 0.49 s on Mila Assistant's prompt with Qwen 4. An app exposing what the library has.

`Lib/Bindings`, `Apps/Server` @ 0.21.0-dev+210

## The .NET binding no longer matches the C++ API it projects

`binding` · `api`

Found 2026-12-24 comparing the two after `generate` gained a result. `Model.Generate` returns only a `FinishReason`, where C++ and Python return a `GenerateResult` with the prompt tokens reused. `LoadOptions` cannot leave a draft model out, and its `DeviceIndex` is 0 unless set, where the others choose the device, and it cannot name the shortest context an automatic load may choose (Python's `min_context_length`). `FormatPrompt` takes no template variables, so a prompt cannot be rendered with thinking off although `GenerateOptions.Thinking` can say it was. The rule is `DotNetBinding.md` 1. Nothing fails when they part, because the C# library runs against a mock and the shared surface (phase 1b) is not built; a commit check that compares the overlap, with the deliberate differences listed, would.

`Lib/Bindings/DotNet/Mila/Model.cs` (`Generate`), `LoadOptions.cs`, `ChatProtocol.cs` (`FormatPrompt`), `Lib/Bindings/Native/mila.h` @ 0.21.0-dev+218

## An edit to a low-level module rebuilds about 530 test targets, which makes a forced failure there cost minutes

`build` · `architecture` · `mila-src`

Found running change 1's forced failures (`Specifications/Notebooks/DeviceAssumptions.md`): each mutant of a device module rebuilt about 530 `MilaTests` targets, so eleven mutants were estimated at 40 to 50 minutes, and the run was cut to the two that mattered most. Two causes, not yet split by measurement: a module's bodies live in its interface unit, so a body edit changes what every importer sees; and most test files `import Mila;`, so every test depends on every module. `ninja -t query` on the build would show how much is each. 2026-11-07: noted, moved on. **Direction agreed the same day:** a module that is not a template, not on a per-token path, and has real bodies or includes a backend header gets an implementation unit in an `Implementation/` folder beside it; value types, accessor classes and templates stay in one `.ixx`; existing code moves when a change touches it substantially. First case: `Agent` and `ModelHandle` in the device-blind handle change, with one body edit's rebuild timed before and after; the convention goes into CLAUDE.md with that number, or is dropped if the saving is not there. **Measured at +127:** an edit to `Agent::baseModelRefusal` rebuilt 263 steps in 268 s in the interface and 19 in 20 s in `Implementation/Agent.cpp`; the convention is in CLAUDE.md. What remains here is the other cause. Separately, tests importing only what they use: white-box tests yes, contract tests and apps stay on `import Mila;`, to be measured after the file-name pass.

`Lib/Src/Dnn/Compute/Registry/DeviceRegistryHelpers.ixx`, `Devices/Device.ixx`; `Lib/Tests` (`import Mila;`) @ 0.21.0-dev+125

## A saved-state test loads Qwen 3.8 27B on a card too small for it and fails instead of skipping

`qwen` · `ci`

Found 2026-12-20 running the Qwen tests on the 4070 alone: the load is refused, WeightsExceedDevice, 14.6 GB at context 8192 against 11.6 GB free, and the test fails on the exception. It loads on `Device::Cuda( 0 )` whatever that card is, so it passes only where CUDA 0 is the 16 GB card.

`Lib/Tests/Dnn/Models/SavedState.Cuda.cpp` (`PausedReplyModelCudaTests.Qwen38_27B_Fp4`) @ 0.21.0-dev+208

## Two developer tools do not compile on Linux

`build`

Found 2026-12-24 in WSL with Clang 22: the measurement headers hold `import` declarations and are included after other declarations, which Clang refuses. The library, its tests and the apps are not affected. Older than Qwen 4's Metal work.

`Lib/Tools/Drafting`, `Lib/Tools/ContextProfile`, `Lib/Tools/Measurement/*.h` @ 0.21.0-dev+221

## Gemma's and Qwen 3.8's context profiles are of replies no user gets

`models` · `measured`

Found 2026-12-25: the recall and tools arms wrote every reply one token at a time on the bare network, so with no draft model. Qwen 4's are written by the loaded model since; the other families' are not, though Gemma 4 decodes with Google's drafter where a package carries one. Likely fix: the same path for each, which needs the draft model's file for a configuration and a run beside the old figures.

`Lib/Tools/ContextProfile/ContextProfile.ixx` (`openForReplies`), `Lib/Tools/Measurement/ModelReplies.h` @ 0.21.0-dev+223

## The exporter cannot write a model trained to fewer than 512 tokens

`distribution` · `qwen`

Found 2026-12-24 with the tiny Qwen 4 network, trained to 64: every export plans a context of 512 and is refused. Its packed test files are written by `Converters/Qwen4/tiny_packed_files.py` instead, whose bytes equal those of an exporter built with 64. Likely fix: the smaller of 512 and the model's own length.

`Lib/Tools/ExportArtifact/ExportArtifact.ixx` (`kExportContextLength`) @ 0.21.0-dev+221

## One of the agent tasks has two fair answers, and only one passes

`ci` · `measured`

Found 2026-12-25 from Codex's failures on Qwen 4: the person who has to be traced is listed under two accounts with a joining date each and no leaving date, and the header says a row is one account "they have belonged to". The task wants the later account. Codex stops to say both may be current, in both runs on `+221`, once on `+224` and in 4 of 8 repeats there. Likely fix: a leaving date on the first account, or a line saying a user is in one account at a time. Passes and failures of this task from before the change are then not comparable with those after it.

`Lib/Tools/Evaluation/hermes_tasks/t13_log_trace/task.py` @ 0.21.0-dev+224

## Packaging hashes a model at about 100 MB/s

`distribution` · `perf` · `mila-src` · `measured`

Found 2026-12-21 packaging Qwen 4 35B-A3B Q4_0: 42 GB of files took 441 s and 451 s in two runs, nearly all of it SHA-256. A disk-bound hash on this drive should run several times faster; not yet known whether the hash is single-threaded, reads in small blocks, or reads each file twice.

Checked 2026-12-26: `ModelPackage.ixx:29` hashes one file at a time on one thread with 4 MiB reads, and `Sha256.ixx` copies byte by byte into a 64-byte block and uses none of the processor's SHA instructions.

**Installing hashes every file again.** `buildPackage` hashes to derive the manifest's digests and `install` hashes to verify adoption: about 50 s of the 60 s Llama 3B migration, about 2 minutes on the 8B. Neither check is wrong alone, so that half is a combined verb. `publish_model.py` does the same for its own reason.

`Lib/Tools/ExportArtifact` (`--package`) @ 0.21.0-dev+208

## Chat's console output has two rough edges: a log line can land inside the answer, and a thought is drawn without its styles

`apps`

Found 2026-12-23 with Qwen 4 in `mila-chat`, on Windows and Linux: the first reply holding a character such as a long dash logs the tokenizer's non-ASCII warning inside a streamed sentence ("above the reorder13:39:40.853 [WARN ] Non-ASCII text ..."). The sink steps around the spinner and not around a streaming reply. That warning is gone since 0.21.0-dev+230, with the defect it told of; any other warning logged during a reply would still land inside it.

**`printThinking` takes the plain-text path.** The answer paints style spans and the reasoning does not, so a heading or bold label inside a thought renders unstyled (`Chat.Renderer.ixx:264`).

`Apps/Chat/Src/main.cpp` (`SpinnerAwareConsoleSink`), `Apps/Chat/Src/Chat.Renderer.ixx` @ 0.21.0-dev+215

## Gemma's misplaced thought markers are fed back to it within a turn

`gemma` · `agents` · `mila-src` · `measured`

After a round with calls, the next round's prompt continues the tokens the model wrote, which keeps the prefix in the cache, so an empty thought opened after a closed one stays in what it reads; Google's template would render the turn without it. At one recorded state (HuggingFace at FP32 on Mila's Q4_0 package of the 12B, 2026-12-26), the chance of another `<channel|>` with no thought open was 77% with the stray markers in the prompt and 6% with them removed; `<|channel>`, the marker of the loop in `RepetitionGuard.Journal.md`, was 5% and 6%, so this did not cause that loop. How often it happens, and what it costs a person, are not measured. Rendering the turn afresh would lose the cached prefix from the first difference on. Google's [prompt formatting page](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4) says thoughts must not be removed between the calls of one turn, which Mila keeps to; it says nothing of empty or misplaced ones.

`Lib/Src/Agents/Implementation/Agent.cpp` (`continued_`, set where `closesItsCalls` holds) @ 0.21.0-dev+225

## A token loader in evaluation mode cannot be read a second time

`training` · `mila-src`

Read from the code, not run. Outside training the producer thread ends once it has made the epoch's last batch, and nothing starts it again. `reset()` then clears both buffers, notifies a thread that has gone and waits, so it throws "Failed to reset: timeout waiting for first batch" after the whole timeout. A second pass over a validation set is the ordinary case; no sample makes one, since Bard reads only its training set through this loader.

Beside it, in both modes, `reset()` can meet the producer part way through a batch: the producer fills the buffer outside the mutex, then marks it ready and writes its own next position over the one `reset()` set, so the first batch after a reset can be the old epoch's.

`Lib/Src/Data/Loaders/TokenSequenceLoader.ixx` (`reset`, `producerThreadFunc`) @ ad5bce89

## The first reply after a load waits about 90 ms more than the next

`gemma` · `perf` · `mila-src` · `measured`

Gemma 4 12B Q4_0 on the RTX 5060 Ti, 2,048 tokens, 2026-12-27: 726 ms to the first token of the first reply, 637 to 639 ms in the next three. The host memory for the saved rings is allocated, and pinned, in the first save, which comes before the wait for the first token; how much of the 90 ms that is was not measured apart from other first-use costs. Allocating it in the load would move it there.

`Lib/Src/Dnn/Models/Gemma/GemmaModel.ixx` (`savePosition`) @ 0.21.0-dev+231

## A saved cache cannot go back into a fresh load of the same model

`mila-src` · `agents` · `perf` · `measured`

`restoreState` takes a state only on the loaded model that saved it, so when a model is released and loaded again, or an application is restarted, the whole conversation is read again: 18 to 36 s for 65,000 tokens on the RTX 5060 Ti, and 81 s for Qwen 4 on the RTX 4070 (2026-12-28, `Specifications/Deployment/Deployment.md` 2.2). The saved rows would hold for another load of the same weights at the same cache format. What else has to match, such as the context length and Gemma's sliding ring, and whether a state is kept only in memory or on the drive too, is to be designed.

`Lib/Src/Dnn/Core/Models/LanguageModel.ixx:267` (`restoreState`), `Lib/Src/Dnn/Core/Models/ModelState.ixx` @ 0.21.0-dev+235
