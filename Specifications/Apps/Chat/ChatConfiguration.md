# Chat Configuration

Layered resolution of defaults and overrides for Chat.

*Status: built. Sections 1 and 2 describe Chat before it, and section 10's phases are done. Where a section was later replaced it
says so at its head.*

---

## 1. Overview

Chat reads a single session JSON file, or nothing. There is no merge: a user who wants one
setting changed writes a whole file and silently inherits whatever the compiled defaults
happen to be. When no file is found, the defaults that take over are not a working
configuration.

Four defects measured on 2026-08-14 all trace to this design rather than to any one value:

- Started outside its own directory in a container, Chat found no config, `context_length`
  defaulted to zero, the load failed, and the process ended in `terminate called without an
  active exception`.
- With defaults in force, Gemma opened at **512** context while effort level 3 budgets **~512
  tokens** of reasoning. Every round ended on `length` with no stop token, on a card reporting
  9.86 of 11.99 GB used — there was room, and nothing asked for it.
- The shipped `session.json` pointed at `assistant.json`, which carries a `get_weather` tool,
  so a 3B answered "why is the sky blue" with a refusal and a function name. The *development*
  config, `session-dev.json`, pointed at the tools-free prompt. The roles were inverted.
- A model installed into a fresh store is not the model Chat opens with, so the two-command
  evaluation path does not reach an answer.

This specification replaces the single-file read with layered resolution, splits family facts
from model facts and moves the model half out of the application entirely, makes the default
context a measurement of the user's card rather than a constant, gives the system prompts a
resolution rule that does not depend on the working directory, and gives Chat a command line —
including a one-shot `-p` and an exit-code contract, so that answering a question is something
a script can do and check.

---

## 2. Root Cause of the Container Failures

`Apps/Chat/Src/main.cpp:112` resolves the default config next to the executable when
it is not present relative to the working directory. Its comment states the intent: this
"makes the default model independent of the process working directory."

```cpp
static std::filesystem::path executable_directory()
{
#ifdef _WIN32
    ... GetModuleFileNameW ...
#endif
    return std::filesystem::current_path();
}
```

**On Linux the fallback is a no-op**, because `executable_directory()` *is* `current_path()`.
The guarantee holds on Windows and silently does not hold anywhere else — which is every
container, and every Linux consumer.

This is the reason `Docker/Dockerfile.runtime` documents its `WORKDIR` as "a correctness
requirement, not tidiness", and the reason `Lib/Tools/Cli` changes directory before running
Chat. Both are workarounds for one missing platform implementation.

**Fix:** implement `executable_directory()` on Linux via `/proc/self/exe`. `main.cpp` is a
plain source file, not a module unit, so the existing `#ifdef` is appropriate there. The
WORKDIR requirement and the CLI's `chdir` both become unnecessary once it lands.

---

## 3. Resolution Order

Each layer overrides the previous **key by key**, never file by file.

| Layer | Source | Purpose |
|---|---|---|
| 1 | Chat's defaults (compiled) | what holds for every model; the family table was removed (section 5) |
| 2 | Model manifest (`ModelRecord`) | what this checkpoint recommends |
| 3 | User config | how this person likes Chat |
| 4 | Local config (found) | this checkout, or this image |
| 5 | Remembered choice | the model last chosen from inside a session |
| 6 | Command line: flags, and a file named with `--settings` | this run |
| 7 | Session override: `/context`, `/set` | the most recent thing the user said |

Layer 5 covers one key, `model`, and it was the layer this specification originally failed to
write down — it existed in the code, outranked every file, and appeared in no table. Naming it
is most of the fix. It holds what `/model` or `/install` last loaded, because choosing a model
inside a session is an explicit act that should survive it, and a fresh store has nothing to
remember.

Four rules carry the design:

**Layer 1 alone must be a working configuration.** A run with no files present anywhere must
produce a Chat that can answer. That is what fails today.

**Merge, never replace.** Setting one key inherits every other.

**The device is not a layer.** What fits the card is a *value* a key can take — `"auto"` — not
a silent override that outranks what the user asked for. It resolves after the merge, in §6.
A user who writes `8192` gets 8192 and a warning if it will not fit; a user who writes nothing
gets `"auto"` from layer 1 and gets the card measured.

**Overriding is not setting.** Layer 6 applies to one run and writes nothing back: `--model X`
loads X and leaves the remembered choice alone, so the next run without the flag opens on what
it opened on before. Only an in-session `/model` or `/install` writes layer 5.

**Layer 7 outranks the command line and is never persisted, and those two facts depend on each
other.** It wins because it is the most recent thing the user said — a `/context 8192` typed after
launching with `--context-length auto` cannot lose to the flag. It writes nothing back for the same
reason layer 6 does not, but the stakes are higher: a layer that outranks a file the user authored
must not also survive the process that heard it, or an experiment silently becomes a preference the
user then has to hunt for. `/model` is the deliberate exception and writes layer 5, because choosing
a model is not an experiment. Only `model` earns that; a context or a temperature does not.

**A file named on the command line is part of layer 6, not layer 4.** Layer 4 is the config
that is *found* — this checkout's, or this image's. A file named with `--settings` was chosen
for this run exactly as a flag was, so it carries the same rank and outranks the remembered
choice: pointing at a file that names a model and being handed a different one made the file
mean different things depending on invisible state. It writes nothing back either. That is the
whole rule — explicitness of the invocation decides — and it keeps the order above linear
rather than making layer 5 float.

Environment variables are deliberately **not** a layer. `MILA_CACHE_DIR`, `MILA_APP_DIR` and
`MILA_PORT` remain — they are deployment plumbing (where the store lives, which port to bind),
not chat settings. A container that needs a different model passes `--model`.

---

## 4. Implementation

`nlohmann::json` implements RFC 7386 and is already a dependency:

```cpp
json config = familyInvariants( family );
config.merge_patch( modelRecommendations( record ) );
config.merge_patch( userConfig() );
config.merge_patch( localConfig() );
config.merge_patch( rememberedChoice() );
config.merge_patch( flagOverrides( argc, argv ) );

resolveAutomaticValues( config, record, device );   // section 6
```

Recording which layer last wrote each key, alongside the merge, is what makes §7 free.
`resolveAutomaticValues` records itself the same way, so an origin column can say `auto`
rather than leaving a derived number looking like something a file asked for.

**Validation happens once, after the merge and resolution, before anything is constructed.** A
`context_length` of zero is rejected there with the key named. Nothing reachable from a
configuration file may reach `std::terminate`.

---

## 5. Family Invariants versus Model Recommendations

**Superseded at `0.21.0-dev+108`: Chat has no family table.** The table shipped as
`Chat.FamilyTraits.ixx` and is deleted (`Archived/Agents/SessionInventory.md`): a reasoning channel is the
manifest's `thinking`, the highest context is the weights' trained maximum, which the planner caps an
automatic context at and refuses a fixed one past, and the context a fixed-context session opens at
with nothing configured is one Chat constant, 4096, for every model. Gemma's value had been **raised
from 512 to 4096 on 2026-08-17**: a context that WORKS, where 512 was the old middle effort level's
reasoning budget exactly. The argument below is the record of why the value was wrong in the first place.

The code this section was written against filed a deployment judgement under architecture.
`defaultContextFor` returned 512 for Gemma, and its own comment admitted the reason:

> "A deployment decision rather than a model property: Gemma 4 12B is conservative because its
> KV cache is the primary VRAM lever on a 12 GB card, not because the architecture cannot go
> further."

A published Gemma 4 4B would inherit 512 absurdly; a 27B would inherit it dangerously. The
value is a fact about one checkpoint against one card, wearing a family label. It does not move
down to the model layer either — §6 deletes it, because the card it was a fact about is not
necessarily the card the model is running on.

**Family — compiled into Chat.** True of every checkpoint of that architecture, and not the
publisher's to change:

- `thinking_capable` — the architecture has a reasoning channel
- `streaming_capable`
- `max_context` — the ceiling the architecture can address. Every instruct family uses RoPE and
  extrapolates, so these are memory questions the footprint pre-flight answers; a learned position
  table would be a hard ceiling, but no family Chat runs has one
- template and tokenizer traits

These are properties of the code that implements the architecture, so they belong beside it.
They were scattered across four switch statements in one file, two of them 245 lines apart, so
"Gemma is `thinking_capable`" and "Gemma defaults to 512 context" had nothing reconciling them.
One table per family puts the contradiction where it cannot be missed — which is how the 512
was caught.

**Model — carried in the manifest.** `ModelRecord` already carries checkpoint facts
(`instruct`, `weight_quantization`, `architecture`, `base_model`, `minimum_mila_version`). It
gains recommendation:

```
default_context_length          what to open at when the user asks for nothing
maximum_context_length          what this checkpoint was trained to, which bounds "auto"
sampling                        the publisher's settings, each with the configuration it applies to
                                (optional, when the model's publisher states them)
```

**Sampling comes from the base model's publisher, and follows how the model is configured**
(2026-10-05 and 2026-10-17). A publisher recommends one setting or several, keyed by how the model is run.
Read 2026-10-17:

| Model | Configuration | temperature | top_p | top_k | min_p | presence_penalty | Source |
|---|---|---|---|---|---|---|---|
| Qwen 3.8 27B | thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | card, Best Practices |
| Qwen 3.8 27B | not thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | card, Best Practices |
| Qwen 4 35B-A3B | thinking; not thinking | 1.0; 0.7 | 0.95; 0.80 | 20 | -- | --; 1.5 | card, read 2026-12-19: Qwen 3.8's settings |
| Gemma 4, every size | any | 1.0 | 0.95 | 64 | -- | -- | card ("across all use cases") |
| Llama 3.1 / 3.2 Instruct | any | 0.6 | 0.9 | -- | -- | -- | `generation_config.json`; the card states none |

So `generation_config.json` is not the whole source: it holds one setting, and Qwen 3.8's is the thinking
one. A card is prose, so the exporter cannot read it: each model's `ModelCards/<name>/sampling.json`
transcribes the card's settings, or `generation_config.json`'s where the card says nothing, and names which it
read; `ExportArtifact --package --sampling` writes them into the manifest (`ModelDistribution.md`, Sampling).
Each setting names only the knobs its publisher states, and carries the configuration it applies to --
thinking on or off is the only axis any card keys on today; Qwen's reasoning effort is not one, since its
card gives one setting for thinking at every effort. Qwen's `min_p` 0.0 is not transcribed: the sampler has no
`min_p`, and 0.0 is what turns it off.

An application opens a session at the setting that matches the session's configuration and moves with it
when the configuration changes (`/thinking` in Chat; per request in the inference server, from the thinking
the request asks for), below the user's own layers -- `/set`, the session file, a request's own fields --
which still override. **Built 2026-10-17.** Chat keeps the user's knobs apart from the model's and resolves
them at every reply (`sessionSampling`), so `/thinking` moves the model's half and leaves the user's;
`/set <key> model` hands a knob back. The binding's `generate()` takes each knob and `thinking` as optional,
resolving what is left out against the record, and `mila.recommended_sampling(name, thinking)` answers the
same question for a caller; the inference server passes the request's knobs and its `enable_thinking`, and
owns no number of its own. A knob the sampler lacks is built, not dropped: Qwen's non-thinking setting needs a
presence penalty, a penalty over the tokens a reply has already produced, which is state across decode
steps and is designed in `TokenSampling.md` before it is built.

The two context fields are different questions and only one of them is a ceiling. A checkpoint
trained to 8192 does not become a 128K model because the family's rotary embedding admits one,
and `"auto"` must not walk past the training length just because the card has room — so §6
clamps to `maximum_context_length`, while `default_context_length` is only what a user gets
before they express a preference.

**Publishing a model must not require editing a switch statement in an application.** The
model knows its own size; it carries its own recommendation. Absent fields fall back to the
family layer, so existing published models keep working and can be republished later.

MIS and the Python binding read the same record, so the recommendation is shared rather than
duplicated per application. Their own sampling constants -- Chat's 0.8 / 40, the server's compiled 0.6 / 40 /
0.9 and the Gemma setting its `.env` ships for every model -- are removed, not kept as a fallback. The family
layer for sampling is the library's (`Distribution.FamilySampling`), never Chat's, because all
three consumers fall back to it; the manifest's settings replace it whole, never knob by knob.

---

## 6. `context_length: "auto"`

**Moved into the library at `0.21.0-dev+6` (`Deployment.md` Phase 3).** What `"auto"` resolves to, described
below, is now decided by the library's deployment planner, unchanged: Chat sends a `Deployment::Request` --
the context automatic below the family ceiling, or fixed -- and reports the plan the load ran or the refusal
it got. G2 reproduced every choice Chat made before the move. MIS and the Python binding reach the same
planner in Phase 4, and the devices Chat may use join it in Phase 5 (`LayerSplit.md` section 8). One behaviour
changed (decided 2026-09-16, `Deployment.md` 12.2): an explicit `context_length` that will not fit is
refused, naming what it needs and what is free, where it used to be attempted with a warning. The rest of
this section is how the rule was reached, and stays as its record.

Neither a family nor a model default knows the user's card. Gemma 4 12B FP4 at 8192 measured
**11.07 of 11.99 GB** on an RTX 4070 — at the edge. The same model on 24 GB could take far
more; on 8 GB it fits nothing. No constant compiled into an application can be right for all
three, which is why the 512 in §5 exists at all: it is a constant chosen to be wrong safely.

**`context_length` therefore takes a positive integer or the string `"auto"`, and layer 1
supplies `"auto"`.** That is what makes rule one of §3 achievable — a run with no files present
anywhere opens at the largest context the card in the machine can hold, rather than at a number
guessed years earlier on different hardware.

**`kv_cache` takes `auto`, `bf16` or `fp8`, and unset is `auto`** (2026-12-23): the library chooses the cache for each model as
it loads (`Deployment.md` 12.11), which also asks for a context of 65,536 or more before the rule below. `/context` names the
cache the model runs with, marked `(auto)` where it was chosen. A `/context` change chooses again at the new length.

**`draft_model` takes `auto` or `off`, and unset is `auto`** (2026-12-23): a draft model the package carries is used where it
costs neither context nor prefill chunk (`Deployment.md` 2.1). `/context` says when one is in use.

### What auto resolves to

The largest context whose whole predicted footprint fits the device's **free memory**, bounded
above by `min( family max_context, model maximum_context_length )`.

**Nothing is held back, since 2026-09-15.** The prediction counts everything Mila allocates,
including the driver's rounding of each allocation, and reports a chunk chosen against that same
free memory (MemoryFootprint.md section 11). The 10%-or-512 MB margin this used to leave stood in
for scratch, rounding and the Windows display-card budget cut without knowing which applied, so a
headless card paid for all three.

**The scan runs with nothing resident.** A prediction taken while a model is loaded measures a card
that still holds it, so a model switch and `/context auto` release first; `/context` reports the
scan the last load ran rather than taking a new one.

`predictFootprint` reads the artifact header and allocates nothing on the device. Measured
2026-08-15: the `/models` listing's ten predictions cost about 25 ms in total, a few milliseconds
each, so probing is cheap enough to run at every startup — which matters, because the answer
legitimately changes between runs as other processes take and release memory.

**Search must not be by bisection.** Bisection assumes the footprint rises with context, and
Gemma's does not. Measured on `gemma-4-12b-it-fp4`, RTX 4070, 11.99 GB:

| context | 4096 | 6144 | 8192 | 10240 | 12288 | 16384 | 20480 | 32768 | 65536 | 131072 |
|---|---|---|---|---|---|---|---|---|---|---|
| GB | 9.35 | 9.54 | 9.73 | 9.92 | **9.37** | 9.52 | 9.62 | 9.93 | 10.35 | 11.68 |

The curve rises at 0.095 GB per 1024 tokens to a local peak at 10240, **drops 0.55 GB at 12288**,
then resumes at roughly a quarter of that slope. The shape is consistent with prefill chunking
capping the activation and scratch buffers once the sequence passes a threshold, after which only
the KV cache grows — and Gemma's is mostly sliding-window, so only the eight global layers of 48
grow with context. A bisection against a budget between 9.4 and 9.9 GB lands wherever it happens to
probe: the true answer is past the drop, and half the search space says it is not.

Scan the 1024-token grid instead and take the largest fitting point. At a few milliseconds a probe,
128 points cost well under a second, and the scan is correct on any curve rather than on a monotonic
one.

### What auto resolves to on a 12 GB card

*Superseded 2026-09-15 by MemoryFootprint.md section 11: the scan budgets against the device's free
memory with nothing resident, and holds nothing back, because the prediction now counts the driver's
rounding of every allocation. The margin below is what it replaced.*

Leaving the greater of 10% or 512 MB free gives a 10.79 GB budget on the card above. Against the
measured curve, `gemma-4-12b-it-fp4` fits between 65536 and 131072 — where the compiled default is
**512**, which is the truncation defect this specification opens with. `Llama-3.1-8B-Instruct-fp4`,
which has no sliding window and grows at 0.22 GB per 1024, lands between 4096 and 8192.

### Fitting in memory is not the same as running well

Measured 2026-08-15, with auto bounded on memory alone: `gemma-4-12b-it-fp4` resolved to **95232**,
loaded, and answered. It was still the wrong number, and the reason was not memory.

*Superseded 2026-09-15: the fixed activation budget described here is gone. A transformer now takes
the largest rung whose WHOLE predicted footprint fits the device's free memory (MemoryFootprint.md
section 11), so the chunk still walks down as context grows -- the KV cache leaves less room -- but
against measured memory rather than a constant. The measurements below stand as what the budget did.*

`GemmaTransformer::resolvePrefillChunkSize` (`Gemma.ixx:1023`) picks a prefill chunk from the rungs
1024 / 512 / 256 / 128 / 64 rows, against an activation budget of 1536 MB **minus the global KV
term, which grows with context**. So the effective budget shrinks as context grows, and the chunk
walks down the rungs. With the measured row cost of 662464 bytes:

| prefill chunk | needs global KV under | which holds to about |
|---|---|---|
| 1024 rows | 858 MB | 54K context |
| 512 rows | 1197 MB | 76K |
| 64 rows | 1494 MB | 95K |

Past 95232 not even the 64-row floor fits and the transformer warns that it "cannot prefill
efficiently". **Auto picked 95232 — the last context before that warning, where prefill runs at the
64-row floor, sixteen times smaller than the 1024-row chunk.** The independently recorded live
usable ceiling of 49-56K is not a disagreement with the predictor after all: it is the chunk-1024
boundary in the table above, measured from the other direction.

The memory budget is therefore necessary and not sufficient. Auto takes the largest context that
still prefills at a full chunk, which on this card is roughly 54K rather than 95K.

**The capability that unblocked it was a visibility change, not a new one.** Both families already
resolved the chunk inside `getRequiredMemory` — on the way to sizing the very activation workspaces
it reports — and then discarded it (`Gemma.ixx:386`, `Llama.ixx:365`). Nothing new is computed.
`getDeploymentFootprint` returns what one graph construction already knew: the memory answer beside
a `PrefillChunking` carrying the chunk this context would use, the largest rung the context permits,
and whether the budget forced the difference.

**The same shape covers both families, and since 2026-09-15 the same rule.** Gemma's budget shrank as
the global KV term grew against a fixed activation cap; Llama's per-row scratch carried a
`2 * context_length` term against the same cap; both are now the one rule in MemoryFootprint.md
section 11. Either way a longer context buys a smaller chunk, so the overshoot was never a Gemma
defect. Measured 2026-08-15 on an RTX 4070, 11.99 GB, before and
after the bound:

| model | auto, memory only | auto, chunk-bounded | chunk at the old number |
|---|---|---|---|
| `gemma-4-12b-it-fp4` | 95232 | **56320** | 64 of 1024 rows |
| `Llama-3.2-3B-Instruct-fp4` | 43008 | **31744** | 256 of 512 rows |

Both resolutions are device-independent arithmetic over the checkpoint geometry, which is what makes
them testable without a particular card — the two footprint tests assert the rungs directly.

**56320 is an independent confirmation, not just a smaller number.** The live usable ceiling for this
model was separately recorded at 49–56K from generation runs, arrived at by measuring where the
experience degraded rather than by predicting anything. The predictor now lands inside that range
from the other direction.

**What the bound buys, measured 2026-08-15** — the rung table's payoff is documented in
Gemma4InferenceReview.md section 6.4; this is what it is worth at the two contexts auto chooses
between. Same 6000-word prompt, `gemma-4-12b-it-fp4`, RTX 4070:

| context | prefill chunk | prefill |
|---|---|---|
| 56320 | 1024 rows | 2446 ms |
| 95232 | 64 rows | 9046 ms |

**3.7x on prefill, with decode unchanged at 47.1 tok/s.** Isolated rather than inferred: pinning
`kGemmaPrefillChunkOverride` to 64 with the context held at 56320 reproduces the full 9005 ms, so
the effect is the chunk and nothing measurable belongs to the context length. That is the number
justifying a bound that gives up 38912 tokens of context the card could have held.

**The scan does not stop at the first memory fit.** It keeps that fit as a floor under the answer and
continues down for the largest context whose chunk is also unconstrained, preferring the latter when
one exists. When every fitting context is chunk-constrained the memory answer stands: a reduced chunk
costs prefill throughput, where falling back to the family floor costs the length of the conversation.

Auto's answers get smaller as a result, so the provenance line says which constraint bound them:

```
Context 56320 (auto, 11.99 GB device, held to a full 1024-row prefill chunk)
```

### When auto cannot answer

*Superseded at `0.21.0-dev+6`: there is no fallback. When nothing fits -- the weights alone exceed the
card, or no context at or above the floor fits -- or the device reports no memory, the planner refuses and
Chat does not load, saying what the model needs and what is free (`Deployment.md` sections 6 and 12.2).
Loading the family default anyway was what turned a model too large for the card into a failed allocation.*

Derivation fails honestly rather than silently: no CUDA device, a family with no footprint entry
point, an unreadable artifact. Auto then falls back to `default_context_length`, and to the
family floor if the manifest carries none.

**Auto reports what it resolved to, and why, on the startup line that already prints** — not
behind a diagnostic flag. A derived number with no provenance is the same complaint this
specification opens with about 512; the answer is to put the provenance where every user
already looks rather than where a user must know to ask:

```
Context 8192 (auto, 12.0 GB device)
Context 4096 (auto -> model default, no CUDA device)
```

The same pair of facts appears in the `--output-format json` payload (§9), which covers the
scripted case. Nothing else is needed: those are the two places a resolved context is read.

### The predictor must be able to say why it has no answer

`/models` reported `--` for `gemma-4-12b-it-fp4` on 2026-08-14 — "a load that would work but goes
unmeasured", per the legend at `Chat.ModelCatalog.ixx:727`. **That symptom no longer reproduces:**
measured 2026-08-15 at 512, 4096 and 8192 context, the row reports 8.32, 9.35 and 9.73 GB. No commit
in between touched `Chat.Footprint.ixx` or `GemmaModel.ixx`, so what changed was the input rather
than the code — and `GemmaModel::getRequiredMemory` throws on a zero context length
(`GemmaModel.ixx:201`, and `LlamaModel.ixx:196` alongside it), which the bare `catch` turned into a
dash. That is the same zero-context state §2 blames for the container failure, and phase 4's layer 1
removed it.

Two things the episode leaves behind, and they are what this phase does:

The reason was **discarded**, so a symptom whose cause was already documented in §2 was diagnosed as
a second, separate defect. `predictFootprint` now returns the reason alongside the footprint. The
contract at `Chat.Footprint.ixx:174` — "a pre-flight must never be the thing that stops a model from
being tried, so a failure here is silence rather than a throw" — is correct for the pre-flight and
wrong for auto, which must know why it got nothing in order to report the chain above. The silence
stays for the caller that wants it.

The Gemma branch had **no precision guard** where Llama's has one, so an FP32 deployment was answered
by the BF16 instantiation: a wrong number rather than a declined question. Nothing exercises that
path today, since every installed Gemma is BF16-activation, which is why it went unseen.

The contract at `Chat.Footprint.ixx:174` — "a pre-flight must never be the thing that stops a
model from being tried, so a failure here is silence rather than a throw" — is correct for the
pre-flight and wrong for auto, which must know why it got nothing in order to report the chain
above. The entry point gains a failure reason; the existing silent behaviour stays for the
caller that wants it.

### Setting it from inside the session: `/context`

**Landed 2026-08-17.** Measuring a context the user cannot then ask for is advice with nowhere to
go: the suggestion used to read "set `context_length` in the chat config", which meant leaving the
session, editing a file and restarting, immediately after the number had been measured for them.
`/context` closes that, in three forms:

| Form | Effect |
|---|---|
| `/context` | reports the value, the layer that set it, the session's floor, and what auto measures **now** |
| `/context <n>` | rebuilds at exactly *n* |
| `/context auto` | rebuilds at the largest context that fits, by the same scan §6 describes |

Five decisions, each following from something already settled here.

**It rebuilds the model, and the conversation survives.** Context sizes the KV cache and the
activation workspaces at build time and there is no in-place resize, so this is `switchModel`'s
release-then-load path with the same weights. It differs from `/model` in the way the user notices:
`/model` clears history because the tokenizer and the template change, and neither changes here, so
the transcript stays and re-prefills on the next turn.

**What could never load is refused with the model still resident.** `/context <n>` and `/model` first
ask `Agent::check`, which knows the trained maximum, then plan against the whole card, since free memory
read with the model resident describes a card that still holds it. A request that passes can still fail
on what else holds the card's memory, and only then is nothing left loaded.

**The number is passed through exactly.** Rounding a requested 8000 up to the 1024 grid the scan
reports on would be the silent device override §3 rules out. A user who writes 8192 gets 8192.

**Below a floor it is refused, and the floor is derived rather than compiled.** The minimum is the
rendered transcript, plus the reasoning budget when thinking is on, plus room to answer — every part
a fact the session already holds. A compiled 512 or 1024 would be a figure the user has to take on
faith and would be wrong in both directions: too small for a long thinking turn, too large for
a short context on a card with no room for more. The reasoning budget is one figure, 512 tokens, for
every effort level, and no measurement set it. The refusal shows the arithmetic, so it is arguable rather than
an assertion. **The chassis imposes no minimum of its own and should not** — `ModelConfig` and
`LanguageModelConfig` reject only zero, and the window and score-width calculations already clamp to
`min(context, …)`, so a short context degrades rather than breaking. A floor in `Lib/Src` would be
an arbitrary number forbidding legitimate synthetic test configurations.

**Sampling rides the same layer but not the same machinery.** `/set temperature|top_k|top_p|presence_penalty` is layer
7 as well, and needs no rebuild — those reach the sampler per generate call. Bundling them into
`/context`'s reload path would have made the cheap thing pay for the expensive one.

### The command surface these settled into

**Reworked 2026-08-17.** Model management is one noun with a closed set of verbs, and everything else
is a verb of its own:

```
/model                       the loaded model
/model <name>                that model, installed or only published
/model list [--online]
/model load <name> [quant]
/model install <name>
/model remove <name>
/thinking [on|off]           /context [<n>|auto]     /set <key> <value>     /effort [level]
```

Three decisions in that, each of which replaced something worse:

**A bare argument is a name, not a verb, and it REPORTS.** `/model <name>` used to load. Loading takes
seconds, releases the resident weights and clears the conversation, so it is now spelled out — a
half-remembered name costs a lookup instead of a multi-gigabyte reload. It also makes the noun form
consistent: `/model` and `/model <name>` are one verb on two objects, exactly as `/context` and
`/effort` already behave. The cost is that `list`, `load`, `install` and `remove` are reserved, so a
model with one of those names is unreachable; repository names make that implausible.

**`/models`, `/install` and `/rm` are gone rather than aliased.** An alias becomes the spelling people
actually use, leaving the canonical form untested. `/models` in particular was one character from
`/model` and treated any argument as a hub *owner*, so `/models <model-name>` silently listed a
publisher that does not exist.

**`thinking` left the load verb.** It was an argument to `/model <name>`, which needed a no-reload fast
path so a boolean would not cost a weight reload. Once loading became explicit, `/model load <name>
thinking` would have been a load that deliberately does not load.

### Names resolve against one space, and case-folding is a correctness fix

A hub repository name *is* the store name, so there is one name space with four populations: installed
only, published only, both, neither. `load`, `remove` and `install` each scope to exactly one — `load`
never consults a hub, because a load must not become a multi-gigabyte transfer. Only `/model <name>`
spans both, store first so an installed model answers offline.

`ModelStore::locate` resolves through `recordPath`, **a filesystem path**, so name matching inherited
the filesystem's case rules: insensitive on Windows, sensitive on Linux. The same command therefore
worked on a dev box and failed in the container, and the published names mix conventions
(`gemma-4-12b-it-fp4` beside `Llama-3.1-8B-Instruct-fp4`). `resolveStoredName` folds an exact miss to a
single case-insensitive match and reports the store's own spelling; two records differing only by case
resolve to nothing, because guessing would pick differently on the two platforms.

---

## 7. File Layout

**The session files shrink; they do not collapse.** `session.json`, `session-dev.json`,
`session-llama-3b-fp4.json` and `session-llama-8b-fp4.json` were near-identical because each one
had to be complete — there was no merge, so every file repeated every key. Merge removed that
duplication at the source: once layers 1 and 2 supply everything, a per-model file is the two or
three keys that actually differ, and `--settings` (§9) selects one.

They shrank to nothing, and **the install ships no configuration at all**. Every value they carried
is now a compiled default or a measurement; the per-model files were development conveniences that
`--model` and `--context-length` express on the command line, and a user who wants one writes the
two keys that differ and passes `--settings`.

**Nothing may ship at layer 4.** A `chat.json` beside the executable naming the default prompt was
tried and reverted, on a measurement: layer 4 outranks layer 3, so an install file naming a key
leaves the user unable to set that key in their own config at all. Any default the product wants to
express belongs in layer 1, where every layer above can override it. Layer 4 remains for what it is
named for — a deployment dropping a file into an image or a checkout — and the product is not a
deployment.

**One file name, two ranks.** The user's config (layer 3) and a local one (layer 4) are both
`chat.json`; where it sits is the whole difference between them. A name that encoded its own rank
would have to be renamed to move.

No profile mechanism is introduced. Named sections plus a `current` key plus a second selector
would be a second way to choose a configuration, solving a duplication problem that §3 has
already solved.

**Config root, beside the store root.** `resolveStoreRoot()` in
`Lib/Src/Distribution/Store/ModelStore.ixx:87` already resolves the cache per platform. A
`resolveConfigRoot()` mirrors its shape with configuration directories:

| Platform | Path |
|---|---|
| Windows | `%APPDATA%\Mila\Chat\chat.json` |
| Linux | `$XDG_CONFIG_HOME/mila/chat/chat.json`, else `~/.config/mila/chat/chat.json` |
| macOS | `~/Library/Application Support/Mila/Chat/chat.json` |

Chat's area of a Mila folder, as each Mila program keeps its own (`Apps/Assistant/AssistantInterface.md` 8). `%APPDATA%` and not `%LOCALAPPDATA%`: settings are small and
personal and should roam, while the store stays in Local because model blobs are large and
machine-specific. macOS has one place for both, the person's Mila folder. Until `0.21.0-dev+163`
the file was at the top of `%APPDATA%\Mila` and `~/.config/mila`, the Mac's included.

---

## 8. Prompt Files, and the End of `Data/`

`Apps/Chat/Data/` is a relic of Chat's first weeks and holds two unrelated kinds of
file: four `session*.json` configurations, which §3 through §7 replace outright, and four
`assistant*.json` system prompts, which are **content** and survive. Once the configurations
leave, `Data/` is a directory named after nothing.

### Prompts are content, but the reference to them is a setting

`system_prompt_path` is an ordinary merged key — a local config may set it and a flag may
override it. What is not ordinary is resolving the value, because the merge draws from files in
three different directories and a relative path means something different in each.

**A relative path resolves against the directory of the file that set the key.** Not the
working directory, and not the executable. This is the rule tsconfig, Cargo and every
include-path system settles on, and it is the only rule that survives the config root moving to
`%APPDATA%`: a user writing `prompts/mine.json` in their own `chat.json` means their own
directory, while a shipped local config naming a prompt beside itself means the install tree.
Recording the origin of each key (§4) is what makes this implementable — the resolver needs to
know which file a value came from, which the merge already knows.

Two cases sit outside that rule, both deliberately:

- **A bare name with no separator and no extension is a named prompt**, resolved through a
  search path: the config root's `prompts/` first, then the install's `Prompts/`. So
  `"system_prompt_path": "assistant"` is written once and works from a checkout, an install and
  a container alike, and a user shadows a shipped prompt by putting their own next to their
  config. This is what layer 1 supplies as the default persona: `"system_prompt_path":
  "assistant"`, compiled rather than shipped in a file, per §7.
- **`--system-prompt` on the command line resolves against the working directory**, because a
  user typed it there and tab-completed against it.

A named prompt that cannot be found is rejected by name at validation (§4), alongside
`context_length`. It is not silently replaced by a compiled-in default: a user who asked for a
persona and got a different one has no way to discover that from the transcript.

The one exception is the compiled default itself. When layer 1's `assistant` names a prompt this
install does not carry, the session opens with no system prompt rather than refusing: that is our
omission and not a request anybody made, and rule one of §3 — a run with no files anywhere still
answers — makes `Prompts/` a file like any other.

### The files, renamed for their roles

`main.cpp:293` today resolves prompts relative to the executable "where `Data/` is copied", and
the current names invert what they are. `assistant.json` is not the assistant — it is a
weather-tool demonstration, and it is what made a 3B refuse to explain the sky. Meanwhile
`assistant-chat.local.json` is the shipped default, wearing `.local`, which everywhere else in
this codebase and most others marks a file a user wrote and git ignores.

| Today | Becomes | Role |
|---|---|---|
| `Data/assistant-chat.local.json` | `Prompts/assistant.json` | the shipped default: a plain assistant, no tools |
| `Data/assistant.json` | `Prompts/tools-weather.json` | the tool-calling demonstration |
| `Data/assistant-tools.json` | `Prompts/tools.json` | full tool set |
| `Data/assistant-tools-one.json` | `Prompts/tools-single.json` | one-tool variant |
| `Data/session*.json` | (deleted) | every key they held is now a default or a measurement, §7 |
| (new, 2026-11-01) | `Prompts/files.json` | the file tools Mila::Agents provides, in the folder `folder` names |
| (new, 2026-11-01) | `Prompts/web.json` | reading a web page, which Mila::Agents provides, when `web` is true |

A prompt offers a tool Mila::Agents provides by naming it, `"tools": [ "read_file" ]`, and describes any other. A prompt naming
one with nothing to work through is refused, and so is a `folder` or `web` given to a prompt that offers no tool to use
it, each saying what to add; so neither can leave a person thinking a session can do what it cannot.

The default prompt is then the one whose name says default, and the name that reads like a user
override belongs to a user. `Data/` is removed rather than emptied.

This also finishes what §2 starts. After phase 1, Chat no longer needs the working directory to
find its configuration; after this section it no longer needs it to find its prompts either. The
runtime image's `WORKDIR` and the entrypoint's `cd` are both ordinary tidiness now, and were
relaxed with this phase. The CLI's launcher that changed directory is gone: the store tool,
`mila-store` since 2026-10-11, starts nothing (`Notebooks/MilaCommandLineReview.md` section 4).

---

## 9. Command-Line Flags

Chat accepted two flags before this work, `--config` and `--help`; every other setting was
reachable only by writing a file. This is not an extension of a flag set, it is the creation of
one, so the surface is decided whole rather than grown.

The harness is invoked directly: `mila-chat` is a command of its own and needs no front door.
Since 2026-10-11 no app has one — the store tool, `mila-store`, starts nothing
(`Notebooks/MilaCommandLineReview.md` section 4). That is also why the binary is named for what a
user types rather than for its build target.

| Flag | Value | Notes |
|---|---|---|
| `--model` | store name or catalog alias | the name `install` accepted must work here |
| `-p` | prompt text | one shot: answer, print, exit. Never interactive |
| `--prompt-file` | path to a text file | the same one shot, for a prompt past the ~32 KB a Windows command line holds. Refuses to pair with `-p` |
| `--settings` | path to a JSON file | replaces `--config`; layer 6 of §3, not layer 4 |
| `--context-length` | integer or `auto` | spelled as the key it overrides |
| `--device` | a device or several, `cuda:1` or `cuda:0,cuda:1` | the devices the model may run on, in no order (`Deployment.md` 12.8); the default is `LayerSplit.md` 12.3's; spelled as the key it overrides. A bare number, the form until 0.21, is refused, naming the new form. The key takes one string, names separated by commas, or a list of strings; unset, every GPU of the type the build sees, the planner choosing the card (12.3; the first GPU until `0.21.0-dev+150`). Built at `0.21.0-dev+127` |
| `--system-prompt` | name or path | resolved against the working directory, per §8 |
| `--folder` | path | the folder the file tools work in; the key `folder`, a relative path resolving as §8's does |
| `--web` | — | lets the web tool read public pages; the key `web`, true or false |
| `--output-format` | `text` (default) or `json` | meaningful only in one shot (`-p` or `--prompt-file`) |
| `--version` | — | |
| `--help`, `-h` | — | |

`--model` must accept the **store name** (`Llama-3.2-3B-Instruct-fp4`), not only the catalog
alias (`llama-3b`). The name a user has just typed to `install` is the store name, and the
two-command evaluation path fails at the second command if the flag will not take it.

`--context-length` accepts `auto` because layer 6 must be able to express everything layer 1
can. A flag set that cannot say what the compiled default says is an incomplete override layer.

### Flags produce a patch, not assignments

`flagOverrides( argc, argv )` in §4 returns a JSON object — `{"context_length": 8192}` — which
is merged like any other layer. It does not assign to `ChatConfig` members. Three things follow:
adding a flag is one row in a table, origin recording is free rather than a parallel mechanism,
and no bespoke flag-to-config path is built for phase 3 to delete. Eight flags do not justify a
dependency; a table of specifications and a hand-written loop is the whole parser.

### Output discipline

**Standard output carries the answer and nothing else.** The banner, the spinner, warnings and
the auto-resolution line of §6 all go to standard error, so that `mila chat -p "..." > answer.txt`
yields an answer rather than an answer wearing a welcome box. With that split, plus suppressing
the spinner when standard output is not a terminal, no `--plain` flag is needed — there is
nothing left for it to suppress.

`--help` and `--version` must answer in a broken environment. `printUsage` currently reads the
model store (`main.cpp:65`), and a container user's first command is often `--help`, before any
model exists.

### Exit codes

`-p` is only useful to a script or a CI job if failure is legible without parsing prose.

| Code | Meaning |
|---|---|
| 0 | answered, or `--help` / `--version` |
| 1 | anything else |
| 2 | usage error: unknown flag, missing value |
| 3 | configuration invalid — names the offending key, per phase 2 |
| 4 | model not found in the store |
| 5 | model load failed: device memory, artifact, version floor |

**A generation that ends on `length` is not a failure and does not get a code.** It is a
successful run that was cut short; giving it one would make every caller special-case a success.
It is reported through `finish_reason` under `--output-format json`, and on standard error
otherwise.

**Resolved 2026-10-11 by removal:** the launcher below was deleted with `serve`, and Chat is run
directly, so the contract is Chat's own (`Notebooks/MilaCommandLineReview.md` section 4). As
written: this contract could not be honoured through `Lib/Tools/Cli`. `runProgram`
(`Cli.ixx:72`) builds a command string and hands it to `std::system`, so the code observed is
the shell's rather than Chat's — and the same construction concatenates arguments into that
string with no escaping (`Cli.ixx:86`). That is survivable for `install gpt2-small` and is not
survivable for `-p`, which is exactly the flag that turns arbitrary user prose into a shell
argument: on Windows `std::system` routes through `cmd.exe`, which expands `%...%`, and a prompt
containing a quote or an ampersand either mangles or executes. Launching with an argument vector
— `CreateProcessW`, `posix_spawn` — fixes the quoting and the exit code together, and is a
prerequisite for both.

---

## 10. Phasing

The flag set of §9 does not land as one item. Half of it fixes live defects on today's
single-file read and half depends on the merge, so it is split across the phases that support
it rather than held until they all exist.

| Phase | Work | Why here |
|---|---|---|
| 1 | `executable_directory()` on Linux | removes the cause of four symptoms, and retires the WORKDIR requirement and the CLI's `chdir` |
| 2 | Validate before construction; reject `context_length <= 0` by name; no path from a config file reaches `std::terminate` | makes a bad value legible instead of an abort, and is what the exit codes of phase 3 report |
| 3 | Argument-vector launch in `Lib/Tools/Cli` (moot: the launcher was removed 2026-10-11); `--model`, `-p`, `--output-format`, `--version`, `--settings`; the exit-code contract | fixes live defects without waiting for the merge; the launch fix is a prerequisite for `-p` and for any exit code at all |
| 4 | Family invariants table; layered merge with `merge_patch`, recording origins; `--system-prompt` and `--context-length` join as patch producers | layer 1 becomes a working configuration; origins are what §6 and §8 both resolve against, and what the remaining flags plug into |
| 5 | Give `predictFootprint` a failure reason; close the Gemma precision guard | auto has to report what it fell back to and why, which a predictor that discards its reason cannot support |
| 6 | `context_length: "auto"` (§6), as the layer 1 default and a `--context-length` value | the constant that caused the truncation defect stops existing |
| 7 | `default_context_length` / `maximum_context_length` in `ModelRecord` | new models stop requiring application changes, and auto gains its upper bound |
| 8 | Prompt resolution and the `Prompts/` rename (§8) | needs phase 4's origins; retires `Data/` |
| 9 | `resolveConfigRoot()` | tidying, and the last thing tying configuration to the install tree |

Phases 1 through 3 are independent of the rest and fix defects that exist today. Phase 6 is the
one that closes the Gemma truncation defect: auto on a 12 GB card resolves far above 512, so a
reasoning budget of ~512 tokens stops being the entire context. Phase 7 touches Model
Distribution, which is a deliberate v0.20 carve-in.

Until phase 7 lands, auto's upper bound is the family ceiling alone, which overshoots a
checkpoint trained shorter. That is acceptable in the interim — the models in the store are
long-context — but it is the reason 7 does not drift.

**One dependency lies outside this specification.** `mila-store install <name> && mila-chat -p "..."`
reaches an answer only if a store holding exactly one model loads it. That defect is filed
separately; phase 3 delivers `-p` either way, but the one-command evaluation path needs
`--model` on every invocation until it is settled.
