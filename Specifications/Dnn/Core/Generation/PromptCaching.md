# Prompt Caching

KV prefix reuse for Mila's inference paths — as shipped 2026-07-03 (Gemma first).

---

## 1. Overview

Every Mila caller is stateless per generate() call: the full prompt (system prompt +
conversation history + new turn) arrives on every call — the Chat harness rebuilds the
conversation each turn (and each tool round), and the Mila Inference Server's
Anthropic-compatible `POST /v1/messages` endpoint receives the full history per request.
Before this feature, `onGenerating` unconditionally prefilled from position 0, re-paying
the full prefill for tokens whose K/V the caches already held — measured at ~5-6 s for a
full 8K-context re-prefill on the 4070 even after the chunk-512 work
(Gemma4InferenceReview.md 5.4: the biggest user-visible chat win).

This specification describes the shipped zero-device-memory-overhead reuse: the model
transparently skips the prefill of any prompt prefix whose tokens exactly match what the
KV caches already hold.

---

## 2. Key Insight — No Device Memory Overhead Required

`resetKvCache()` only sets `cached_seq_len_ = 0`; it never zeroes device K/V contents.
K/V writes are purely positional (`kvcache_write_kv` takes the absolute
`position_offset`), so the rows written for tokens at positions `[0, n)` remain
physically present and correct after a generate call completes. Reusing them requires
only rewinding `cached_seq_len_` to `n` and prefilling the new tokens from
`position_offset = n`.

No snapshot buffers, no device-to-device copies, no additional device memory.

K/V state at `[0, n)` is a deterministic function of the first `n` token ids and the
fixed model weights — so **exact token equality is the sole validity test**. Reuse is
exact in tokens, not in floats: the prompt prefilled from a reused prefix runs at other
shapes than the same prompt prefilled whole, and rounds differently. Sampling can turn
that into a different token (section 5).

---

## 3. Design — Transparent Model-Side Reuse

The original draft threaded a `cacheable_prefix_len` hint through the generate surface.
As shipped, there is **no hint** (decided 2026-07-03): the model keeps a private token
history and does the matching itself. The one switch is `GenerateParams::reuse_kv_prefix`
(default on, decided 2026-10-18): off, the whole prompt prefills, for a reply that
must not depend on what the model ran before. The 07-03 decision for no API change at all
rested on reuse never changing outputs, which is false (section 5).

```
GemmaModel::kv_token_history_   // the token ids whose K/V the caches hold, in
                                // position order: the last prefilled prompt plus
                                // every token fed through decode (appended in
                                // lockstep with the decode call)

onGenerating( prompt_tokens ):
    common = longest common prefix( prompt_tokens, kv_token_history_ )
    reuse  = min( common, prompt_len - 1 )     // always prefill >= the final position
                                               // so the sampled logits are fresh
    if reuse > 0 and network.rewindKvCache( reuse ):
        logits = network.prefillFrom( full_prompt_tensor, reuse )   // cache hit
    else:
        logits = network.prefill( full_prompt_tensor )              // full prefill
    kv_token_history_ = prompt_tokens          // then append per decode step
```

Consequences:

- **Every caller wins without changes**: Chat turns, Chat tool rounds (previously up to
  4 full re-prefills per tool-using turn), and MIS requests. MIS needs no handler logic,
  no pybind surface, and can ignore Anthropic `cache_control` blocks entirely.
- **Serial agentic clients (Codex / Claude CLI against MIS) are the best case** —
  monotonically growing prefixes. Interleaved conversations on one instance degrade
  gracefully: tiny common prefix, full prefill, exactly the pre-feature behavior.
- **Retokenization drift is safe**: a harness that rebuilds history from text may
  retokenize the assistant turn differently from the generated ids; the common prefix
  simply ends at the first divergence and the tail re-prefills. Savings become partial,
  correctness is untouched.
- Multi-session paged caching (vLLM-style radix trees) remains out of scope here; if MIS
  grows session routing, this single-session policy moves up a layer and the primitives
  below carry over unchanged. That layer is `Agents/Scheduler.md` (draft), which finds each prompt the cached
  conversation it goes on from. A paged cache is a direction (`Direction/DynamicDeployment.md` 8, step 4).

---

## 4. Implementation (as shipped)

### 4.1 `IKvCacheLifecycle` — `rewindKvCache` returns bool

```cpp
virtual bool rewindKvCache( int position ) = 0;
```

Returns `true` when the rewind is valid and was applied. Implementations must refuse
(`false`, state unchanged) when reuse would be incorrect. The bool is the bounded-ring
correction to the original draft (which predated SlidingWindowKvCache.md).

### 4.2 `CudaGqaOp<TPrecision, kBounded>`

Unbounded: any `0 <= position <= cached_seq_len_` is valid. Bounded ring additionally:
the resident rows are the last `cache_capacity_` written positions, and a continuation
from `position` attends down to `position - window_`, so

```
valid  <=>  cached_seq_len_ - position <= cache_capacity_ - window_   (= chunk - 1)
```

At chunk 512 the ring tolerates up to 511 stale tokens past the reuse point; chat
turn-boundary divergence is a few tokens, so hits are the overwhelming case. Pinned by
`RewindKvCache_BoundedRingEnforcesWindowValidity` (CudaGqaOp.Cuda.cpp).

### 4.3 `CudaMhaOp`

Unbounded one-liner for `IKvCacheLifecycle` parity.

### 4.4 Delegation chain (Gemma)

`GroupedQueryAttention::rewindKvCache` (keeps the cache session live — unlike
`resetKvCache` it does NOT clear `cache_initialized_`) -> `ITransformerBlock` /
`GemmaBlock::rewindKvCache` -> `GemmaTransformer::rewindKvCache` (AND across the
heterogeneous layer list; all-or-nothing from the caller's perspective — a refused or
partial rewind needs no cleanup because a full prefill positionally overwrites).

### 4.5 `LanguageModelNetwork` base

Two non-pure virtuals with safe defaults so Llama/Gpt compile untouched:
`prefillFrom(input, start_offset)` (default: throws) and `rewindKvCache(position)`
(default: `false`). Callers only reach `prefillFrom` after a successful rewind.

### 4.6 `GemmaTransformer::prefillFrom`

`prefill(input)` delegates to `prefillFrom(input, 0)` — one chunk-loop implementation.
`input` is the FULL prompt tensor (token index == absolute position); chunking starts at
`start_offset`. `start_offset` must lie inside the prompt (throws otherwise), so at
least one position always prefills and the returned last-position logits are fresh.
Pinned by `PrefillFrom_AfterRewind_MatchesFullPrefill` (Gemma.Cuda.cpp, real-weight
full-vs-incremental logits parity).

### 4.7 `GemmaModel`

`kv_token_history_` + the section 3 pseudocode in `onGenerating`; the history appends in
lockstep immediately before each `decode()` call, so early returns (stop token,
cancellation, context overflow) leave history == cache contents. A cache hit logs
`"KV prefix reuse -- skipped N of M prompt tokens"`, and every family returns N with the reply (4.9).

### 4.8 Two saved positions: the prompt's end, and the shared prefix

A family that cannot rewind anywhere -- Gemma once its rings wrap, Qwen 3.8 and Qwen 4 with their recurrent layers -- keeps
a copy of what a rewind needs at a position it chose, and goes back to it. There are two (`Dnn.SavedPosition`):

- **`PromptEnd`:** the end of the last prompt, moved on with every prompt, so a reply edited or dropped costs the reply.
- **`SharedPrefix`** (2026-12-22): the end of what every conversation of an agent begins with, its system prompt and tools.
  A new chat goes back to it and reads only its own words.

The caller names the prefix, because the tokens of one prompt do not show where the shared part ends:
`GenerateParams::shared_prefix`, a count of tokens at the head of the prompt, 0 for none. The prefill stops there
once, saves, and goes on. A prefix shorter than one prefill chunk is not kept, since the extra stop costs about what it
saves. `Agent` finds the count itself (`Agent::sharedPrefix`): it renders the same framing with another message and takes
the tokens the two prompts have in common, so no family is named and no template is split by hand.

**The prompt's end is saved behind the first token** (2026-12-27): the first token is sampled, then the copy, then the
decode, and on CUDA the host waits for the sampling alone, so the copy is not in the first token's time. Before it, the
copy came first and cost 28 ms on Gemma 4 12B and 17 ms on the 26B-A4B once a ring was full. On Metal the copy is made
by the host, which waits for the device, and it is still in the first token's time.

Resuming tries, in order: what the cache holds, the prompt's end, the shared prefix. Both positions move out and back with
a `ModelState`, so an agent that comes back to the cache finds its own. Llama rewinds anywhere and saves nothing.

### 4.9 The count is part of the result

`generate` returns a `GenerateResult`: why it stopped, and `reused_prompt_tokens`, how many of the prompt's first tokens
were in the caches already. It is 0 when the prompt was read whole and always less than the prompt's length. A caller
cannot work it out: which prefix still holds depends on the family and on what wrapped. It is returned with the call and
not kept on the model, so a generation that gave way at a pause point reports its own count. The Python binding
returns the same result (`PythonBinding.md`); the inference server puts it in each API's `usage` (`InferenceServerWire.md` 3.7).

---

## 5. Invariants

| Invariant | Notes |
|---|---|
| K/V contents at `[0, n)` are never modified by `rewindKvCache` | No zeroing anywhere in this path |
| `rewindKvCache` refuses rather than corrupts | position > fill, or bounded-ring staleness past `capacity - window` |
| A refused/partial rewind needs no cleanup | full prefill positionally overwrites all caches and resets every fill counter |
| `prefillFrom` never writes below `start_offset` | `kvcache_write_kv`'s `position_offset` argument enforces this |
| `kv_token_history_` tracks the caches exactly | assigned after prefill, appended in lockstep with each decode |
| Reuse never changes which tokens the caches hold | token equality + deterministic positional K/V |
| Reuse can change a reply | measured 2026-10-18, Llama 3.2 3B BF16, temperature 1.0, seed 42: the same prompt prefilled whole and from a reused prefix departs at the tenth token. A seeded caller turns reuse off (`reuse_kv_prefix`); the binding does whenever a seed is given. Pinned by `PrefixReuseCudaTests` |
| Reuse changes a greedy reply where it reuses the model's own reply | measured 2026-12-27, through the binding, 9 to 24 questions a model over a 1,650-token system prompt, against the prompt prefilled whole. A prompt's rows reused: 0 of 23 replies differ on Gemma 4 12B, 0 of 21 on Llama 3.1 8B; Qwen 4 reused none there. The reply's rows reused, which decode wrote: Gemma 1 of 24, Llama 7 of 22, Qwen 4 35B-A3B 13 of 20, the same with its draft model and without. A prompt prefilled whole twice gives one reply on all three |
| Thread safety unchanged | the model is not thread-safe; MIS serializes per instance |

**A reply read and rendered again is the text the model wrote** (2026-12-22). Reuse compares tokens, so a history
rendered differently from what was generated ends the shared prefix there. A family that can rewind loses only what
follows; one with recurrent layers (Qwen 3.8, Qwen 4) resumes only at a position it saved, so it
reads everything after the shared prefix again, and read all of it before 4.8. Qwen's call reader kept a call's arguments in a sorted map: in Mila Assistant on Qwen 4 35B-A3B
the message after a 13-round turn read all 16,801 tokens, 10.2 s to its first token. The arguments now keep the model's
order (`QwenProtocolFormat.ACallReadAndRenderedKeepsTheModelsOrder`,
`Qwen4ChatProtocolReply.AParsedCallKeepsTheOrderItWasWrittenIn`).

---

## 6. Scope and Follow-ups

- **Shipped**: every family, on CUDA and Metal. Qwen 4's on Metal is checked on its tiny network (`../../Models/Qwen4/Qwen4-MoE.md` 8).
- **Not exposed**: the inference server and the bindings do not pass `shared_prefix`; a new conversation there reads its
  system prompt again on the families that cannot rewind. What that costs, from the server's log of 764 requests of Hermes
  Agent, Codex CLI and Claude Code on Qwen 4 (*measured* 2026-12-25): 9.07 million prompt tokens sent, 87% of them reused.
  629 requests went on from the cache and read 579 new tokens each. 93 were a task's first message and read all of it, 7,684
  tokens, about 2 s (*arithmetic*), and that is 60% of everything the model read. 34 were side requests under 1,000 tokens,
  and 8 read a conversation again part way through, which is not explained yet.
- **Open**: where a turn of several rounds should save its prompt's end. The position to protect is where the turn's
  rendered history ends (`RoundPrompt::rendered_tokens`), which the agent knows and the model cannot always tell, since a
  framing may change mid-turn. Passing it in `GenerateParams` reopens section 3's "no hint" (`BACKLOG.md`, "A Gemma reply
  longer than about 1,024 tokens...").
- **Deferred**: multi-session paged caching. Several agents take turns on one cache through `ModelState` instead
  (`Apps/Assistant/AssistantMasterSession.md` section 8). Whether decoding them together is worth more than turns is measured
  first (`Direction/DynamicDeployment.md` 14.5).
