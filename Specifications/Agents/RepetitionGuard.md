# Repetition Guard

How Mila notices that a model has fallen into a loop inside a response -- thinking the same lines over, or making the
same call over -- and gets it out, so that agentic work never hangs until the context ends it. For the agent in
process and for every harness that drives a model through the inference server.

**Status:** decided 2026-12-05 (section 11); phases 0 to 2 admitted to v0.21.0, phase 3 after it. Phase 0 run;
phase 1 begun 2026-12-05 on Windows: `RepetitionWatch`, closing the thought, ending the response on a loop in the
answer, and the reporting, built and tested without a loop to act on; its replays, the budget of 4.4, the limits
asking, macOS and Linux still to do. Phase 2 built and run the same day on Windows, without and with the cut of 5.1
(`../Notebooks/AgentLoops.md` 8 and 9): no false alarm; no call loop came, so the held close is tested but not seen
live; four failures outside the design are open: a counting loop, a loop inside a call's arguments, a marker written
over and over, and a thought that circles in lines that vary (`RepetitionGuard.Journal.md`). The commoner one, a turn
that seemed to end with nothing said, was a call that did not parse, which the agent now answers (`ToolCalling.md` 4,
`../Notebooks/AgentLoops.md` 12); it is not the guard's. It has not been run on a loop on Metal.
Proposed 2026-12-01 as `LoopGuard.md`, renamed because a published method carries that name (Xu et al., section 12).
Evidence: `../Notebooks/AgentLoops.md`. It takes loop detection inside a response from `AgentTasks.md` 5.2, which keeps
the task-level signal across responses (decision 9).

---

## 1. What happens today

- **Nothing ends a round that repeats itself.** It runs until the person stops it or the context is full: thinking,
  16,843 tokens in a run of 2026-12-01 and 185,930 characters in 642 s on 2026-11-27; a reply, 2 h 52 min on the
  Mac on 2026-11-17.
- **Nothing ends a response that repeats a call.** Two of fifty replays wrote the same file with the same contents 377
  and 547 times; walk 11 made 863 calls until compaction (2026-11-28).
- **Mila Assistant sets no limits** (`ToolCalling.md` 4: the library sets none and the application sets its own), so
  only the context ends either.

## 2. What was found

From `../Notebooks/AgentLoops.md`, on Gemma 4 26B-A4B Q4_0 and a HelloWorld message at `+178`:

1. **It happens a share of the time:** 3 of 50 replays stuck (6%; about 2% to 16% at 95%), one thinking loop and two
   call loops.
2. **It is the model's, not Mila's.** On the stopped run's exact tokens Mila's next-token distribution follows
   HuggingFace's BF16 reference (KL 0.005 to 0.021 nats, not growing with depth; the FP8 cache adds under 0.001), and
   both put 74-86% on closing the thought at one point and under 1% everywhere after it. Pipis et al. find loops come
   from errors in learning and that temperature is a stopgap; Duan et al. find most large reasoning models, open and
   closed, show severe repetition (section 12). A larger model makes it rarer; no model makes it impossible.
3. **A thinking loop ends when Mila closes the thought.** Closed where the detector of 4.1 fires, 20 of 20 samples made
   a well-formed call at once; deep in the loop, 9 of 20, and half the rest first claimed work not yet done. Early
   matters.
4. **A call loop ends when the next round must think.** With the close of the thought held for the round's first 64
   tokens, 0 of 40 samples repeated the call and 32 wrote the corrected file. A refusal in the call's result changed
   nothing: 60 of 60 repeated it. The model in a call loop copies its last round and does not read the result.

## 3. The rule

**The guard is correctness, not a limit.** A loop is a model failing, as a malformed call is, and Mila already reports
and survives those (`AgentEvent::Kind::MalformedToolCall`). So the guard is on by default in the library, with a
switch to turn it off (decision 1); it reads only text and calls the model produced, never time or tokens spent; and a
reply that is not looping is untouched, token for token.

It never runs anything the model did not call, never refuses a call, and never adds words to the model's text. It
acts only with the protocol's own markers: it ends the thought the template opens, or holds that end back.

## 4. Detecting

Two detectors, at the Conversation level beside `ReplyReader`, so that the agent and the inference server use the
same code (section 7).

### 4.1 Repeated lines

`Conversation::RepetitionWatch` is fed a reply's text by channel, as `ReplyReader` routes it, and watches the reasoning
and the answer apart; never a call's arguments, whose file contents may repeat lines rightly.

- **A line** is the text between newlines, trimmed; blank lines are skipped.
- **It fires** when the last lines are one block of 1 to 16 lines said three times in a row, and the block holds at
  least 16 characters that are not spaces. A shorter block fires at 16 repeats, which catches "thought" or
  "IsNullOrThought" a line (2026-11-27, 11-17) and not a run of closing braces.
- **Measured:** on the original run's round 2 it fires at thought token 4,935, on the four-line block, about 1,180 tokens into the
  loop. Over all 952 assistant texts of the day's replays it fired once, on run 11's thinking loop.

The block length, the repeat count and the 16 characters stand as measured and are settled at phase 0 (decision 3).
A block that is itself a shorter block said over is judged as the shorter one, so a short line said nine times is not a
three-line block said three times (found writing the watch's tests; phase 0's script lacked it, and none of its hits
depended on it). **Sixteen lines, not eight** (2026-12-05, to be confirmed): phase 1's run 48 looped 8,000 tokens
in a cycle of ten lines, two wordings of one line taking turns, which a block of 8 cannot see; with 16 it fires at
character 6,380 of 21,104, and across all 2,470 texts of the 143 saved conversations it fires nowhere else.

### 4.2 Repeated calls

A **call loop** is a cycle of 1 to 4 rounds made three times in a row with the same calls -- names and arguments, the
arguments compared as parsed JSON with keys sorted -- in which at least one call got the same result, character for
character, every time (from phase 0). It reads turns, not tokens, so the agent reads its session and
the server reads a request's messages (`Conversation::repeatedCallRun`, over `std::span<const Turn>`).

The cycle of more than one round is walk 11's: `update_step`, a write of `.git/COMMIT_EDITMSG`, `git commit --amend`,
863 calls in all, which a rule of one round cannot see; one unchanged result is enough because the amend's result
carries a new commit hash each time. A single repeated call whose result changes is progress or polling, and is left
alone. `AgentTasks.md` 5.2's limit holds -- a cycle all of whose results embed a clock hides a loop, and a tool that
acts while returning the same words looks like one. The action of 5.2 costs a false positive 64 tokens of
thinking and refuses nothing, which is why three is enough. Chen et al. define a loop the same way -- a call issued
again with a byte-identical observation (section 12).

### 4.3 Not yet

- **A tool named over and over in the thinking without a call.** The original run circled about 4,000 tokens, redrafting the
  same files, before the exact repeats began; this signal would fire there. Round 1's planning names tools often and
  rightly, so its threshold needs phase 0's corpus before it is turned on.
- **A round that does not think after an error result** (a candidate for phase 2). In every call loop
  recorded the model stopped thinking and copied its last round: replays 28 and 31 at 13 to 52 tokens a round, replay
  38's eleven failed edits with no thinking at all (`../Notebooks/AgentLoops.md` 2 and 7). It would fire a round
  earlier than 4.2, on the state the held close of 5.2 mends; its false alarms -- a model rightly retrying at once --
  are measured over phase 0's corpus before it is turned on.
- **Calls that change while nothing improves** -- an edit, a failed build, another edit -- are a task-level signal and
  stay with `AgentTasks.md` 5.2 (decision 9), built only if phase 0 finds them in the corpus.
- **Thought similarity** beyond exact lines stays deferred, as `AgentTasks.md` 5.2 has it. Two model-internal signals
  are candidates, and only if phase 0 shows the line rule fires too late: Duan et al.'s CUSUM over hidden states, and
  Xie et al.'s linear probe on the hidden state at each blank line of the thinking (section 12). Either must beat a
  rule that reads only the round's length, at the same false-alarm rate (De Negri et al.).

### 4.4 The backstop: a thinking budget in Mila Assistant

The guard ends loops that repeat; a round that thinks on without repeating is ended by a budget, which stays the
application's under `ToolCalling.md` 4. **Mila Assistant sets one per round**, keyed on the
effort the response runs at, as its other limits are, and reaching its rounds or reply budget asks the person rather
than ending the response (`ToolCalling.md` 4, 2026-12-05). Phase 0 measured the
longest thinking of a round that was not a loop (2,730 tokens, one model on small tasks), and the value is set from
phase 1's last runs (decision 14); reaching it closes the
thought as 5.1 does, so the round still ends in its answer or its call, and is reported as the budget's.

## 5. Acting

### 5.1 A thinking loop: close the thought

When 4.1 fires in the reasoning, the round's generation is stopped by a stop of the guard's own (never the person's),
the protocol's `reasoning_close` is appended to the reply as generated, and generation continues from there with the
same round. The reader is fed the close as if generated, so the channels route as before, and the model's next tokens
are its answer and its calls. The prefix is held (`ToolCalling.md` 4, prefix reuse), so the continuation prefills one
token.

The looping text stays in the reply: the cut is where the detector fired (decision 2). **Under test** (2026-12-05):
phase 1 found that a thought closed this way does not stay mended -- in runs 21 and 25 the next rounds looped again
within a few hundred tokens, in the same words, and the reply was ended at the third. The rounds after a close read
the looping text just before they think. So the other way is built beside it: the close keeps the block's first
time and cuts what repeats it from what the model reads next (its tokens, the continued prompt and the history's
reasoning); what streamed to the person is unchanged. Two phase 2 runs of fifty, without and with the cut, decide
it.

### 5.2 A call loop: hold the close

When 4.2 fires after a round's results, the next round's generation holds the thought's close for its first 64
tokens: `GenerateParams` names the token `reasoning_close` encodes to and a count (`held_token`,
`held_token_draws`), and the sampler never draws it while the round has drawn fewer. The round thinks, then acts as it
chooses; its call still runs if it makes it. A close that is not one token cannot be held, and the response ends as
5.5 has it.

The count is the token sampler's, on the host: the sampler runs outside a replayed decode step (`DecodeGraph.md` 4.5),
so each draw is told whether it holds the token as a launch argument, as its uniform is
(`SamplingParams::held_token`, `held_rows`), and a replayed step stays a pure function of device memory. A verify's
rows count from its first, so row r holds the token while the reply has drawn fewer than the count less r; the kept
tokens of a speculative round add to the count. The held token is excluded as a suppressed token is, CUDA and Metal
both, in the same change. (Proposed 2026-12-01 as a count on the device; the sampler being outside the recording made
that unnecessary, found building it, 2026-12-05.)

### 5.3 Repetition in the answer

When 4.1 fires in the answer channel, the round is stopped and the response ends, the reply's text kept to where it
fired, with the response marked as ended by the guard. No recovery is measured (`../Notebooks/AgentLoops.md` 6).

### 5.4 When the guard acts again

A response allows two actions of each kind (decision 6). A third ends the response as 5.3 does. A loop that survives
two closes is not one the guard can mend.

### 5.5 A model with no thought to close

A model without a reasoning channel (Llama 3.x), or one whose thinking is off (the template primes an empty thought),
has no close to put in or hold back. Its thinking loop cannot arise; its call loop ends the response as 5.3 does
(decision 8).

## 6. What is reported

- **`AgentEvent::Kind::LoopInterrupted`**, with which detector fired, where, and the action, before the action takes
  effect. The round record keeps it.
- **`Response`** counts the guard's actions and says when the guard ended it.
- **The person sees the endings, not the recoveries** (decision 4): a thought closed or a round
  held is silent -- Mila Assistant marks the thought where it was closed, and the session sends the page
  `turn.loop_interrupted` for it -- and a reply the guard ended is said plainly, in Mila Assistant and in Chat's one
  line. Neither explains the mechanism. Frontier products recover the same way unseen; an ending is said because the
  work stopped. Current thinking, not decided: the conversation shows only what the person or an
  autonomous agent needs, and a setting lets an advanced person see more, these recoveries among it.
- **The inference server** logs each action and reports it in the response (decision 5).

## 7. Where it lives

| Piece | Place | Reached by |
|---|---|---|
| `Conversation::RepetitionWatch` | `Lib/Src/Dnn/Models/Conversation/`, its own module | the agent; the binding, for the server |
| `Conversation::repeatedCallRun` and its result type | the same folder, a module of their own | the agent; the binding |
| The held close: `GenerateParams`, `SamplingParams` and the sampler's adjustments | `Dnn.GenerateParams`, `Dnn.SamplingParams`, `Dnn.Samplers.TokenSampler`, `Sampling.cuh` and `Sampling.metal` | `generate`, in process and through the binding |
| The policy, its switch and the actions | `Lib/Src/Agents`: `Agents.RepetitionGuard` on the session (`session.withRepetitionGuard`), acted in `Agent::respond`'s round loop | every program built on `Mila::Agents`: Chat, Mila Assistant |
| The server's guard | `Apps/Server`: the streaming reader feeds the watch and continues with the close; a request whose messages hold a call run is generated with the hold | every harness that drives the server |

**Why not only in `Mila::Agents`:** the inference server does not use it. It renders through the protocol binding and
calls the model session's `generate` itself (`model_worker.py`), and its client runs the loop of calls. A foreign
harness can see a call loop but cannot answer it -- a refusal does nothing (2.4) and only the server can hold a token
back -- and it cannot close a thought, which is a token the server writes. So the server guards its own generation,
and Codex, Claude Code and Hermes need no change.

The binding stays consumer-blind: it exposes the watch, `repeatedCallRun` and `generate`'s hold, protocol-level helpers
beside the `ChatProtocol` it already has, and knows nothing of the server.

## 8. What it is not

- **Not a repetition or presence penalty.** It would change every reply, not the looping ones; Gemma's card sets
  none; and in agentic work the tokens that must repeat are the call syntax, the paths and the code. The loop is the
  model's distribution (2.2), and a penalty argues with it everywhere to fix it in one place. Chen and Wang's DRY-C
  keeps a math benchmark's accuracy, but still changes every reply, code included.
- **Not a change to the cache.** Xu et al. prune a loop's repeated tail from the KV cache, which breaks the attention
  that sustains it; the model still thinks on, where closing the thought gets its call.
- **Not a refusal of the repeated call.** Measured: no effect (2.4).
- **Not running calls written in the thinking.** Those are drafts in an untrained format -- the original run rewrote
  `hello.cppm` three times there and changed its mind about the extension -- and the close gets the real call in the
  model's own format through the gate.
- **Not a higher temperature.** The card's is already 1.0, and Pipis et al. call temperature a stopgap.
- **Not a budget alone.** A budget ends the round without the call; the close gets the call. The budget of 4.4 is the
  backstop beneath the guard.

## 9. Measurement and phases

On Windows, on Linux in WSL, and on the Mac, each phase on all three before it is done; the window on Linux is
unverified (`CLAUDE.md`). Models at their card's settings; Qwen 4 35B-A3B as the working model since
2026-12-26, Gemma 4 12B and 26B-A4B, whose loops these are, in every phase's last run.

0. **The corpus, no library code.** Both detectors as scripts over every recorded conversation: the day's replays,
   the walks under `helloworld`, `Data\TestUser`, a real user's store, and a set of answers that hold code. They
   must fire on every known loop and nowhere else; the thresholds of 4.1 and 4.2 are settled here, and 4.3's first
   signal is measured. Beside them:
   - **A length rule** that reads only a round's token count, its threshold set for the same false alarms, and where
     each fires against the loop's first repeat (De Negri et al.). The line rule must fire earlier to be kept.
   - **Compaction:** the loop rate in rounds after a compaction against rounds before one (Chen et al. find loops more
     frequent with compressed history).
   - **The nucleus inside a loop:** on the saved states of `../Notebooks/AgentLoops.md` 3, the share of loop tokens
     whose probability is above the card's top-p of 0.95, where sampling has one choice (Chen and Wang).
   - **The budget of 4.4:** the longest thinking of a round that was not a loop.

   **Run 2026-12-05 over the saved conversations** (`../Notebooks/AgentLoops.md` 7), all of them Gemma 4 26B-A4B on
   Windows: 4.1 as specified fires on every thinking loop and nothing else; 4.2 misses walk 11's three-round cycle,
   which a cycle of up to four rounds with one unchanged result catches with no false alarm, so 4.2 is broadened
   (decision 13); the length rule is not earlier everywhere; a loop locks under the card's top-p where 4.1 fires. The
   budget's value, which this corpus of one model on small tasks cannot set, comes from phase 1's last runs (decision
   14). Still to do: the 12B and the Mac, whose loops are in walk logs rather than saved conversations.
1. **Thinking loops:** `RepetitionWatch`, the close of 5.1, the reporting of 6, Mila Assistant's budget of 4.4, and
   its limits asking on reaching them (`ToolCalling.md` 4). Gate: fifty replays of the HelloWorld message, no thinking loop
   surviving, and the other outcomes within the noise of the fifty above. The last runs, on the 26B and the 12B
   with a task larger than HelloWorld at each effort, set the limits' values.
2. **Call loops:** the held close in both samplers, then 4.2 and 5.2 in the agent. Gate: the sampler's held-token
   tests, the decode replay's self-check passing with a hold, and fifty replays with no call loop surviving.
3. **The server, after v0.21.0** (decision 10): the binding's helpers and the server's guard. Gate: the replays through
   the server, then Codex, Claude Code and Hermes driving it, fifty runs each, guard off and then on: the control of
   whether the rate is the model's or Mila Assistant's prompt.
4. **What phases 1 to 3 show is still costly:** 4.3's signals, and a recovery for 5.3.

## 10. Costs and risks

- **A false positive closes a thought early**, and the model acts on less thinking than it would have done. Phase 0
  bounds it; the day's corpus had none in 952 texts.
- **Outputs change when the guard acts**, which bears on measuring a model at its defaults (`CLAUDE.md`,
  *Measurement*): decision 7.
- **The sampler change touches both backends' kernels and the decode replay.** One comparison a token, and the hold is
  off on every round that does not ask for it.
- **The person sees a thought that stops mid-sentence.** The mark of 6 says why.

## 11. Decisions

Decided 2026-12-05.

1. **On by default in the library**, with `session.withRepetitionGuard( RepetitionGuard::off() )`, as correctness and
   not one of `ToolCalling.md` 4's limits.
2. **Close where it fires**, keeping the looping text, as measured; or cut the repeats first -- decided by phase 2's
   two runs (5.1). They did not decide it (two loops a side, `AgentLoops.md` 9), so the cut is a setting of the
   guard, `RepetitionGuard::cut`, on by default; neither is removed.
3. **The thresholds** of 4.1 and 4.2 and the 64-token hold stand as measured, settled at phase 0 against the length
   rule.
4. **What the person sees**, as in 6: silent recoveries, stated endings (revised 2026-12-05).
5. **The server guards by default for every client**, and reports each action in the response's metadata and its log
   -- at phase 3.
6. **Two actions of each kind per response** before the guard ends it.
7. **Measurements run with the guard on and report its actions**, since the product runs with it; an engine-to-engine
   comparison turns it off on both sides.
8. **A call loop with no thought to hold ends the response.**
9. **`AgentTasks.md` 5.2 narrows** to the task-level signal across responses, and points here.
10. **Phases 0 to 2 are admitted to v0.21.0** (*The Desktop Agent*); the server's phase 3 follows the release.
11. **Renamed** from `LoopGuard.md`, a name a published method carries.
12. **Mila Assistant sets a thinking budget per round** as the guard's backstop (4.4).
13. **4.2 is broadened to cycles of 1 to 4 rounds** with one unchanged result (2026-12-05, from phase 0).
14. **The budget's value comes from phase 1's last runs** on Gemma 4 12B, since phase 0's corpus holds
    one model on small tasks (2026-12-05). They named Qwen 3.8 too, which is deprecated (2026-12-27). Whether Qwen 4
    35B-A3B loops at all has not been measured, and is part of those runs.

## 12. Sources

- Charilaos Pipis, Shivam Garg, Vasilis Kontonis, Vaishnavi Shrivastava, Akshay Krishnamurthy, Dimitris Papailiopoulos.
  *Wait, Wait, Wait... Why Do Reasoning Models Loop?* [arXiv:2512.12895](https://arxiv.org/abs/2512.12895) (abstract
  read): looping from errors in learning, more at low temperature and in smaller and distilled models; temperature a
  stopgap.
- Zenghao Duan, Liang Pang, Zihao Wei, et al. *Circular Reasoning: Understanding Self-Reinforcing Loops in Large
  Reasoning Models.* [arXiv:2601.05693](https://arxiv.org/abs/2601.05693) (abstract read): severe repetition across
  large reasoning models; early prediction with CUSUM (4.3).
- Niklas Muennighoff, Zitong Yang, Weijia Shi, et al. *s1: Simple test-time scaling.*
  [arXiv:2501.19393](https://arxiv.org/abs/2501.19393) (abstract read): budget forcing, which ends a model's thinking
  by force and lengthens it by appending "Wait" when the model tries to end. 5.1 takes the first; 5.2 holds the end
  back rather than appending a word. `ATTRIBUTIONS.md` gains it when the code lands.
- Tianle Chen, Pushkar Singh, Ketan Todi, et al. *DeLoop: Repeated Actions as Self-Supervision for Long-Horizon
  Agents.* [arXiv:2610.19376](https://arxiv.org/abs/2610.19376) (abstract read): a loop is a call issued again with the
  same observation (4.2); loops in Qwen, Llama and Gemini agents grow more frequent when history is compressed (phase
  0). Its remedy is training, which Mila does not take.
- Yichuan Chen, Xin Wang. *When Do Repetition Loops Lock? Truncation Sampling, Bounded Penalties, and a Blind Spot in
  DRY.* [arXiv:2610.24715](https://arxiv.org/abs/2610.24715) (abstract read): top-p above one half locks a loop once its
  continuation's probability reaches the threshold (phase 0); a count term in DRY ends most loops without DRY's cost in
  accuracy (8).
- Marco De Negri, Luca Sartori, Lorenzo Baggi, et al. *Detection Is Not Early Warning: Evaluating Token-Level Alarms
  on Language Model Failures.* [arXiv:2611.16803](https://arxiv.org/abs/2611.16803) (abstract read): alarms judged
  against the failure's onset at a calibrated error rate; on repetition a rule reading only length scores almost
  perfectly (4.3, phase 0).
- Wenya Xie, Shaochen Zhong, Hoang Anh Duy Le, et al. *Word Salad Chopper: Reasoning Models Waste A Ton Of Decoding
  Budget On Useless Repetitions, Self-Knowingly.* [arXiv:2511.00536](https://arxiv.org/abs/2511.00536) (abstract read):
  a one-layer linear probe on the hidden state after each chunk of reasoning detects repetition as it is generated
  (4.3).
- Dongjie Xu, Hao Wu, Weijie Shi, et al. *LoopGuard: Breaking Self-Reinforcing Attention Loops via Dynamic KV Cache
  Intervention.* [arXiv:2604.10044](https://arxiv.org/abs/2604.10044) (abstract read): loops sustained by attention
  locking onto a recent suffix, broken by pruning it from the cache (8); the name this spec gave up (decision 11).

## 13. Relationship to other specs

- **`AgentTasks.md`** 5.2 owned loop detection, at task level; this takes the part inside a response (decision 9).
- **`ToolCalling.md`** 4 owns the loop and the splice the actions use, and its decision that limits are the
  application's, which section 3 argues this is not; Mila Assistant's budget (4.4) is one of those limits.
- **`TokenSampling.md`** 3.3 owns the sampler's adjustments, which gain the held token.
- **`DecodeGraph.md`** owns the rule a held token keeps.
- **`InferenceServerWire.md`** owns how the server reports the guard's actions.
- **`../Apps/Assistant/MilaAssistant.md`** owns what Mila Assistant shows; Chat's console line is Chat's.
