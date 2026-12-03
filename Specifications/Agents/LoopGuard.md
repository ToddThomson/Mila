# Loop Guard

How Mila notices that a model has fallen into a loop inside a response -- thinking the same lines over, or making the
same call over -- and gets it out, so that agentic work never hangs until the context ends it. For the agent in
process and for every harness that drives a model through the inference server.

**Status:** proposed 2026-12-01, not agreed; no code. Evidence: `../Notebooks/AgentLoops.md`. It takes loop detection
inside a response from `AgentTasks.md` 5.2, which keeps the task-level signal across responses (section 10).

---

## 1. What happens today

- **Nothing ends a round that repeats itself.** It runs until the person stops it or the context is full: thinking,
  16,843 tokens in Todd's run of 2026-12-01 and 185,930 characters in 642 s on 2026-11-27; a reply, 2 h 52 min on the
  Mac on 2026-11-17 (`Issues/Untriaged.md`).
- **Nothing ends a response that repeats a call.** Two of fifty replays wrote the same file with the same contents 377
  and 547 times; walk 11 made 863 calls until compaction (2026-11-28).
- **Mila Assistant sets no limits** (`ToolCalling.md` 4: the library sets none and the application sets its own), so
  only the context ends either.

## 2. What was found

From `../Notebooks/AgentLoops.md`, on Gemma 4 26B-A4B Q4_0 and Todd's HelloWorld message at `+178`:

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
- **It fires** when the last lines are one block of 1 to 8 lines said three times in a row, and the block holds at
  least 16 characters that are not spaces. A shorter block fires at 16 repeats, which catches "thought" or
  "IsNullOrThought" a line (2026-11-27, 11-17) and not a run of closing braces.
- **Measured:** on Todd's round 2 it fires at thought token 4,935, on the four-line block, about 1,180 tokens into the
  loop. Over all 952 assistant texts of the day's replays it fired once, on run 11's thinking loop.

The block length, the repeat count and the 16 characters are proposals to settle at phase 0 (section 9).

### 4.2 Repeated calls

A **call loop** is three consecutive rounds that made the same calls -- names and arguments, the arguments compared as
parsed JSON with keys sorted -- and got the same results, character for character. It reads turns, not tokens, so the
agent reads its session and the server reads a request's messages (`Conversation::repeatedCallRun`, over
`std::span<const Turn>`).

A repeat with a changed result is progress or polling, and is left alone. Three identical results means the calls
changed nothing the model can see; `AgentTasks.md` 5.2's limit holds -- a result that embeds a clock hides a loop, and
a tool that acts while returning the same words looks like one. The action of 5.2 costs a false positive 64 tokens of
thinking and refuses nothing, which is why three is enough.

### 4.3 Not yet

- **A tool named over and over in the thinking without a call.** Todd's run circled about 4,000 tokens, redrafting the
  same files, before the exact repeats began; this signal would fire there. Round 1's planning names tools often and
  rightly, so its threshold needs phase 0's corpus before it is turned on.
- **Thought similarity** beyond exact lines stays deferred, as `AgentTasks.md` 5.2 has it. Duan et al.'s CUSUM over
  hidden states is a candidate, and a model-internal signal Mila could read.
- **A thinking budget per round** remains the application's limit under `ToolCalling.md` 4, a backstop beneath the
  guard, which Mila Assistant should set.

## 5. Acting

### 5.1 A thinking loop: close the thought

When 4.1 fires in the reasoning, the round's generation is stopped by a stop of the guard's own (never the person's),
the protocol's `reasoning_close` is appended to the reply as generated, and generation continues from there with the
same round. The reader is fed the close as if generated, so the channels route as before, and the model's next tokens
are its answer and its calls. The prefix is held (`ToolCalling.md` 4, prefix reuse), so the continuation prefills one
token.

The looping text stays in the reply: the cut is where the detector fired (decision 2).

### 5.2 A call loop: hold the close

When 4.2 fires after a round's results, the next round's generation holds the thought's close for its first 64
tokens: `GenerateParams` names the token `reasoning_close` encodes to and a count, and the sampler never draws it while
the round has drawn fewer. The round thinks, then acts as it chooses; its call still runs if it makes it.

The count lives on the device and the sampler advances it, so a replayed decode step stays a pure function of device
memory (`DecodeGraph.md`); a rows call counts the drafts before each row, as the presence penalty does
(`TokenSampling.md` 3.3). CUDA and Metal both, in the same change.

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
- **The person sees it** (decision 4): Mila Assistant marks the thought where it was closed and says plainly when it
  stopped a reply; Chat prints one line. Neither explains the mechanism.
- **The inference server** logs each action and reports it in the response (decision 5).

## 7. Where it lives

| Piece | Place | Reached by |
|---|---|---|
| `Conversation::RepetitionWatch` | `Lib/Src/Dnn/Models/Conversation/`, its own module | the agent; the binding, for the server |
| `Conversation::repeatedCallRun` and its result type | the same folder, a module of their own | the agent; the binding |
| The held close: `GenerateParams` and the sampler's adjustments | `Dnn.GenerateParams`, `Sampling.cuh` and the Metal sampler | `generate`, in process and through the binding |
| The policy, its switch and the actions | `Lib/Src/Agents`: `Agents.LoopGuard` on the session (`session.withLoopGuard`), acted in `Agent::respond`'s round loop | every program built on `Mila::Agents`: Chat, Mila Assistant |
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
  model's distribution (2.2), and a penalty argues with it everywhere to fix it in one place.
- **Not a refusal of the repeated call.** Measured: no effect (2.4).
- **Not running calls written in the thinking.** Those are drafts in an untrained format -- Todd's run rewrote
  `hello.cppm` three times there and changed its mind about the extension -- and the close gets the real call in the
  model's own format through the gate.
- **Not a higher temperature.** The card's is already 1.0, and Pipis et al. call temperature a stopgap.
- **Not a budget alone.** A budget ends the round without the call; the close gets the call.

## 9. Measurement and phases

On Windows, on Linux in WSL, and on the Mac, each phase on all three before it is done; the window on Linux is
unverified (`CLAUDE.md`). Models at their card's settings; Gemma 4 26B-A4B as the working model, Gemma 4 12B and Qwen
3.8 in every phase's last run.

0. **The corpus, no library code.** Both detectors as scripts over every recorded conversation: the day's replays,
   the walks under `D:\Claude\helloworld`, `Data\TestUser`, Todd's own store, and a set of answers that hold code. They
   must fire on every known loop and nowhere else; the thresholds of 4.1 and 4.2 are settled here, and 4.3's first
   signal is measured.
1. **Thinking loops:** `RepetitionWatch`, the close of 5.1 and the reporting of 6, in the agent. Gate: fifty replays
   of Todd's message, no thinking loop surviving, and the other outcomes within the noise of the fifty above.
2. **Call loops:** the held close in both samplers, then 4.2 and 5.2 in the agent. Gate: the sampler's held-token
   tests, the decode replay's self-check passing with a hold, and fifty replays with no call loop surviving.
3. **The server:** the binding's helpers and the server's guard. Gate: the replays through the server, then Codex,
   Claude Code and Hermes driving it, fifty runs each, guard off and then on: the control of whether the rate is the
   model's or Mila Assistant's prompt.
4. **What phases 1 to 3 show is still costly:** 4.3's signal, and a recovery for 5.3.

## 10. Costs and risks

- **A false positive closes a thought early**, and the model acts on less thinking than it would have done. Phase 0
  bounds it; the day's corpus had none in 952 texts.
- **Outputs change when the guard acts**, which bears on measuring a model at its defaults (`CLAUDE.md`,
  *Measurement*): decision 7.
- **The sampler change touches both backends' kernels and the decode replay.** One comparison a token, and the hold is
  off on every round that does not ask for it.
- **The person sees a thought that stops mid-sentence.** The mark of 6 says why.

## 11. Decisions for Todd

1. **On by default in the library**, with `session.withLoopGuard( LoopGuard::off() )`, as correctness and not one of
   `ToolCalling.md` 4's limits. Recommended. The other way: off by default, each application turning it on.
2. **Close where it fires**, keeping the looping text. Recommended, as measured. The other way: rewind to the end of the
   block's first time and close there, which keeps the conversation clean but was not measured at that point.
3. **The thresholds** of 4.1 and 4.2 and the 64-token hold, as measured, revisited at phase 0.
4. **What the person sees**, as in 6.
5. **The server guards by default for every client**, and reports each action in the response's metadata and its log.
6. **Two actions of each kind per response** before the guard ends it.
7. **Measurements run with the guard on and report its actions**, since the product runs with it; an engine-to-engine
   comparison turns it off on both sides.
8. **A call loop with no thought to hold ends the response.** Not chosen without a measurement: turning thinking on
   for one round.
9. **`AgentTasks.md` 5.2 narrows** to the task-level signal across responses, and points here.
10. **The release:** whether this is admitted to v0.21.0. Commands are on by default in v0.21.0, and a hang in agentic
    work fails that release's claim; admission is Todd's, through `BACKLOG.md`'s rule.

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

## 13. Relationship to other specs

- **`AgentTasks.md`** 5.2 owned loop detection, at task level; this takes the part inside a response (decision 9).
- **`ToolCalling.md`** 4 owns the loop and the splice the actions use, and its decision that limits are the
  application's, which section 3 argues this is not.
- **`TokenSampling.md`** 3.3 owns the sampler's adjustments, which gain the held token.
- **`DecodeGraph.md`** owns the rule a held token keeps.
- **`InferenceServerWire.md`** owns how the server reports the guard's actions.
- **`../Apps/MilaAssistant.md`** owns what Mila Assistant shows; Chat's console line is Chat's.
