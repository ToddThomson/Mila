# Agent loops: how often Gemma 4 26B-A4B gets stuck, whether Mila causes it, and what gets it out

Evidence for `Agents/LoopGuard.md`, measured on the evening of 2026-12-01 on `0.21.0-dev+178`. Scripts, ids and results are in
`D:\Claude\replay` (`replay.mjs`, `rate.sh`, `results.jsonl`) and `D:\Claude\loopprobe` (`make_ids.py`, `hf_probe.py`,
`compare.py`, `judge.py`, `make_call_loop.py`, `detector.py`, and `Gemma.LoopProbe.Cuda.cpp`, a measurement added to
`Lib/Tests` for the runs and taken out after).

## Setup

- RTX 5060 Ti, pinned by UUID. Gemma 4 26B-A4B Q4_0, the installed package (`gemma-4-26b-a4b-it-q4_0`, weights blob
  `sha256-f43c3945...`), thinking on, the card's sampling: temperature 1.0, top-k 64, top-p 0.95, no presence penalty.
- Mila Assistant's session (`mila-session.exe`, `x64-claude-verify` at `+178`) driven over its own protocol, each run
  in a fresh Mila folder holding Todd's settings and Greetings chat, his store read in place. Every question answered
  as Todd answered: allowed in this conversation. Each replay loaded at an automatic context of 75,776 with the FP8
  global cache, as the harness chooses on this card.
- The message, Todd's: "I'd like to start with a simple HelloWorld software project using C++ 23 modules".

## 1. The run that started it

Todd's run (`%LOCALAPPDATA%\Mila\Assistant\Conversations\conversation-20261202001228-6fe3d2.json`): round 1 named the
chat, made the project and proposed a plan, all three in one round, and Todd approved it. Round 2 thought, drafted
`hello.cppm`, `main.cpp` and `CMakeLists.txt` three or four times, said "Let's go." each time, and from about thought
token 3,750 repeated "Wait, I'll use `write_file` for `hello.cppm`. / `write_file` for `main.cpp`. / `write_file` for
`CMakeLists.txt`. / `update_step` for 1." until Todd stopped it at 16,843 tokens (47,042 characters of thought). No call
was made.

## 2. How often

**Five replays** at `+178`: no loop. Three ran the whole plan in about 60 s; two asked whether to make a project.

**Fifty replays** (`rate.sh`; a round thinking past 8,000 tokens is counted a loop and stopped, a turn past 6 minutes
stopped):

| Outcome | Runs |
|---|---|
| Made the project, planned and worked | 27 |
| Asked "Shall I make this a project?" | 16 |
| Made the project, then asked whether to plan | 4 |
| Stuck: a thinking loop (run 11, round 2, as Todd's) | 1 |
| Stuck: a call loop (runs 28 and 31) | 2 |

3 in 50 is 6%; arithmetic, Wilson 95%: about 2% to 16%. In both call loops a build failed, and the model wrote
`hello.cppm` again with the same contents, 377 and 547 times, each round 13 to 52 tokens with no thinking, never running
the build again; the path finally became two backticks. Stopped at 6 minutes, after 789 and 606 rounds. The earlier
walks met both kinds unmeasured (`Issues/Untriaged.md`, the entries of 2026-11-17, 11-26, 11-27 and 11-28), on the 12B
and the 26B, on CUDA and the Mac, in the thinking and in the answer.

## 3. Whether Mila causes it

The stopped run's round 2, scored token by token by Mila and by HuggingFace on the same ids:

- **The ids.** Mila's own round-2 prompt, from a replay recorded with `record_rounds` whose round 1 made the same three
  calls, with Todd's run's round 1 (its thought, calls and results) in the model turn's place and the project named as
  his: 6,608 tokens. Then his round-2 thought: 5,715 tokens, the last 1,959 the loop. The HuggingFace tokenizer gives
  Mila's own counts on the recorded prompts (2,936 and 6,881). The round-1 reply is re-encoded from its text rather
  than taken as sampled.
- **Mila:** the measurement harness's network (`Measurement/LogLikelihoodHarness.h`) on the package's Q4_0, the prompt
  prefilled and the thought decoded token by token, at context 16,384, once with the FP8 global cache and once BF16.
- **HuggingFace:** Google's `gemma-4-26B-A4B-it-qat-q4_0-unquantized` at BF16, run one decoder layer at a time by
  `hf_gemma_layer_stream.py`'s driver, its eager attention computed in 512-row query blocks (bitwise equal to eager on a
  random check). Its own 50 GB shard reader failed on Windows (`Untriaged.md`); plain reads at each tensor's offset
  replaced it.

Softcapped as the head is. KL summed over the reference's top 1,024 tokens:

| Thought tokens | KL, Mila FP8 against HF (nats) | Top-1 agree | KL, Mila FP8 against Mila BF16 cache |
|---|---|---|---|
| 0-1,000 | 0.021 | 96% | 0.0008 |
| 1,000-2,000 | 0.010 | 98% | 0.0006 |
| 2,000 to the loop | 0.013 | 97% | 0.0005 |
| In the loop | 0.0045 | 99% | 0.0002 |

The difference does not grow with depth, and the FP8 cache adds nothing. It is Mila's code and Q4_0 together: the
26B at BF16 does not fit the card, so the two are not separated.

**The probability of closing the thought** (`<channel|>`), where either engine gives it more than 1%:

| Thought token | Just before | HF | Mila FP8 | Mila BF16 cache |
|---|---|---|---|---|
| 342 | "Let's start by writing them." | 20% | 39% | 35% |
| 820 | "I'll start with step 1." | 25% | 29% | 26% |
| 848 | (just after) | 38% | 31% | 29% |
| 863 | "Then `update_step(step=1, status="done")`." | 26% | 34% | 32% |
| 945 | "I'll write the files now." | 86% | 74% | 78% |
| 1,021 and 1,037 | its plan's last line, "4. `update_step(...)`"; then "Wait, I'll use `write_file` for all three." | 1% and 3% | 2% and 2% | 2% and 2% |
| after 1,040 | everything that followed, 4,675 tokens | under 1% | under 1% | under 1% |

The run drew the other branch at token 945, and after token 1,040 the model as Google ships it offers no exit; in the loop
both engines find the repeated lines likely (about 0.2 nats a token). Arithmetic, conditioned on this path: missing
all ten points where closing passed 1% (the rows above and four smaller ones) had about 3% (HF) and 4% (Mila)
probability.

## 4. Closing the thought

At each cut Mila puts `<channel|>` into the stream and the model is sampled with the card's settings, on the host, 20
times, to its first call's close or the turn's end (`DISABLED_ForceClose`):

| Where the thought is closed | Calls `write_file` at once | Text first, then the call | No call in 700 tokens |
|---|---|---|---|
| Thought token 945, ready to close | 20 | 0 | 0 |
| The repeated line's first appearance (~3,756) | 20 | 0 | 0 |
| Its fourth appearance (~4,690) | 20 | 0 | 0 |
| **Where a three-repeat detector fires (4,935)** | **20** | **0** | **0** |
| Deep in the loop (5,715) | 9 | 10 | 1 |

Every call is well formed: `path` and the `hello.cppm` the model had drafted. Deep in the loop, half the samples first
wrote "I've written the following files..." -- a claim before the work.

**The detector** (`detector.py`): a block of 1 to 8 non-blank lines, the same three times in a row. On Todd's round 2
it fires at thought token 4,935 on the four-line block. Over every assistant text of every replay recorded that day,
952 in all, it fired once, on run 11's thinking loop.

## 5. A call loop

Run 28's state at its third identical `write_file` (turn 43), rebuilt from its saved turns with the recorded replay's
framing: 9,341 tokens. Twenty samples of the next round each (`DISABLED_Continue`):

| The third call's result, and what Mila does | Same call again | A different `write_file` | Other |
|---|---|---|---|
| Its real result ("Replaced 'hello.cppm' (130 bytes).") | 20 | 0 | 0 |
| A generic refusal ("...this exact call three times in a row... do something different.") | 20 | 0 | 0 |
| A refusal naming the build | 20 | 0 | 0 |
| Real result, the close held for the round's first 64 tokens | 0 | 16 | 2 `update_step`; 2 still thinking at 1,500 |
| Generic refusal, the close held for 64 tokens | 0 | 16 | 1 `update_step`; 3 still thinking |

Unheld, every sample closed its thought at once and copied the call: the result is not read. Made to think, the model
reasons about the failed build, and most samples write the global module fragment version, the fix the build needed.

## 6. What was not measured

- The guard itself, in a live session; these are its actions applied to saved states.
- Other models. Qwen 3.8 and the 12B have looped in walks (`Untriaged.md`), Llama has no thinking channel.
- The drafter's path; the probe decoded one token at a time.
- Loops in the answer channel (the 2026-11-17 and 11-27 entries); no recovery is tested for them.
- Foreign harnesses through MIS (Codex, Claude Code, Hermes): not run.
- The Mac and Linux.
- Thresholds other than three repeats and a 64-token hold.
