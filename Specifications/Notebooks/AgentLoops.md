# Agent loops: how often Gemma 4 26B-A4B gets stuck, whether Mila causes it, and what gets it out

Evidence for `Agents/RepetitionGuard.md`, measured on the evening of 2026-12-01 on `0.21.0-dev+178`. Scripts, ids and results are in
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

## 7. Phase 0: the detectors over every recorded conversation

`Agents/RepetitionGuard.md` phase 0, 2026-12-05: scripts only, in `D:\Claude\phase0` (`phase0.py`, `cycles.py`,
`nucleus.py`, `results.json`), no library code.

**The corpus.** Every saved Mila Assistant conversation: the replays of 2026-12-01 (`D:\Claude\replay`), the walks
(`D:\Claude\helloworld`), `Data\TestUser`, and Todd's own conversations folder, read in place and only for this. 152
files, 95 once copies are set aside; 1,515 assistant texts, 1,291 of thinking and 224 of answer, 40 of the answers
holding code. **Every one is Gemma 4 26B-A4B on Windows**: the 12B's and Qwen 3.8's loops in the walks, and the Mac's
of 2026-11-17, are not in saved conversations, so the corpus cannot speak for them. A saved conversation also does not
hold what compaction replaced: walk 11's 863 calls are only in its log (`walk11.log`).

**Repeated lines (4.1), as specified.** Fires on 5 texts, every one a thinking loop, and on nothing else -- none of the
40 answers with code, no answer at all:

| Conversation | Thinking, tokens | Fires at token | Block | The line |
|---|---|---|---|---|
| Replay 11 (stopped by the harness at 8,000) | 8,001 | 6,658 | 4 lines | "Next step: Create the `main.cpp` file." |
| Walk of 2026-11-27 | 70,099 | 1,324 | 2 | "Actually, I'll call `update_step` for all 4." (3,974 times) |
| Walk 10, 2026-11-28 | 27,100 | 1,694 | 8 | "I'll mark 6 as done." (751 times) |
| Todd's run of 2026-12-01, round 2 | 14,622 | 4,935 | 4 | "`write_file` for `main.cpp`." |
| The same conversation, a later round | 57,336 | 2,579 | 3 | "Actually, I'll do it." (1,037 times) |

The last was not known before: a second thinking loop in Todd's HelloWorld conversation, 57,336 tokens, after the one
he stopped. Every other text of thinking is at most 2,730 tokens.

**Repeated calls (4.2), as specified.** Fires on 3 responses: replays 28 and 31 (the known call loops) and replay 38,
not counted stuck in section 2, which made the same failing `edit_file` 11 times in a row ("old_text and new_text are
the same"), thinking nothing, and then broke out by itself; the rule fires at its third. It leaves alone replay
`rec-1`'s five `cmake --build` calls, which came between edits. **It misses walk 11**, for two reasons at once: the
loop is a cycle of three rounds (`update_step`, `write_file` of `.git/COMMIT_EDITMSG`, `git commit --amend`), and the
amend's result carries a new commit hash each time.

**Repeated calls, broadened** (`cycles.py`): a cycle of 1 to 4 rounds whose calls repeat exactly three times in a row,
with at least one call of the cycle returning the same result each time. The same three responses, nothing new, and
walk 11 at its round 34 of 874.

**A length rule** (De Negri et al.). Its threshold at no false alarm on this corpus is the longest thinking that was
not a loop, 2,730 tokens, and every loop's thinking ran past 8,000. Set there, it fires before the line rule in 2 of the
5 loops (replay 11; Todd's round 2, where it fires at token 2,731, during the redrafting before the exact repeats
began) and after it in 3. So neither rule is earlier everywhere; the line rule reads what the model wrote and the
length rule reads one task's habits -- all of the corpus is HelloWorld-sized work, and a model thinking hard on a
harder task passes 2,730 rightly.

**The nucleus inside a loop** (Chen and Wang), on the saved distributions of section 3, with the card's sampling
(temperature 1.0, top-k 64, top-p 0.95):

| | Thought before the loop (3,756 tokens) | In the loop (1,958 tokens) |
|---|---|---|
| One token left in the nucleus, HF | 60.5% | 79.0% |
| One token left in the nucleus, Mila FP8 | 59.8% | 78.2% |
| Mean chance of drawing the token drawn, HF / Mila | 0.816 / 0.815 | 0.907 / 0.904 |

The chance of drawing each next 54 tokens (the loop's period) exactly as drawn is near 0 for its first 19 periods,
then 0.08, 0.16, 0.52, 0.83, 0.95 and 1.00 from about thought token 4,940 on: the loop locks, and from there the card's
sampling cannot leave it. The line rule fires at token 4,935, where the lock begins.

**Compaction** (Chen et al.): not measurable here. The corpus holds one compaction, walk 11's at round 869, after which
the loop ended; one event gives no rate.

**What a response uses when nothing goes wrong**, for the limits of `ToolCalling.md` 4: the 53 replays not stopped
(`D:\Claude\replay\results.jsonl`; those that only asked a question included, which pulls the medians down):

| | Median | 90th percentile | Most |
|---|---|---|---|
| Rounds in the response | 18 | 27 | 39 |
| Tokens generated in the response | 3,932 | 6,017 | 7,298 |
| Tokens of its largest round | 1,595 | 2,481 | 2,852 |
| Seconds, RTX 5060 Ti | 45 | 65 | 77 |

A nine-step HelloWorld plan takes 20 to 30 rounds; a file's contents are generated tokens, so a larger project spends
more of them without anything going wrong.

**Not measured (phase 0):** 4.3's first signal, a tool named over and over in thinking without a call. The length rule covers
the one span it was meant for (Todd's round 2 before the repeats).

## 8. Phase 1: the line watch and the close, live

`Agents/RepetitionGuard.md` phase 1, 2026-12-05, built in `x64-claude-verify` (every target, the commit checks on):
Todd's message replayed through Mila Assistant's session as in section 2 (`replay.mjs`, label `p1`), the RTX 5060
Ti, Gemma 4 26B-A4B at its card's sampling. After each run `check.py` stopped the batch on a failure the design did not
cover. The build differs from section 2's `+178` in more than the guard -- Mila Assistant's prompts and the commands
of `+179` -- so the first two columns compare builds as well as the guard. Outcomes sorted by `summary.py`, which
gives section 2's count of its fifty exactly:

| Outcome | `+178`, no guard (50) | Phase 1 (48) |
|---|---|---|
| Made the project, planned and worked | 27 | 38 |
| Asked whether to make a project | 16 | 3 |
| Made the project, asked whether to plan | 4 | 4 |
| Reply ended by the guard | -- | 2 |
| Stuck: thinking loop past 8,000 tokens | 1 | 1 |
| Stuck: call loop past 6 minutes | 2 | 0 |

The fall in asking is the build's, not the guard's: the guard acted in 3 runs. The batch stopped itself at run 48.

**No false alarm.** Every one of the guard's 7 actions, read in the saved thinking, was on a loop.

**A closed thought does not stay mended.** Runs 21 and 25 looped in round 2 or 3 as Todd's run did (4,789 and 3,396
tokens), and closing the thought gave good calls at once -- three files written, a folder listed. But the next rounds
looped again within 150 to 650 tokens, in the same words ("Actually, I'll do it. / Wait, I'll do it. / One more
thing: I'll do it."), and the third loop ended the reply: two plan steps done in one, two files written in the other.
Those rounds read the looping text just before they think. This is what the cut of 5.1 is built to test.

**A cycle of ten lines.** Run 48 looped 8,000 tokens in its round 4 alternating two wordings of one line ("Wait, I'll
also `list_folder` to check." and "... in my response.") within a ten-line cycle, which a largest block of 8 cannot
see; it had had a thought closed in round 3. With a largest block of 16 the watch fires at character 6,380 of 21,104,
and over all 2,470 texts of the 143 saved conversations it fires nowhere else (`D:\Claude\phase0\blocks.py`). Built
at 16 for phase 2.

**The tests.** The watch's tests, the reply reader's and the agent's pass (74 of 76, the two Llama tests skipping
without Llama's weights). In phase 2's build, `GemmaDraftModelCudaTests.Gemma4_12B_GreedyGenerationIsUnchanged`
fails unpinned and on the RTX 4070 and passes pinned to the 5060 Ti: the open item in `BACKLOG.md`, *Gemma 4 12B's
greedy reply changes early with its drafter on the RTX 4070*, not this change.

## 9. Phase 2: the held close, and the cut, live

2026-12-05, the same setup as section 8. Two builds of every target, both with the largest block at 16 and silent
recoveries: `p2a` as phase 2 was written, `p2b` with the cut of `RepetitionGuard.md` 5.1 under test. The unit, sampler
and agent tests pass in both (89, and 120 with the agent's). The batches ran on after a failure the design did not
cover and flagged it (`NOSTOP`), so each is fifty runs.

**How far each run got**, read from its project folder (`done.py`), since the model often leaves its plan's steps
unmarked while saying the work is done: finished is a program built, and a commit made or the person's git name and
email asked for, as `+179` asks.

| Outcome | `+178`, no guard (50) | Phase 1 (48) | Phase 2 (50) | Phase 2, cut (50) |
|---|---|---|---|---|
| Finished | 20 | 18 | 22 | 20 |
| Built, stopped before the commit | 5 | 15 | 5 | 11 |
| Stopped before building | 6 | 9 | 14 | 11 |
| Asked before making a project | 16 | 3 | 8 | 5 |
| Reply ended by the guard | -- | 2 | 0 | 2 |
| Stuck in a loop | 3 | 1 | 1 | 1 |

**Loops.** Thinking loops: 1, 3, 3 and 2 runs. Call loops: 2 at `+178`, none in the 148 guarded runs -- so the held
close of 5.2 never acted live, and rests on its tests and section 5's saved states. The guard's 15 actions in the
three batches were all on repeated text: sentences ("Let's go.", "Actually, I'll do it."), and in `p2a` runs 9 and 32
the same code drafted again and again. No false alarm.

**The cut** cannot be judged on two runs a side. Without it (`p1` runs 21, 25, 48), a loop came back the very next
round; in `p2a` runs 9 and 32 the reply stopped soon after the close, before any second loop. With it (`p2b` runs 17
and 39), the next loop came four or five rounds later, and the third ended the reply in both. A hint that the cut
delays the return, not that it prevents it.

**Two failures the design does not cover**, both on the same step -- listing CMake's files for `.gitignore`:

- `p2a` run 3: a counting loop in the thinking, `CMakeFiles/CMakeTargetFiles.dat.stubs540`, `...541`, ... -- 590
  lines, no two the same. Read with every run of digits as one, the lines repeat: over all 2,500 texts of the saved
  conversations such a rule fires beyond the exact watch on two counted plans at 3 repeats, one at 5, and at 8 only on
  this loop, at character 912 of 23,768 (`D:\Claude\phase0\counting.py`).
- `p2b` run 37: the same list degenerated inside a `write_file` call's arguments, one line
  (`CMakeFiles/CMakeVariableError-in-process.cmake`) written for 37,509 tokens until the six-minute limit, the call
  never closed. The watch never reads arguments. Across the 6,023 calls of the 243 saved conversations no argument
  repeats a line more than twice in a row, exact or with digits as one.

**The larger failure is not a loop: a turn that ends saying nothing.** Runs that end on a round with no reply and no
call: 5, 8, 12 and 11. The model writes its intention in its thought and ends its turn, nine times in ten straight
after an `edit_file` result:

> "Edited 'hello.cppm'. Lines 1 to 8 now read: ..." -- thought: "Now I'll try to build again." -- end of turn.

Most of the "stopped before building" rows are these. The rise from 5 is within chance at these counts, and the guard
acted in none of them.

**Not measured:** the held close live (no call loop came); the cut beyond two runs a side; the 12B, Qwen 3.8, the Mac
and Linux.

## 10. The name and email given by the app, and the 12B

2026-12-05, phase 2 with the cut on, after the git sentence left the prompt and Mila Assistant began giving git the
person's name and email (`ContainedPrograms.md` 5). Fifty runs on the 26B (`p3a`), then fifty on Gemma 4 12B Q4_0
(`p3b`), installed from the local hub into a store of its own. The 12B is not an agentic model, so it loaded at its
full 262,144 tokens, not at 64K.

| Outcome | 26B (50) | 12B (50) |
|---|---|---|
| Finished: built and committed | 16 | 19 |
| Built, stopped before the commit | 8 | 1 |
| Stopped before building | 10 | 3 |
| Asked before making a project | 14 | 9 |
| Reply ended by the guard | 2 | 1 |
| Stuck until the six-minute limit | 0 | 17 |

No run asked for a name or email. Every commit made (16 and 21) used the one the app gave.

**The turn that ends saying nothing is not the git sentence.** Of the runs that made a project, 2 of 34 at `+178`,
then 5 of 45, 11 of 42 and 8 of 45 in phases 1 and 2, and 8 of 36 here, with the sentence gone. Its rise from `+178` is
the guard's or chance's (p about 0.06, section 9), not the prompt's. The 12B never did it: 0 of 41.

**The 12B's failure is a round that runs away.** In 16 of its 17 stuck runs the last round went on for 7,969 to
16,324 tokens until the six-minute limit cut it off, while the run's whole thinking came to 5,000 to 21,000 characters.
So most of each runaway round was not thinking. It was the reply or a call's arguments, which the watch does not read:
`p2b` run 37's failure, now the 12B's usual one. What the runaway text is cannot be seen here, since a cut-off round's
text is not kept.

**And a call loop the rule did not see.** `p3b` run 12 called `cmake --build build` 202 times in a row with nothing
else, and the guard never acted. By 4.2, at least one of each three results must therefore have differed. The run was
cut off before its conversation was saved, so its results are lost. The configure step had chosen NMake.

**Not measured:** what the runaway rounds hold, and run 12's results -- both need runs that keep a cut-off round's
text and the results; the 12B at 64K; Qwen 3.8, the Mac and Linux.

## 11. Three other harnesses on the same model, through MIS

2026-12-05, after section 10, Todd's message given to three agent harnesses at their latest versions, each driving
MIS from the checkout (the `+179` binding) serving the same 26B on the same card, at 75,776 tokens with the FP8
cache, as Mila Assistant loads it. Fifty runs each, one at a time, each with a fresh home of its own (no memory or
settings carried over), an empty folder and the same six-minute limit. Thinking was on in every round of all three.
Scripts are in `D:\Claude\hermes` and `D:\Claude\wsl`. The runs themselves are kept in `D:\Claude\hermes\runs` and in WSL at
`~/harness/runs`.

- **Hermes Agent** v0.23.6 on Windows, at its defaults, OpenAI protocol, the VS x64 tools on PATH (`h1`).
- **Codex CLI** 0.174.0 in WSL (Ubuntu-Dev, Clang 21 and 22, GCC 15, CMake 4.2, Ninja), `codex exec` in its
  workspace-write sandbox with approvals refused, OpenAI Responses protocol (`c1`).
- **Claude Code** 2.1.337 in WSL, `-p` with permissions bypassed, Anthropic protocol (`a1`). It needed
  `CLAUDE_CODE_EFFORT_LEVEL=unset`, since MIS refuses the effort it sends otherwise (`Issues/Untriaged.md`).

| | Mila Assistant (`p3a`) | Hermes | Codex | Claude Code |
|---|---|---|---|---|
| Built a program | 24 | 43 | 48 | 39 |
| Built nothing, then answered | 10 stopped before building | 6 | 2 | 11 |
| Asked before making a project | 14 | 0 | 0 | 0 |
| Reply ended by the guard | 2 | -- | -- | -- |
| Ended on a call that did not parse | 8 (section 12) | 1 | 0 | 0 |
| Stuck until the limit | 0 | 0 | 0 | 0 |
| Ended saying nothing, of those that started work | 8 of 36, the same 8 | 0 of 50 | 0 of 50 | 0 of 50 |

The last two rows overlap the others: an Assistant run that ended on a call that did not parse is also counted where
it stopped. As first written this table had 0 there; section 12 found the 8 were all calls that did not parse.

Rounds per run, median: Hermes 17, Codex 13, Claude Code about 15 calls. Runs took about a minute each. No harness
made the same call three times in a row except Claude Code (5 runs, a `Write` or `Edit` retried after a failure).
Commits were made only by Claude Code, twice; none of the three was asked for one.

**What this says.** On the same weights, cache, context and card, the three harnesses never ended a turn saying
nothing, never looped and never stopped mid-task. Mila Assistant did all three. The model alone does not explain the
Assistant's failures.

**What it does not say.** The tasks differ: the Assistant names the chat, makes a project, proposes and updates a
plan and commits. Its prompt is not the longer one, as this section first said without measuring: 2,936 tokens with
its tools at the first round and about 4,100 once the project is made, against Claude Code's 11,057 at its first
request and Hermes's 2,700 to 7,000 of instructions before its tools (Codex's not measured). What is longer is what it
asks: the steps it sets out for the model to take. Each harness is told to act, and none is asked to plan or commit. The Assistant's runs go through the `Mila::Agents` loop in-process; the harnesses' runs go through
MIS. Each harness's sampling was not checked against the card's. The next step separates these: the Assistant's
prompt and tools given to a harness, or a harness's prompt given to the Assistant.

**Two MIS findings on the way** (`Issues/Untriaged.md`): Claude Code's effort refusal, and a Gemma call that does
not parse reaching an OpenAI client as text with the template's call markup (`h1-28`).

## 12. The turn that ends saying nothing is a call that does not parse

2026-12-06, to test the path before the task: whether the prompt the agent builds round by round, continuing from
what the model generated, differs from the one a server renders fresh from the messages a client sends back. Fifty
more replays at `+179` with the round record on (`r4`), so each round's prompt is kept as the model read it. 8 of 38
runs that made a project ended "saying nothing", as in `p3a` (8 of 36). Scripts are in `D:\Claude\pathcheck`.

**The path is not it.** The final round's prompt, rebuilt from the record, against the same conversation rendered by
Gemma 4's reference template (`Apps/Server/tests/reference`), with the reasoning of the response's rounds kept as the
template keeps it: the only difference is the newline the template puts before each `<channel|>`, where the model
wrote none. Sampled 10 times each through MIS's raw completions at the round's own sampling (temperature 1, top-k 64,
top-p 0.95), the two prompts failed alike, 40 and 30 of 70.

**The ending is a call.** The model's last reply in 7 of the 8 was

```
Now I'll try to build again.<channel|><|tool_call>call:cmake --build build<|"|>}<tool_call|>
```

the command written where the tool's name goes, and a string closed that was never opened. It does not parse, the
agent reports it (`AgentEvent::Kind::MalformedToolCall`; the Assistant shows "tool call not understood") and ends the
response, so the turn ends with nothing said and the build unfinished. The eighth (`r4-25`) wrote its final answer
inside its thought; sampled again it answered in words 9 of 10 times. The batches' logs show the same call in every
earlier batch: of the runs that ended on a call that did not parse (2, 5, 10, 9, 8, 2 and 7 in `rate`, `p1`, `p2a`,
`p2b`, `p3a`, `p3b`, `r4`), all but three were `call:cmake...`. So the "turn that ends saying nothing" of sections 8
to 11, and the cover proposed for it (hold the end of the turn and generate again), were aimed at the wrong failure:
the turn did not end with nothing, the agent ended it on a call it could not read. Section 11's table is corrected.

**The trigger is the Assistant's own line.** Every failing prompt's last result is a failed `cmake --build build`,
and on Windows the command's script ends its standard error with "Stopped: \`cmake --build build\` exited with code
1, so nothing after it ran." -- the result's last line before its string closes with `<|"|>}`, which is what the
malformed call copies. The same seven rounds, 20 samples each through MIS:

| The last result's "Stopped" line | Calls that did not parse |
|---|---|
| As the Assistant writes it | 75 of 140 |
| Taken from the last result | 7 of 140 |
| Taken from every result | 3 of 140 |
| Worded as the zsh script writes it ("Stopped: line 1 exited ...") | 12 of 140 |
| Moved to the top of its result, after "Exit code" | 10 of 140 |

A rate per round, at rounds chosen because they failed: it says what the line does there, not how often a run fails.
Earlier in the same runs the model's `run_command` calls were well formed.

**What this changes in section 11.** The three harnesses never met the line, and their 0 of 150 endings saying
nothing set against the Assistant's 8 is the difference it explains. Whether the rest of the gap (built 24 against
39 to 48) closes with it is not known until a batch runs with the line changed.

**Not measured:** a run with the line changed (whether runs then finish); the Mac and Linux, whose line names a
line number, not the command; Qwen 3.8 and the 12B at these rounds; whether `r4-25`'s answer in the thought recurs.
Both findings are in `Issues/Untriaged.md`: the line, and the agent ending the response on a call that does not parse
without telling the model.

## 13. The line gone, the call answered, and no plan set out

2026-12-06, Todd's three changes in one batch (`f1`), 50 replays with the round record on: the command scripts add
nothing to what a run writes (`ContainedPrograms.md` 5); the agent answers a call that does not parse
(`ToolCalling.md` 4); and the prompt no longer sets out the steps of new software -- CMake, `git init`, build, run, the
first commit -- nor does a finished plan's result ask for the first commit (`ContainedPrograms.md` 5, Todd: the
intelligence is in the models, the person and the agents). One batch for the three, not one each, to save an hour
(Todd at his desk); what that costs is below.

| Outcome | `p3a` | `r4` | `f1` |
|---|---|---|---|
| Built and committed | 16 | 19 | 0 |
| Built, no commit | 8 | 6 | 26 |
| Made a project, did not build | 10 | 10 | 12 |
| Asked before making a project | 14 | 12 | 10 |
| Reply ended by the guard | 2 | 3 | 1 |
| Stuck until the limit | 0 | 0 | 1 |
| Ended on a call that did not parse | 8 | 7 | 0 |
| Of those that started work, ended saying nothing | 8 of 36 | 8 of 38 | 0 of 40 |

**The calls.** Two runs wrote a call that did not parse; both were answered and both went on to build. None ended on
one. The rate fell too, from 7 or 8 runs to 2, as the sampling of section 12 said it would without the line.

**The builds did not rise,** 26 of 40 against 25 of 38, because the failures changed. In `r4` the runs that did not
build had tried and been cut off by the call; in `f1`, of the 12, eight planned only to write the files and "provide
the commands to compile", ran no command and said they were done; four made the project and then asked whether the
person would like a plan, which the prompt says not to do in the reply that made the project. With no steps set out,
the 26B read "start a project" as "write its files". Which change did what cannot be separated in one batch: the
answered calls would have added about 8 builds by section 12, and the prompt's missing steps took about as many away.

**No plan named git** (0 of 35, against 35 of 35 in `r4`), and no run started a repository. The model does not choose
git for HelloWorld unasked. Under Todd's decision that is the model's and the person's to choose; it is recorded here
as what the model does, not as a failure.

**The stuck run is the plan's bookkeeping.** `f1-46` proposed three steps, was approved, and thought for 8,000 tokens
in round 2 without a call: "I'll use `update_step` for step 1, 2, and 3. Wait, I'll call them. ... One more thing ...
Let's go." Lines that vary, so the watch's block rule did not see it. It dithers over the plan's protocol -- which
step to mark, the note to write, the result's "step 1 is in progress" against "start it now" -- not over the work.

**Not measured:** each change alone; the 12B and Qwen; the Mac and Linux, whose scripts changed the same way.
