# Sequence Places: agents of different lengths in one network

**Status:** design, 2026-12-25. Nothing in it is built. What is built and measured is a batch whose sequences share one
position (`../../../Direction/DynamicDeployment.md` 14.6).

## 1. Problem

A network built for several sequences runs them all at one position. So the agents of a batch need prompts of one length,
start together, and all take a row of every step until the last is done. Agents doing separate work differ in length, begin
when a master starts them and end when they are finished.

## 2. Terms

- **Place:** one sequence's share of everything the network keeps: its planes of each KV cache, its indexer keys and open
  block, its recurrent state and its convolution rows. A network is built with a fixed number of them, the batch size of its
  build shape. Every place has the full context; pages come later.
- **Row:** what one step runs for one place. A step has as many rows as agents that want a token, and no others: at eight
  rows a step reads 1,864 experts and at four 1,097 (*measured*), so a row for an idle place is paid for.

## 3. A decode step's rows name their place and position on the device

The execution context's decode position (`../../Compute/DecodeGraph.md` 4.1) becomes a table with an entry for each row: its place and
its position. The network writes it before the step, by the same one-thread kernel, whose launch argument is the table.

- A kernel takes row `r`'s inputs and outputs at `r`, its cached state at `place[ r ]`, and its positions from
  `position[ r ]`.
- A batch of one is the table with one entry, place 0. Its launches and its arithmetic are today's.
- Nothing in a launch depends on which places run, so a recorded step replays whichever agents are in it. There is one
  recording for each number of rows, beside today's one for each number of tokens.
- An agent leaves by not being in the next step's table, and one joins by being in it. Neither moves any state.

`setDecodePosition( position )` stays, and writes every entry: row `r` at place `r`, all at `position`. That is what a
network's `decode( input, position )` and an operation's own test use.

On Metal the table is a buffer the same two values are written to, and the kernels index it in the same way.

### 3.1 What changes in each operation

| Operation | Today | Change |
|---|---|---|
| RoPE, the indexer's query rotation | One position | The row's |
| KV cache write, BF16, FP32 and FP8 | Plane `b`, one position | The row's place and position |
| Fused decode attention, one split and several | Plane `b`, one band | The row's place, and a band and split count of its own |
| The gather of a selection | Plane `b`; one count of selected keys, from sequence 0 | The row's place; a count for each row |
| Indexer: compress, open block, score, select | Sequence `b`, one position | The row's place and position |
| DeltaNet recurrence, causal convolution | State `b` | The row's place |
| FP32 decode attention | A matrix product over every plane | 3.2 |
| N-gram embedding | Read on the host, by row | The row's own last tokens |
| Dense products, norms, the experts, the head | By row already | None |

### 3.2 FP32

FP32 decode attention is a cuBLASLt product over all planes in order, which cannot take some places and not others. FP32 is
the reference the tests compare with and no model runs at it, so a network with more than one place uses one plain kernel
instead: a block for each row and KV head, an online softmax over that row's band. A network with one place keeps the product.

## 4. Prefill

### 4.1 One prompt into a place

`prefillFrom` takes a place. A prefill is never recorded, so the place is a launch argument: each operation offsets its state
by it, and the batch size comes from the input, not from the build.

### 4.2 Several prompts in one chunk

Prompts of different lengths, or continued from different positions, run as one chunk `[rows, tokens]`, each row filled from
the left and padded to the longest. The chunk's table adds the number of tokens in each row.

- The padding takes no part in the experts, so it asks for no expert copy. The dense layers do run it.
- Each query attends the positions its own selection names. The selection kernel already takes any row at any position, so
  attention needs no mask for the chunk's shape. Past the padding a selection is empty.
- The recurrence, the convolution's kept rows and the indexer's open block stop at the row's length.
- The logits returned are each row's last token's.

Eight prompts of 1,024 tokens take 2.15 s together, and 0.50 s each alone (*measured*), so sharing saves nearly half.

## 5. The network

- `decode( input, rows )`: `input` is `[rows, 1]`, and each entry gives a row's place and position.
- The cached length, the saved positions, the rewind and the saved state are each a place's.
- An agent that ends frees its place. The next prefill at that place from position 0 begins a new sequence, as it does today.
- Decodes of several tokens in a row, and drafts, stay with one sequence. Whether a batch should draft is open (section 8).

## 6. Expert copies in the caches' empty rows

Copies of Qwen 4's experts live past the rows a conversation has claimed, at the same row numbers in every plane. The claim
becomes the longest of the live agents'. That is safe for every agent, and with agents of different lengths it leaves the
shorter ones' rows unused. A claim for each place would use them; it is built only if a measurement says it pays.

## 7. Phases

| Phase | What | Gate |
|---|---|---|
| A | Decode with a place and a position for each row, and a prefill into one place, for Qwen 4 on CUDA | At FP32 agents of different lengths, joining and leaving, have the logits they have alone. Replayed steps equal called ones when the agents change between them. One conversation keeps its tokens, its rate and its time to first token |
| B | Several prompts in one chunk (4.2) | At FP32 each prompt's logits and the tokens after it are what it has alone. Timed against one prompt after another |
| C | State saved, restored and rewound for a place | A place put back goes on as if it had not stopped, with other agents run in between |
| D | Gemma, Llama and Qwen on CUDA; all four on Metal | The same tests. Gemma's sliding layers wrap each row's own position |

Built in the order A, C, B, D. C comes before B because the scheduler (`../../../Agents/Scheduler.md`) parks a place to give it to
another agent. It is not done until D is.

## 8. Open

- Drafting in a batch. A drafted round is up to 7 rows for one agent, and the dense products take 8 rows at a time.
- More than 8 rows. `Linear::decode` takes 8, so more is several calls; the width at which that still pays is not measured.
- Who chooses the agents of each step, and when a prefill interrupts them, is the scheduler's, above the network
  (`../../../Agents/Scheduler.md`, draft).

## 9. Alternatives

- **Run every place every step, and drop the idle rows' output.** No table of places, but an idle agent costs what a live one
  does (section 2).
- **Move the live agents' state together when one leaves.** The kernels keep plane `b`, but an agent's whole state is
  copied, its KV rows, indexer keys and recurrent state, each time another ends.
- **Pack the prompts of a chunk end to end instead of padding them.** No padding for the dense layers to run, but the
  recurrence, the convolution, the indexer and the attention all need segments inside a row. Padding changes fewer kernels.
  To come back to if the padding is measured to cost.
