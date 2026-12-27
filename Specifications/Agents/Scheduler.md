# Scheduler: many conversations over one model

**Status:** draft, 2026-12-25. Nothing in it is built. Each statement is *decided*, *current thinking*, *proposed* or
*open*. The layer below it is `../Dnn/Quantization/KvCache/SequencePlaces.md`; why a batch at all is `../Direction/DynamicDeployment.md`.

## 1. Problem

A network can run several conversations in one step, and eight agents in a batch write about twice what they write in turns
(*measured*, `../Direction/DynamicDeployment.md` 14.6). Nothing chooses who is in the step:

- **Mila Assistant's agents take turns.** `SharedModel` gives the device to one generation at a time, the master's first
  (`../Apps/Assistant/AssistantMasterSession.md` 8.3).
- **The inference server runs one request at a time,** over one cached conversation. A second request waits for the first
  reply to end, and two conversations that alternate each read their whole prompt again past the start they share
  (`../Dnn/Core/Generation/PromptCaching.md` 3).

## 2. What is settled so far

1. **A scheduler is a component of `Mila::Agents`,** and both the inference server and Mila Assistant send their work through
   it to the batched models API (*decided*).
2. **The inference server has no opinion** (*decided*). It serves whatever external harnesses send to its OpenAI and
   Anthropic endpoints, and does not guess who is calling or which request matters more.
3. **A priority queue** (*current thinking*). The master can always get a seat in the batch, and each agent has a priority
   value of its own.
4. **When the person needs the master, it has the whole device** (*decided* 2026-12-26). Agents on that device are preempted, and
   go on when it is done. The least latency for the person always comes first. Agents on another device go on working.
5. **The library has no opinion on who matters, and each program brings its own** (*decided* 2026-12-26). The library holds
   conversations, switches between them and respects the priority it is given. Mila Assistant puts the person first, the
   inference server treats every request alike, and a developer's program decides for itself. What a design here gives one of
   them it gives all three. Between programs a device has one owner (`../Deployment/Deployment.md` 12.12), so a scheduler never shares
   its device with another program's unless the owner chose to.
6. **Agents add at most 50 ms to the master's first token** (*decided* 2026-12-26, a starting value). It is judged by the worst case,
   not the average (section 6.2).

## 3. Terms

- **Program:** what uses the scheduler: the inference server, Mila Assistant, Chat, a developer's own.
- **Seat:** one conversation's standing at the model, with its priority. `SharedModel::Seat` today.
- **Place:** a conversation's share of the device's state. There is a fixed number, each with the full context the model was
  loaded for (`../Dnn/Quantization/KvCache/SequencePlaces.md` 2).
- **Row:** what one step runs for one place. A seat has a row only in the steps it takes part in.
- **Parked:** a conversation whose state is in host memory and not at a place (`../Apps/Assistant/AssistantMasterSession.md` 8.2).

## 4. The parts (*proposed*)

| Part | Where | What it does |
|---|---|---|
| The model | `Mila::Dnn` | Runs a prefill chunk or a decode step for the places it is told, samples, parks and restores a place. Keeps the decode loop, and asks what is next between steps |
| `Scheduler` | `Mila::Agents`, new | Decides: who gets a place, whose prompt is read, who steps, who waits, who is parked. Holds no model and calls no device |
| `SharedModel` | `Mila::Agents`, as today | Holds the opened model, its seats, the one thread that generates and a queue of tokens for each seat. Carries out what the scheduler decides |
| The program | An app, or a developer's | Makes the choices: how many places, each seat's priority |

- **The scheduler carries out choices and makes none of its own.** It has no default that favours a kind of program.
- **It works in tokens.** It knows no messages, tools or templates, so a program that is not an agent can use it, as the
  inference server does.
- **It decides without a device,** so its rules are tested as plain functions of the seats, the places and what has just run.
- **One for each loaded model.** A master on one card and its agents on another are two, and neither waits for the other.
  Which model an agent goes to is deployment's to decide (`../Direction/DynamicDeployment.md` 4.3).
- **`Agent` keeps its calls.** `Seat::generate` still blocks its caller and hands it the tokens on the caller's own thread.
  A program with one conversation has one seat, and runs as it does today, draft head included.

**The model asks, as it does today.** A generation already asks a `GenerationPause` between decode steps, draft rounds and
prefill chunks whether to give way. The batched loop asks in the same spots, and the answer is one of:

- read this prompt's next chunk into this place;
- decode one token for these places;
- run a drafted round for this place, when it is the only one;
- park this place, or restore this state into it;
- wait, when nothing has work.

## 5. A request's path (*proposed*)

1. **It gets a place.** The first of these that applies:
   - the place that already holds its conversation;
   - the free place or parked state whose tokens match most of its prompt, as far as the family can resume from there
     (`PromptPrefixReuse`: any position, or only a saved one);
   - an empty place;
   - the free place used longest ago, whose conversation is parked;
   - the place of the running seat with the lowest priority, if that is lower than its own;
   - otherwise it waits.
2. **Its prompt is read,** a chunk at a time, past the tokens the place already holds.
3. **It joins the next step** with its own sampling settings, random stream, held token, stop tokens and token limit.
4. **Its tokens go to its own queue,** and its reader takes them from there. A seat whose reader is more than a step behind
   sits out steps until it catches up. A slow reader so holds up nobody else, and a stop asked for on a token's text takes
   effect as soon as it does today.
5. **It ends,** and its place becomes free but keeps its state, for the conversation's next prompt. A free place is given
   away only when another conversation needs it.

A place is *free* when no reply is running at it. When a prompt goes on from only part of what a free place holds, as another
agent's first prompt does, the whole is parked first, so the conversation that was there loses nothing. A seat is told how
many of its prompt's tokens were reused, as today.

### 5.1 The inference server's requests

The server keeps nothing between requests, and does not need to.

- **A reply finds its agent by its connection.** Each of a harness's agents sends a request of its own and reads the reply from
  that request. So each request takes a seat for as long as its reply runs, and the scheduler never learns which agent it was.
- **A conversation finds its place by its tokens.** Every request carries the whole conversation, so its next request begins
  with what a place or a parked state already holds. A wrong guess costs time and never changes whose reply it is.
- **Agents that start alike** have the same system prompt and tools. Until they part, any of their free places serves as a start.
  A place with a reply running is not shared, so a second agent sent at the same moment reads the start itself (section 10, 4).
- **A harness's system prompt and tools are kept** (`GenerateParams::shared_prefix`), which the server does not ask for today.
  Reading them again at each task's start is most of what the model reads there now (`../Dnn/Core/Generation/PromptCaching.md` 6, *measured*).
- **A client that leaves** has its reply stopped, as today, and its place is free.
- **A request waiting for a place** has its stream open and is sent keepalives, as one waiting for its turn is today.

## 6. Priority (*current thinking*, the rules *proposed*)

- **A number for each seat; higher goes first.** It replaces `TurnPriority::First` and `WhenIdle`.
- **It orders three things:** who gets a place, whose prompt is read next, and who is in a step when more want one than its
  eight rows.
- **A higher seat takes a place from the lowest** when none is free. That conversation is parked at the next pause point, and
  goes on later as if it had not stopped.
- **Equal seats go in the order they arrived,** and never take a place from each other.
- **It can change while a seat runs.** Mila Assistant could raise the agent of the project the person has in focus.
- **A seat can keep its place.** The master's is never given away, idle or not, so its next reply starts with no restore. The
  cost is one place fewer for agents.
- **Strict, with no ageing.** A low seat waits as long as higher ones have work. That suits a few agents started by one
  master. It changes only if an agent is seen to starve.

**The master is never in a step with agents** (2.4). It runs alone, so it keeps its draft head and its rate, and a batch holds only
agents.

### 6.1 Prompts beside replies

A 4,096-token chunk of Qwen 4 takes about 1.1 s (*arithmetic*, from 60,901 tokens in 16.5 s), where a decode step for
four to eight agents takes 25 to 40 ms (*measured*). So one long prompt could hold up every reply.

- **A higher seat's prompt is read at once,** and lower seats' replies pause while it is.
- **A lower seat's prompt waits** until no higher seat is replying.
- **Between equals they alternate:** a chunk, then decode steps for about as long as the chunk took. Neither stops, and both
  run at about half their speed. The share is to be measured.

### 6.2 Giving way to the master (*proposed*, for 2.4 and 2.6)

- **The master is needed** from the person's message until its reply ends, its tool calls included. A master that waits for its
  agents is not needed, and they have the device. So one rule serves both modes: with the person away, the master is seldom
  needed.
- **Its state stays on the device,** so its reply starts with no restore. Turns as built save the worker's state and restore the
  master's first, which misses the bar: a message sent while a worker generates has its first token 109 ms later on Gemma 4 26B-A4B
  and 123 on the 12B than with the master's state in place (*measured* 2026-12-14,
  `../Apps/Assistant/AssistantMasterSession.md` 8.4). Qwen 4 is not measured. So the bar needs a place for the master beside the agents'
  (`../Dnn/Quantization/KvCache/SequencePlaces.md`).
- **Agents give way between layers, not only between chunks.** A 4,096-token chunk takes about 1.1 s (6.1). Smaller chunks do not
  help in proportion: of the 0.52 s a 1,023-token prompt takes, 0.42 is copies of expert stacks (*measured*,
  `../Direction/DynamicDeployment.md` 14.6). A stop between two of the 40 layers comes within about 30 ms (*arithmetic*, 1.1 s over
  40). What the stopped chunk had done is dropped and read again, so the place must go back to where it was before the chunk, its
  recurrent state included. How many launches may be queued ahead on the device bounds the wait too.
- **Where preempted agents are kept:** in host memory while the person is there, which leaves the master its context, and at places
  on the device while the person is away. Copying them out must not hold up the master's first token.
- **The master never waits for what an agent holds,** such as a file, a history or a running command. Priority on the device does not
  give it that.
- **Measured** as the time to the master's first token with agents decoding, and with agents reading a long prompt, against the same
  message with none, the worst of many.

## 7. What each program sets

| | Inference server | Mila Assistant | One conversation |
|---|---|---|---|
| Priority | The same for every request, so arrival order | The master highest and keeping its place; agents below, each its own | One seat |
| Places | A setting, 1 unless whoever runs the server says otherwise | Deployment's choice | 1 |
| More work than places | Waits; never refused for that | Waits or is parked, by priority | - |

**Places trade against context,** while each place has a fixed cache. The same memory is one conversation at 262,144 tokens,
two at 131,072, four at 65,536 or eight at 32,768. So the server's setting belongs to whoever runs it, and its default keeps
the context a harness gets today. Even at one place, conversations that alternate are parked and restored in place of read
again: a restore costs 0.07% to 3% of the prefill it replaces (*measured*, `../Apps/Assistant/AssistantMasterSession.md` 8.4).

A long master beside short agents on one card needs places of different lengths, which is what paging gives.

## 8. What it needs from below

| Needed | Where it is designed | State |
|---|---|---|
| A place and a position for each row | `../Dnn/Quantization/KvCache/SequencePlaces.md` 3, phase A | Designed |
| Parking and restoring one place | The same, phase C | Built for a whole model only |
| Sampling settings, held token and penalty for each row | `../Dnn/Samplers/TokenSampling.md` | Not designed. Rows are sampled together today, with one setting for all |
| The draft head's cache kept up through batched steps, so a conversation left alone drafts again | `../Dnn/Models/Qwen4/Qwen4-MoE.md` 9, decision 7 | Not designed. It is one row behind its model's, and every pass has to feed it. The master does not need it, since it is never in a batch (6) |
| The number of places in a deployment request, priced by the planner | `../Deployment/Deployment.md` 2 | Batch is fixed at 1 |
| A budget for parked states | `../Deployment/Deployment.md` | The planner does not count them |
| `SharedModel` in Python, C and .NET | `Lib/Bindings` | The server uses a session class for each family |

**Host memory is short for parked states.** Qwen 4 pins 10.6 GB on the development machine and leaves about 5.2, a dozen
conversations of 32,768 tokens (*arithmetic*, `../Direction/DynamicDeployment.md` 14.4 and 9.14). When the budget is full,
the state used longest ago is dropped, and its conversation reads its prompt again.

## 9. Phases (*proposed*)

Phase 1 needs nothing from below and can come first. The others follow phases A and C of `../Dnn/Quantization/KvCache/SequencePlaces.md`, ahead
of paging. Each is on CUDA and Metal, and on Windows, macOS and Linux.

| Phase | What | Gate |
|---|---|---|
| 1 | `Scheduler` with priorities, over one place | Its rules tested with no device. `SharedModel`'s tests hold with numbers for priorities. One conversation keeps its tokens, its rate and its time to first token |
| 2 | Several places, batched | At FP32 each reply is the one its conversation has alone, with others joining, leaving and parked beside it. The master's first token at most 50 ms later with agents running than without, at the worst (6.2) |
| 3 | The inference server through it | Two harnesses at once both finish their tasks. Alternating conversations read only what is new. At one place and one request, replies and rates are today's |
| 4 | Mila Assistant's master and agents | With phase 3 of `../Apps/Assistant/AssistantMasterSession.md` 10 |

**An error in a step ends every seat's reply.** The model's state cannot be trusted after one, so the model goes down, as the
server's does today.

## 10. Open

1. **How far the master's reply may slow down.** *Answered 2026-12-26:* not at all; agents are preempted (2.4). In a batch it would
   write about 60 tokens/s with one agent and 45 with three, against 110 alone (*measured*, Qwen 4, 5060 Ti).
2. **Two conversations: a batch, or turns?** A batch of two wrote 119 tokens/s in all against 105 for turns that draft, and the
   two were done later on average. A batch is simpler and neither waits.
3. **How a program with many requests submits them.** `Seat::generate` holds a thread for each. The server may want a call
   that returns at once.
4. **Sharing a prompt's start between places.** Agents begin with the same system prompt and tools. A place could be started
   from a copy of another's state at that point, on the device.
5. **The release.** Direction places the server's rebuild on `Mila::Agents` in v0.22.0, so phase 3, which needs it, follows
   it there.
6. **Several short prompts in one chunk** (`../Dnn/Quantization/KvCache/SequencePlaces.md` 4.2), once the rest runs.

## 11. Rules it touches

- **"One virtual call per `respond`, none per layer or per token"** (`../Direction/Direction.md` 4, principle 4). The model asks what is
  next once a step, through a virtual call. `GenerationPause` already does so today. Everything under a step stays
  compile-time dispatched.
- **No hidden execution engine** (CLAUDE.md). The scheduler exists because a program made a `SharedModel`, and
  `ILanguageModel::generate` still runs one conversation with nothing in between.
- **Not serving many users.** `../Direction/Direction.md` 9 keeps accounts, quotas and keeping users apart out. The scheduler serves
  whoever calls and tells nobody apart, so a prompt may resume from tokens another caller's prompt left.

## 12. Alternatives

- **In each app.** The server and Mila Assistant would each write the same loop, and a developer's program would have none.
- **In `Mila::Dnn`.** The models API would then hold a policy about who matters. It keeps the means: places, steps, parking.
- **The scheduler owning the decode loop.** It would also have to own drafting, sampling ahead and the expert trades
  between steps, which differ by family and live in each model.
- **Turns only, as today.** Simpler, and enough for a master with one agent. Four agents or more write 1.65 to 2 times as
  much in a batch.
