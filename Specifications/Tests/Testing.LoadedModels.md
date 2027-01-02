# Tests that share one loaded model

Design, built on top of `0.21.0-dev+253`: `Lib/Tests/Dnn/Models/Qwen4/Qwen4Model.Whole.Cuda.cpp`.

It covers the tests that run the whole Qwen 4 35B-A3B. Section 7 says which other tests could follow.

## 1. The problem

Five tests in `Qwen4ParityCudaTests` each loaded the whole model, and together took 291 to 359 s:

| Test | 5060 Ti | 4070 |
|---|---|---|
| `SplitExperts_Q4_0_WholeModelTopTokenIsFp32s` | 55 s | 61 s |
| `SplitExperts_Q4_0_KeepsGenerating` | 58 s | 67 s |
| `SplitExperts_Q4_0_Fp8KvCache_KeepsGenerating` | 57 s | 68 s |
| `SplitExperts_Q4_0_ReturnsToASavedPromptAndASavedConversation` | 60 s | 81 s |
| `SplitExperts_Q4_0_Fp8KvCache_ReturnsToASavedPromptAndASavedConversation` | 61 s | 81 s |

*Measured*, `+237`. The load is 53.9 s on the 5060 Ti and 58.9 s on the 4070, printed by the first test.

**The load was slow because of what was loaded.** The tests read `qwen4_35b_a3b_bf16.bin`, the 70 GB BF16 checkpoint, and
quantized its experts to Q4_0 on the way in. Nobody who runs Mila does this: the published package holds quantized weights.
`ProfileModel` loads the 23.8 GB published Q4_0 file on the 5060 Ti in 8.1 and 7.2 s (*measured*, two runs, context 3,072).

So there are two changes, and the first saves more than the second:

1. Load the published package.
2. Load it once for each kind of KV cache, and share it.

## 2. What is loaded

The package `qwen4-35b-a3b-q4_0-q8_0` from `Data/Hub`: Q4_0 experts, Q8_0 dense layers, the n-gram table and the expert
ranking. It is the one build of this model that is published.

- **Plan:** `WeightQuantization::Q4_0Q8_0`, `Device::Cuda( 0 )`, a context of 3,072 tokens. That is the longest any of the
  tests needs, and the experts still split between the card and host memory, which the tests require.
- **No draft head and no image weights.** The tests need neither. `Qwen4ModelImageCudaTests` loads both.
- **The HuggingFace references stay.** The prompt and the FP32 logits are read from the same two reference files.

**What changed in meaning.** The dense layers are Q8_0, where they were BF16. The top token is still FP32's, 760, with both
caches on both cards. The logits' error against FP32 is 0.35 with the uncompressed cache and 0.36 with the FP8 one, where it
was 0.34 (*measured*).

**No test quantizes the whole 35B at load any more.** It was the only way to run the model before the quantized package
existed. The package is what is published, so it is what is tested. The parts that make a package keep their tests: the
quantizer against the codec at Gemma 4 26B-A4B's shapes (`MixtureOfExpertsCudaTests.Q4_0_QuantizerEqualsTheCodecAtTheRealShapes`),
and the small Qwen 4 network quantized at load (`Qwen4ModelQ4CudaTests`).

## 3. The shared model

### 3.1 One suite for each KV cache

A typed suite, `Qwen4WholeModelCudaTests`, with two types: the uncompressed cache and the FP8 cache. GoogleTest treats each
type as a suite of its own, with its own set-up, tear-down and static members. So each cache gets one load, and the first
model is released before the second loads. At no time are two models held.

The suite has its own file, `Qwen4Model.Whole.Cuda.cpp`. It must not share a suite with the planning tests of
`Qwen4ParityCudaTests`: those ask the system how much host memory can be pinned, and a model held beside them would change
the answer.

### 3.2 Loading and releasing

`SetUpTestSuite` finds the files, plans and loads. It keeps one of three outcomes, and `SetUp` acts on it for every test:

| Outcome | Each test |
|---|---|
| Loaded | runs |
| A file is missing, or there is no CUDA device | skips, and names the file |
| The plan was refused, or the load threw | **fails**, with the message |

The third must not be a skip: a model that stops loading is a fault, and a skip would hide it.

`TearDownTestSuite` releases the model, and with it the 8 to 13 GiB of pinned host memory.

### 3.3 What one test can leave for the next

This is the risk of sharing. `SetUp` puts each of these back before every test:

| Left behind | What it would do | How it is cleared |
|---|---|---|
| The last prompt and its saved position | The long prompt begins with the 41 tokens of the short one. After a test that used the short one, the model would go on from it, and the "whole" prefill that the test measures against would not be whole | A one-token reply to a short prompt that begins with another token, with `reuse_kv_prefix` off |
| Decode replay, on, off or already checked | A later test would take an old check as its own | `setDecodeReplay( false )`, then `( true )`. This clears the recordings and the record of a failed check, so each test records and checks again |
| An activation observer | Decode is called and not replayed while one is installed | `stopObserving()` |
| The sampling stream | Nothing today, since all replies are greedy | `seedSampler( 7 )` |

**One thing carries over and is not cleared:** which experts are on the card. Decoding moves the busiest ones there. Where an
expert is read from changes no result, and `Qwen4ModelQ4CudaTests` checks that bit for bit. It can change decode speed, so
no test in this suite may set a limit on decode speed. None does today.

No change to the library is needed.

## 4. The tests

Three typed tests, so six in all. There were five, because the top token was checked only with the uncompressed cache.

1. **`TopTokenIsFp32s`.** The experts are split, the reply's first token is FP32's, and the observed logits give
   the same one. The error against FP32 is printed and has no limit.
2. **`KeepsGenerating`.** 64 greedy tokens replayed, the same 64 called, equal token for token, and replay still on
   after its own check.
3. **`ReturnsToASavedPromptAndASavedConversation`.** The same steps as before, with two checks made stronger.
   The test inferred that the prompt was not read again from the time to the first token, which had to be under half. The
   model reports the number itself, `GenerateResult::reused_prompt_tokens`. The test requires the exact count: none
   for the first reading of the long prompt, 2,134 for the return to it, and every held token for the continued conversation.
   That cannot fail because the PC was busy, and the first count shows that the test before it left nothing behind.
   And every reply compared is now 24 tokens long: with the FP8 cache it had ended at its first, which compared nothing.

Each test passes alone, in any order, and after any other.

## 5. What it saves

| | Before | After |
|---|---|---|
| 5060 Ti | 291 s | 26 s |
| 4070 | 359 s | 55 s |

*Measured.* Each load takes 5.5 to 5.8 s on the 5060 Ti and 6.2 to 6.5 s on the 4070.

A commit that reaches one of the six pays for one load. One that reaches all of them pays for two.

## 6. How sharing was checked

On the 5060 Ti: the suite in its written order, in five shuffled orders, and the two reply tests by themselves. All passed.
Over the first three shuffled orders and the reply tests by themselves, every reply was the same, token for token.

Then the clearing prompt of section 3.3 was taken out. `ReturnsToASavedPromptAndASavedConversation` failed with both caches:
it found 41 tokens carried over from the test before, and the reply had changed.

## 7. Where else this applies

- **`Qwen4InstructionRetentionCudaTests`**, run by hand, read the same 70 GB checkpoint. They can take the published package.
- **Qwen 4's new agent tests**, which replace those of Qwen 3.8, should share one agent as `AgentOnGemmaCuda` does.
- **Chat, the agents and the planner** already open published packages. Nothing changes there.

## 8. Where it runs

In the full suite, on both cards. At a commit, on the 5060 Ti only, the card this model is for.
