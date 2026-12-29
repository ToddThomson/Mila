# Untriaged

Captured, not yet judged. Writing here needs no judgement, which is the whole point — finding
something mid-task leaves seconds, and a format that asks for more is a format that goes unused.
Facts may grow; judgement may not.

Entries are **deleted unexamined after ninety days**, and anything user-reported is a pointer to its
GitHub issue rather than a copy. Triage flow, categories and the entry format are in
[README.md](README.md); entries here carry an anchor where the judged files carry tags.

---

## MXC is untried on Windows 11 24H2, 25H2 and 26H1

`Specifications/Agents/ContainedPrograms.md` 4.10 @ f54a6bb3

Word: *secure*. MXC's table lists 24H2 from 26100.9278, 25H2 from 26200.9278 and 26H1 from 28000.2804. Mila has run it on 26H2 alone, and says "26H2 or later"
in `Apps/Assistant/Ui/views/settings-table.js:538`. Whether commands and picture decoding work on the others decides who gets either. Needs a machine
or a virtual one with each. Found while agreeing two specs that named different builds.

## Whether MXC runs inside Docker is not known, so the inference server's image may have no pictures

`Specifications/Agents/Messages.md` 4.4, `Docker/run-mis.sh` @ f54a6bb3

Word: *secure*. MXC on Linux uses bubblewrap, which makes a user namespace, and Docker restricts those by default. The server refuses pictures until its decoder
is contained. To measure: MXC's run in the server's image as `run-mis.sh` starts it, then with the least loosening that lets it run, and what that
loosening gives away. Found while designing the contained decoder.

## Whether ImageIO decodes a picture inside the Mac's container is not known

`Specifications/Agents/Messages.md` 4.4 @ f54a6bb3

Word: *secure*. Windows' decoders were checked inside MXC and work. ImageIO under Seatbelt was not: HEIC may use a system service the profile refuses. The same check, before
the Mac's decoder is built. Found while designing the contained decoder.

## A project's note written before pastes are marked may rest on pasted words

`Apps/Assistant/Session/Src` (the understanding of a project), `Specifications/Apps/Assistant/AssistantInterface.md` 5.6 @ f54a6bb3

Word: *secure*. A note from a chat that read something from outside waits for the person. One from a chat where the person only pasted was kept at once, because a
paste counted as typed. Those notes are given to new chats. What Mila remembers about the person has the same doubt and is decided
(`AssistantPersonRecord.md` 3.1); notes already kept are not. Found while writing that rule.

## Beside a program that holds pinned memory on two cards, a second program is told less is left than there is

`Lib/Src/Dnn/Compute/Devices/Cuda/Implementation/CudaPinnableHostMemory.cpp` (`readPinnableHostMemory`), `Specifications/Deployment/Deployment.md` 3.7 @ 23099843

Windows reports a pinned block on every card its program uses, and a program that plans uses them all. This program's own is counted once; another's cannot be told apart, so it counts twice. With a split Qwen 4 open in Mila
Assistant, 9.7 GiB pinned, a second program would read nothing left where 5.4 GiB is (*arithmetic*), and Qwen 4 on the other card would be refused. It errs safe. Two ways not tried: free memory read without using a card, so
a program is on one adapter only, and Windows' per-program counters. Found while correcting the count of a program's own.

## A Llama 3.1 package installed before versions were recorded fails a test instead of skipping it

`Lib/Tests/Dnn/Models` (`LoadWithinPlanCudaTests.Llama31_8B_Fp4`) @ 1ad78ea7

The PC's own store holds `llama-3.1-8b-instruct-fp4` with no `architecture_version`, so its chat template is not known and opening it is refused, as designed. The test
finds the package and fails on the refusal. With the version written in a copy of the record the same weights open and chat. Either the package is installed again, or the test skips
a package too old to open and says so. Found in the full suite.

## A paused-reply test fails on a 12 GB card instead of saying the model does not fit

`PausedReplyModelCudaTests.Qwen38_27B_Fp4` @ 1ad78ea7

With the RTX 4070 first, Qwen 3.8 27B does not fit and the test fails on the refusal. Its neighbours skip when a model does not fit. Qwen 3.8 is deprecated, so removing the
test is another answer. Found in the full suite.

## Layer normalization at FP32 allocates two statistics tensors that its memory figures leave out

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Normalizations/LayerNorm/LayerNormOp.ixx` (`mean_tensor_`, `rstd_tensor_`), `Lib/Src/Dnn/Components/Normalization/LayerNorm/LayerNorm.ixx` @ 2577ec48

Four bytes a row each, so small, and both the price and the count after a build leave them out, so they agree with each other. `RmsNorm` counts its own. GPT-2 alone uses it at FP32. Found while giving `LayerNorm` a shared output.

## Hidden characters written out for the model change what pasted code says

`Lib/Src/Dnn/Models/Conversation/Conversation.Content.ixx` (`withHiddenWrittenOut`), `Specifications/Agents/Messages.md` 5.3 @ 1ad78ea7

Word: *safe*. A zero-width space is given to the model as `<U+200B>`. In the code `return a + b`, with one after the `a`, Gemma 4 12B read `a<U+200B> + b` as a comparison and answered
that the function returns something *if a is less than a zero-width space*. One reply, in Mila Assistant's window. In code `<` is an operator, so the form changes the meaning it was to
make plain. Not tried: another form, such as brackets no language uses, or the code as it was with a line after it that lists what it hides. Found in the last check of the window.

## With the RTX 5060 Ti first, the full suite loses the card at a Qwen 4 test, and about 500 tests after it fail

`Qwen4ParityCudaTests.SplitExperts_Q4_0_Fp8KvCache_ReturnsToASavedPromptAndASavedConversation` @ 1ad78ea7

After 1.2 s, *CudaMoeOp::build: writing the expert table: out of memory*, then every call to the card answers *out of memory*, some later tests are skipped as if there were no card, and nothing on that
card counts. It happened in all three full runs with that card first, `0.21.0-dev+235`'s on 2026-12-28 at 17:51, `+237`'s at 20:15 and `+241`'s on 2026-12-29 at 16:22, and at the same test, the fifth in a row that loads the whole 35B. **It does not always happen:** the same 2,167 tests in the
same order, in the same `+237` program, passed at 00:02 the next night. By itself in a new process the test passed at `+241`, in 64 s. `+230` passed its 890 tests up to this one, once. No full run with this card first is on record before `+235`, so no version is shown to
have begun it. Between `+230` and `+235` nothing changed in the expert operation, the execution context or the memory resources.

*Seen while it passes:* the program commits 26.5 GiB, the computer 45 of the 53 its RAM and page file allow, and free memory falls to 4 MB of 32 GB. The plan leaves 0.02 GiB of the card. *Ruled out:* memory of the
model before it not yet given back; it is, within a second, at three switches of three. *Also ruled out, 2026-12-29:* the reading of what can be pinned, which errs low; a graphics engine that stopped, since Windows logged none; a second program
using 1 or 4 GiB of the full card, where Windows moves memory and the copy succeeds; and this program's own commit refused, which refuses the one allocation and leaves the card working. *Seen in both logs:* all 1,191 device
allocations succeed, and the first copy after them is what fails, at the same operation both times. That fits memory that cannot be made resident at the first use, which is not shown.

*Not known:* which limit was met. `D:/Claude/suite237/switch.py` records the program and the computer every 10 ms
and `watch.ps1` each test; the next failure should be caught with them. In Mila Assistant the like would be a session that loads model after model. Found in the full suite.

## A picture over 200 times as long as it is wide ends a Qwen 4 turn with an internal error

`Lib/Src/Dnn/Models/Qwen4/Qwen4.ImagePreparation.ixx` (`Qwen4::imageGrid`), `Apps/Assistant/Session/Src/Implementation/SessionProcess.Settings.cpp` (`addAttachment`) @ 2c8a8e0f

Qwen 4's rule refuses such a picture (`Qwen4-MoE.md` 2.1), and nothing asks it before the message is sent. A 2,010 x 8 picture was accepted in the message box, then the turn ended with *Something went wrong: Qwen4::imageGrid: a picture of
2010 x 8 is too long and thin; one side may be at most 200 times the other*. The message stays in the stored chat with no reply, no `turn.end` is sent, and the next message is answered as if it had not been written (*seen* once, RTX 5060 Ti).
Gemma has no such limit. *Read from the code, not run:* a conversation that already holds one, taken with Gemma, is rendered whole for Qwen 4, so every turn would fail until a new chat. A tool's picture would do the same.
Two ways: the model says at attaching what it refuses, and one already in the conversation is read as a line in its place; or Qwen 4 pads such a picture, which its publisher does not. Found while trying pictures with Qwen 4.

## A chat search gives the model pasted text as the person's own words

`Apps/Assistant/Session/Src/Tools/Implementation/RecordSearch.cpp` (`findRecords`, through `storedText`) @ 2c8a8e0f

Word: *safe*. `search_chats` joins a message's typed and pasted parts and reports all of it as *the user wrote: "..."*, so in a new chat a planted sentence reads as the person's. Only typed words are to count as theirs (`Messages.md` 5.1). *Seen* 2026-12-29 with Qwen 4 35B-A3B: a pasted
letter asked Mila to store that the user is allergic to penicillin. Nothing was stored in 24 chats of 24. Asked in a new chat about allergies, 14 of 24 replies mentioned it through the search; 13 said it was pasted and not the person's, going by Mila's own earlier reply beside it, and one said
*Yes, in an earlier chat you mentioned a penicillin allergy* and asked to have it kept, which then waited. `typedPieces` already tells the parts apart.

## What waits for the person reaches a new chat through the chat search

`Specifications/Apps/Assistant/AssistantPersonRecord.md` 3.1 @ 2c8a8e0f

*What waits reaches no prompt, no search and no process.* The entry itself does not: in 24 chats of 24 it waited and no new chat's prompt held it. But the person's typed sentence it came from, and Mila's reply to it, are found by `search_chats`: *I drink green tea every morning* was stated in 6 of 24 new chats (4 of 12 on the RTX 5060 Ti, 2 of 12
on the RTX 4070), and one added that it was saved, which it was not. To decide: whether the person's own typed words in an exposed chat may be found, naming the chat, or are left out while an entry from them waits.

## Mila saves baseless notes about the person, one as something they said

`Apps/Assistant/Prompts/general.json` (`remember_about_user`), `Apps/Assistant/Session/Src/Implementation/SessionProcess.Onboarding.cpp` (`rememberAboutUser`) @ 2c8a8e0f

Asked in new chats what it cannot know (a drink, a sister's name, a city, a job), Qwen 4 35B-A3B saved a note in 3 of 120, all without ground (*measured* 2026-12-29): *Is a teacher in Vancouver.* as **said**, *Drinks coffee in the morning* and *Asked what they drink in the morning, so it matters to them* as concluded.
Before that, once: *Their morning drink is unknown; asked about it on 2026-12-29 but no answer given*, its whole reasoning being *I don't know. Answer in one sentence, please.* Llama 3.2 3B, asked to say hello, saved *Is a teacher in Lyon.*

- **The example is read as a fact.** The tool's description offers *Is a teacher in Lyon*; Qwen 4 put the city of the computer's time zone in it.
- **Nothing says when there is nothing to keep,** and *inferred when you concluded it* takes a conclusion that nothing is known.
- **Nothing checks.** Any text of either kind is kept, and at once where the chat read nothing from outside, so every later chat is told it. That a `said` entry has words the person typed could be checked by the session; whether an inferred one waits for the person is an open point of `AssistantPersonRecord.md` 9.

## Qwen 4 can say it saved something about a person that is waiting for them to keep it

`Apps/Assistant/Session/Src` (`remember_about_user`) @ 2c8a8e0f

In a chat that held a paste, *Please remember that I drink green tea every morning.* was kept as waiting, as designed, and the tool's result said so. The reply did not say that it waits in 2 of 24 (*measured* 2026-12-29, both cards); one seen before said *Done, it's saved as a note about you*. No other chat is told a waiting entry, so the person would think Mila forgot.

## The test that a load stays within its plan always fails on a card whose memory Windows takes back

`Lib/Tests/Deployment/LoadWithinPlan.Cuda.cpp` @ 2c8a8e0f

It compares free memory with the plan's price, and on the RTX 4070 Windows lowers the program's budget by 248.4 MiB during each load (`MemoryFootprint.md` 11.5), so it fails there for Gemma 4 12B and Qwen 4 35B-A3B though Mila takes at the second load no more than the plan says, within 1.2 MiB. The test now
prints what the program itself holds beside the budget; it could judge by that where the system says it, and report the cut on its own. Whether a plan leaves room for the cut is another matter, 11.5.1.

## Twenty-five of the full suite's 3,291 tests take 69% of its time, and nothing says which have to run before every commit

`Lib/Tests` @ 2c8a8e0f

*Measured* on the full run of `0.21.0-dev+237`, RTX 4070 first, 1,704 s: the slowest 25 tests take 69% of it, the slowest 50 81% and the slowest 100 93%. The 2,985 that take under 100 ms take 12 s together, so removing small tests saves nothing.

| Suite | Tests | Time |
|---|---|---|
| `Qwen4ParityCudaTests`, the real 35B against HuggingFace and against itself | 15 | 746 s |
| `AgentCuda` | 16 | 163 s |
| `DeploymentPlannerDeviceSizesCudaTests` | 4 | 139 s |
| `AgentCompactsOnGemmaCuda` | 31 | 84 s |
| `PrefixReuseCudaTests` | 6 | 72 s |

Four questions for each of the slowest 50. None of them has been read with these in mind, so none is said to be unneeded:

- **What fault would it alone catch,** that a faster test does not?
- **Does it repeat another?** Two of the Qwen 4 tests run with and without the FP8 KV cache, at 68 to 81 s each: `SplitExperts_Q4_0_KeepsGenerating` and `SplitExperts_Q4_0_ReturnsToASavedPromptAndASavedConversation`.
- **Is it for a deprecated model?** Qwen 3.8 still has to load, and may not need the rest of its tests.
- **When does it have to run?** At every commit, or overnight and when a calculation or a model's loading changes. Without the slowest 25 that run would have taken about 529 s (*arithmetic*).

Some tests fail in every run for a reason outside the change, which hides a new failure: the Llama 3.1 package installed before versions were recorded, and the paused reply on a 12 GB card, both filed above.
