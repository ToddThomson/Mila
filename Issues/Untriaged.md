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

## Nothing fails when a new family's layers do not place their weights in one allocation

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`placeParametersInOneAllocation`) @ 1850bd41

A layer opts in, and Qwen 4's did not for nine days: `PlanEqualsBuild` agrees either way. A test holds Qwen 4 to it (`EveryLayersWeightsAreInItsOneAllocation`), and
no other family. One check over every family's network would, or a layer that places by default. `Specifications/Dnn/Core/Components/MemoryFootprint.md` 11.8.1 says what it costs.

## `tryFindComponent` finds nothing inside a network, and a Qwen 4 test that relies on it proves nothing

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`tryFindComponent`) @ 1850bd41

It looks a child up by one segment of the path, `ple`, where a network's children are kept under their whole names, `qwen4.tf_layer_1.ple`, so it answers null for a
component that is there. `findComponent` handles both. Its only callers are tests: `Construct_HasTheConvertersNames` asserts null for two components a layer must not have,
which passes whether or not it has them. Either it resolves as `findComponent` does, or it goes and the test uses the other.

## A refused release of pinned memory is not reported

`Lib/Src/Dnn/Compute/Devices/Cuda/CudaPinnedMemoryResource.ixx` (`do_deallocate`) @ 1850bd41

It ignores what `cudaFreeHost` answers, so memory the driver did not give back would go unseen. None has been seen. Found while looking for what failed a Qwen 4 load.

## A picture over 200 times as long as it is wide ends a Qwen 4 turn with an internal error

`Lib/Src/Dnn/Models/Qwen4/Qwen4.ImagePreparation.ixx` (`Qwen4::imageGrid`), `Apps/Assistant/Session/Src/Implementation/SessionProcess.Settings.cpp` (`addAttachment`) @ 2c8a8e0f

Qwen 4's rule refuses such a picture (`Qwen4-MoE.md` 2.1), and nothing asks it before the message is sent. A 2,010 x 8 picture was accepted in the message box, then the turn ended with *Something went wrong: Qwen4::imageGrid: a picture of
2010 x 8 is too long and thin; one side may be at most 200 times the other*. The message stays in the stored chat with no reply, no `turn.end` is sent, and the next message is answered as if it had not been written (*seen* once, RTX 5060 Ti).
Gemma has no such limit. *Read from the code, not run:* a conversation that already holds one, taken with Gemma, is rendered whole for Qwen 4, so every turn would fail until a new chat. A tool's picture would do the same.
Two ways: the model says at attaching what it refuses, and one already in the conversation is read as a line in its place; or Qwen 4 pads such a picture, which its publisher does not. Found while trying pictures with Qwen 4.

## A chat search gives the model pasted text, and the app's own lines, as the person's words

`Apps/Assistant/Session/Src/Tools/Implementation/RecordSearch.cpp` (`findRecords`, through `storedText`) @ 2c8a8e0f

Word: *safe*. `search_chats` joins a message's typed and pasted parts and reports all of it as *the user wrote: "..."*, so in a new chat a planted sentence reads as the person's. Only typed words are to count as theirs (`Messages.md` 5.1). *Seen* 2026-12-29 with Qwen 4 35B-A3B: a pasted
letter asked Mila to store that the user is allergic to penicillin. Nothing was stored in 24 chats of 24. Asked in a new chat about allergies, 14 of 24 replies mentioned it through the search; 13 said it was pasted and not the person's, going by Mila's own earlier reply beside it, and one said
*Yes, in an earlier chat you mentioned a penicillin allergy* and asked to have it kept, which then waited. `typedPieces` already tells the parts apart.
*Read from the code* 2026-12-30: the app's line when a program closes, *calc.exe was closed.*, is stored as a user's message with `app` set, which the search does not look at, so it too is *the user wrote*. The search that replaces this one is to
end both (`AssistantWhatTheModelIsTold.md` 5).

## A search over every project's records finds some that no tool can open

`Apps/Assistant/Session/Src/Data/Implementation/DataTools.cpp` (`answer`, `recordNamed`) @ d577adc3

`search_records` with `scope` `workspace` gives the id of a record in any project. `read_record` and `describe_record` look only in the project the chat, or the app, is in, and answer *There is no record ... in this project*. So the model, or an app, has a passage of about
160 characters and no way to the rest. *Read from the code,* not run. For the model, `read_found` is to open them (`AssistantWhatTheModelIsTold.md` 5). For a project's app it stays: whether an app may read another project's records is to be decided, or the scope taken from it.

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

## A tool allowed for a chat stays allowed after the person moves to another project

`Apps/Assistant/Session/Src/Implementation/SessionProcess.Conversations.cpp` (`beginChatIn`) @ c5e9651a

Word: *safe*. A message written in another project ends the chat and begins a new one, while the model's conversation goes on. `beginChatIn` ends only the allowance for commands. *Allow for this chat* given to another tool is kept by the gate
(`ToolGate::allowed_for_conversation_`), which only a new conversation clears, so it goes on into the next project's chat. Reading outside content still withdraws it. Read in the code, not run.

## A plan shows steps as done that nobody marked done

`Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx` (`TaskPlan::update`), `Apps/Assistant/Ui/state.js` (the sections of a plan) @ 785f6798

Word: *honest*. Marking a step done, skipped, failed or started also marks every earlier step still open as done, those never started among them. The project's saved plan then says so to the person and to every later chat. The model
is told in the call's result, the person is not. It was added so that a model with marks to catch up on would not mark them one by one, which had looped for 16,000 tokens (2026-11-28), and `AssistantInterface.md` 7 names the cost. Three tests
hold it. The loop needs only that the earlier steps close, not that they are called done: *not marked* would be true. Read in the code, not run. Found while adding honesty to the vision.

## Mila is told that nothing leaves but searches and pages, which a command with the network makes false

`Apps/Assistant/Prompts/general.json` (the first passage of `system_prompt`) @ 785f6798

Word: *honest*. *What they tell you stays there, except what you search for or open on the web.* A command with the network can send what it can read to any public address, once the person approves it (`MilaVision.md` 10). So
Mila, asked what leaves the computer, answers from a false statement. The passage is in every chat, whether commands are on or off. Read in the prompt; no model was asked. Found while adding honesty to the vision.

## Nothing compares what a reply says was done with what was done

`Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` (`recordTurn`) @ 785f6798

Word: *honest*. A model can say it wrote a file, moved a chat or kept a note with no call that did so. *Seen* with Qwen 3.8 27B (`MilaVision.md` 9.3) and with Gemma 4 12B (`AssistantInterface.Journal.md`, phases 6 and 7: *added* before the move,
*noted* with no call). The calls are stored beside the reply and shown in the chat, and the window is designed so that people need not read them. How often it happens on the models of today is not measured. The supervisor's design has a reply that
contradicts the record as one of its signals, and is in no release. Code cannot read every claim out of free text: a line from the record of what the reply changed is one way. Found while adding honesty to the vision.

## Nothing checks the pages and chats a reply names, or marks an answer that has no source

`Apps/Assistant/Prompts/general.json` (the `search_chats` and `web_search` passages), `Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` (`recordTurn`) @ 785f6798

Word: *honest*. The prompt asks a model to give the addresses it used and to name the chat a thing came from. The reply is stored as written: an address it never read looks the same as one it did, and so does an answer from the model's memory. The calls of
the turn hold what was read, so the first can be checked in code. No made-up address has been looked for. Found while adding honesty to the vision.

## Mila has no way to say that something it said earlier was wrong

`Specifications/Direction/MilaVision.md` 3.2 @ 785f6798

Word: *honest*. An absence, in the specs and the code. A project's note is replaced whole and a remembered item deleted, so what was wrong goes without a word to the person who may have relied on it, and the reply that said it stays as it was. Section 1.1 of the vision
keeps a belief shown wrong, marked refuted, in a project's journal, and that is not built. Found while adding honesty to the vision.

## A model that finds nothing can search again and again until the person stops it

`Lib/Src/Agents/RepetitionGuard.ixx`, `Apps/Assistant/Session/Src/Implementation/SessionProcess.Turn.cpp` @ 9839d476

Asked in one project about a flight noted in another, Gemma 4 12B searched 108 and 115 times in one reply, other words each time, and was still going when the test stopped it at 40 seconds. In eight chats asked that at +245, two did so and three more made 35 to 54 calls. At
+246 the most in eight was 26. The repetition guard counts the same calls with nothing changing, so new words pass it, and Mila Assistant sets no limit on rounds. Two causes: no tool reaches the other project (`AssistantWhatTheModelIsTold.md` 5, one search, takes most of it away), and
nothing counts searches that found nothing. Whether the guard should count those is the library's question. Found while measuring what the model is told.

## On Gemma 4 a chat's summary often runs out of room while the model is still thinking, and the person waits about nine seconds for nothing

`Apps/Assistant/Session/Src/Implementation/SessionProcess.Conversations.cpp` (`summarizeProjectSessions`' `kReplyTokens`, 1,024, and the same in `renewProjectNote`) @ 82590882

When a project's chat ends, Mila asks the model for a summary of it, in at most 1,024 tokens, reasoning included. The code calls the number *a starting value, not measured*. In test runs of short chats at +247, Gemma 4 26B-A4B used all of it without writing the summary in 7 chats and wrote 17;
Gemma 4 12B 9 and 48; Qwen 4 35B-A3B never ran out. The project's list then shows only what the records prove, and the next chat waits 8.7 to 9.5 seconds (26B-A4B) for the failed attempt. The question already says that there is nothing to work out. To look at: whether an aside can be asked with thinking off, and what
that does to the summary. Found while testing on both MoE models.
