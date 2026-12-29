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

## What Windows says can still be pinned falls 392 MiB more than was pinned

`Lib/Tests/Dnn/Compute/Devices/Cuda/PinnedHostMemory.Cuda.cpp:103` (`TheSystemSaysWhatIsLeft`), `CudaPinnableHostMemory.cpp` @ 1ad78ea7

The test pins 3 GiB and expects what is left to fall by as much, to within 128 MiB. On the PC it falls by 411,443,200 bytes more, the same to the byte in six
runs of six, with nothing else running, in `0.21.0-dev+235`'s test program as in today's. Either the figure after is too low, and a plan made while Mila holds host memory is
shorter than it need be, or the figure before is too high, and a plan can take more than there is, which costs the program its card (`Deployment.md` 3.7). Which is not known. `readPinnableHostMemory` gives the smaller of two figures: this program's budget less its use, and
the shared memory less every program's use. Before the 3 GiB the first is the smaller. Which of the two is given after, and which moves too far, was not read. The
driver is 621.24; whether it changed since the test last passed is not known. Found in the full suite.

## A Llama 3.1 package installed before versions were recorded fails a test instead of skipping it

`Lib/Tests/Dnn/Models` (`LoadWithinPlanCudaTests.Llama31_8B_Fp4`) @ 1ad78ea7

The PC's own store holds `llama-3.1-8b-instruct-fp4` with no `architecture_version`, so its chat template is not known and opening it is refused, as designed. The test
finds the package and fails on the refusal. With the version written in a copy of the record the same weights open and chat. Either the package is installed again, or the test skips
a package too old to open and says so. Found in the full suite.

## A paused-reply test fails on a 12 GB card instead of saying the model does not fit

`PausedReplyModelCudaTests.Qwen38_27B_Fp4` @ 1ad78ea7

With the RTX 4070 first, Qwen 3.8 27B does not fit and the test fails on the refusal. Its neighbours skip when a model does not fit. Qwen 3.8 is deprecated, so removing the
test is another answer. Found in the full suite.

## Hidden characters written out for the model change what pasted code says

`Lib/Src/Dnn/Models/Conversation/Conversation.Content.ixx` (`withHiddenWrittenOut`), `Specifications/Agents/Messages.md` 5.3 @ 1ad78ea7

Word: *safe*. A zero-width space is given to the model as `<U+200B>`. In the code `return a + b`, with one after the `a`, Gemma 4 12B read `a<U+200B> + b` as a comparison and answered
that the function returns something *if a is less than a zero-width space*. One reply, in Mila Assistant's window. In code `<` is an operator, so the form changes the meaning it was to
make plain. Not tried: another form, such as brackets no language uses, or the code as it was with a line after it that lists what it hides. Found in the last check of the window.

## With the RTX 5060 Ti first, the full suite sometimes loses the card at a Qwen 4 test, and 490 tests after it fail

`Qwen4ParityCudaTests.SplitExperts_Q4_0_Fp8KvCache_ReturnsToASavedPromptAndASavedConversation` @ 1ad78ea7

After 1.2 s, *CudaMoeOp::build: writing the expert table: out of memory*, then every call to the card answers *out of memory*, some later tests are skipped as if there were no card, and nothing on that
card counts. It happened in both full runs with that card first, `0.21.0-dev+235`'s on 2026-12-28 at 17:51 and `+237`'s at 20:15, and at the same test. **It comes and goes:** the same 2,167 tests in the
same order, in the same `+237` program, passed at 00:02 the next night. `+230` passed its 890 tests up to this one, once. No full run with this card first is on record before `+235`, so no version is shown to
have begun it. Between `+230` and `+235` nothing changed in the expert operation, the execution context or the memory resources.

*Seen while it passes:* the program commits 26.5 GiB, the computer 45 of the 53 its RAM and page file allow, and free memory falls to 4 MB of 32 GB. The plan leaves 0.02 GiB of the card. *Ruled out:* memory of the
model before it not yet given back; it is, within a second, at three switches of three. *Not known:* which limit was met. `D:/Claude/suite237/switch.py` records the program and the computer every 10 ms
and `watch.ps1` each test; the next failure should be caught with them. In Mila Assistant the like would be a session that loads model after model. Found in the full suite.
