# Untriaged

Captured, not yet judged. Writing here needs no judgement, which is the whole point — finding
something mid-task leaves seconds, and a format that asks for more is a format that goes unused.
Facts may grow; judgement may not.

Entries are **deleted unexamined after ninety days**, and anything user-reported is a pointer to its
GitHub issue rather than a copy. Triage flow, categories and the entry format are in
[README.md](README.md); entries here carry an anchor where the judged files carry tags.

---

## A program that watches two parts of a model at once has both sent to its second callback, and nothing says so

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`observe`), `Lib/Src/Dnn/Compute/ExecutionContext/IExecutionContext.ixx` (`setActivationObserver`), `Lib/Src/Dnn/Core/Models/ILanguageModel.ixx` (`observe`) @ 0.21.0-dev+212

Found 2026-12-23 recording Qwen 4's routings and its last layer with a callback each: the execution context holds one sink, so a second `observe()` replaces it while the first call's components go on publishing, and every activation reached the last callback. The recording had the right number of files with the wrong contents. `CompositeComponent::observe` documents it; `LanguageModel` and `ILanguageModel`, the calls a program makes, do not. Likely fix: each `observe()` keeps its own sink and its own matches, and `stopObserving()` clears them all; the alternative is a second call that throws until `stopObserving()`. `Gemma.LogLikelihood.Cuda.cpp:492` calls it twice with one sink and works under the first.

## A program can find a component inside a network by its path, but gets it back without its type

`Lib/Src/Dnn/Core/Components/CompositeComponent.ixx` (`findComponent`, `getComponentAs`) @ 0.21.0-dev+212

Found 2026-12-23 pricing a several-token Qwen 4 pass from outside the library: `findComponent` is public, reaches any depth and returns the base type, while the typed `getComponentAs` is protected and reaches direct children only. A caller has to `dynamic_pointer_cast` and write its own error, though `Direction.md` 1 has every component reachable from the model. Likely fix: a public `findComponentAs<T>( path )` that throws naming the path and the type asked for.

## Two model files are kept twice in Data, 20 GB in all, and each belongs in one place

`Data/Models/Gemma/gemma4_12b_it_qat_q4_0.safetensors` and `Data/Hub/gemma-4-12b-it-q4_0/` (6.5 GB); `Data/Hub/gemma-4-26b-a4b-it-q4_0/` and `Data/TestUser/Mila/Store/blobs/sha256-f43c3945...` (13.4 GB) @ 0.21.0-dev+208

Found 2026-12-20 clearing D: for Qwen 4: each pair is byte for byte the same (SHA-256). No hard links: each file is kept in one location. The Hub package needs its 12B copy and 19 files read the Models path, most of them tests; TestUser is the store of the VS launch of Mila Assistant (`LOCALAPPDATA`), so removing its 26B means installing it again later. `Data/Models/Qwen/qwen38_27b_fp4-cb3.safetensors` is already one file with its Hub copy, a hard link from before. Which location each keeps is still to decide.

## WSL's and Docker's disk files on D: still hold about 150 GB that was freed inside them

`D:\AppData\Wsl\Distros\Ubuntu-Dev\ext4.vhdx` (244 GB), `D:\AppData\Docker\DockerDesktopWSL\disk\docker_data.vhdx` (188 GB) @ 0.21.0-dev+208

Found 2026-12-20: the old WSL trees and every Docker image were deleted (Ubuntu-Dev from 242 to 94 GB used), but neither file shrinks until compacted, which a restart did not do. Steps written for `sudo fstrim -av` in Ubuntu-Dev, quit Docker Desktop, `wsl --shutdown`, then `diskpart /s compact_vdisks.txt` as administrator; no room for a backup of either file first. Docker's build cache (75 GB) and volumes (10 GB) were left.

## Qwen 4's layer-stream reference needs transformers 5.27.1, and no environment in the repository has it

`Lib/Tools/Converters/Qwen4/hf_qwen4_layer_stream.py` @ 0.21.0-dev+208

Found 2026-12-20 making the FP32 reference for the 35B-A3B parity: `transformers.models.qwen4_moe` first ships in 5.27.1, while `Lib/Tools/Converters/.venv` has 5.12.1 and `Lib/Tools/Evaluation/.venv` 5.19.0. Both references were made with a scratch install of 5.27.1 (`tf527`) on `PYTHONPATH` over the Evaluation venv's torch, which nobody else can repeat. Likely fix: the Converters venv's requirements raised to 5.27.1, once the Qwen 3.8 and Gemma tools are checked on it.

## After a network's resetKvCache, the next prefill throws "KV cache must be initialized before prefill()"

`Lib/Src/Dnn/Components/Attention/GQA/GroupedQueryAttention.ixx` (`resetKvCache`, `prefill`), and so `resetKvCache` on `GemmaTransformer`, `QwenTransformer` and `Qwen4Transformer` @ 0.21.0-dev+207

Found 2026-12-20 writing Qwen 4's network test: `resetKvCache` clears `cache_initialized_`, `prefill` refuses while it is clear, and only `forward()` initializes the cache again, though the class comment says "The cache self-initializes on the first prefill/forward". Nothing in `Lib/Src` calls a network's `resetKvCache`, which is why no path has met it. Likely fix: `prefill` initializes the cache as `forward()` does. The Qwen 4 test builds a network per prompt instead.

## The Gemma 4 26B-A4B BF16 weights on the PC are a 32 KB file, so the three tests that load them fail

`Data/models/gemma/gemma4_26b_a4b_it_qat_bf16.bin` (32,734 bytes, written 2026-10-19 22:44, the same minute as `gemma4_12b_it_bf16.bin`), `Lib/Tests/Dnn/Models/Gemma/GemmaModel.MixtureOfExperts.{Load,Parity}.Cuda.cpp` @ 0.21.0-dev+205

Found 2026-12-20 in `x64-claude-verify`: `Fp4Load_FitsSection8AndMatchesHuggingFaceGreedy`, `Q4_0Load_FitsSection8AndMatchesHuggingFaceGreedy` and `LayerStream_MatchesHuggingFaceReference` throw "Failed to read rank of 'tf_layer_24.ffn.mlp.fc_down.weight'" -- the header names tensors the file does not hold. Looks like a conversion cut short; not reconverted (about 50 GB, and D: has 50 GB free). `Gemma.InstructionRetention` and `Gemma.LogLikelihood` read the same path and were not run.

## A Python program with a tkinter window does not start beside Mila on Windows: Tcl says it cannot find init.tcl

`Lib/Tests/Agents/ToolGrant.Programs.cpp` (`ATkinterProgramRunsBesideThroughPythonwAndWhatItPrintedIsReturned`, failing, with diagnostic prints), `Apps/Assistant/Session` (the environment a `.py` run is given) @ 0.21.0-dev+201

Found 2026-12-19, measured the same day (`Specifications/Notebooks/MxcConformance.md` 7.10): Tcl lists every folder from the drive root down to its library, the container refuses those listings, and given a plain path Tcl takes the refusal for `init.tcl` missing. `enumeratePaths` helps only on the drive root, and being inherited it then lets the run list every folder on the drive. `TCL_LIBRARY` set to the library's `\\?\` path lets tkinter and ttk start with Mila's request unchanged; whether to take it is still to decide. The Mac and Linux are not measured.

## Mila rewrote a whole file five times around the same compile error, then ended the reply inside its thinking with no words, the build still failing

`Apps/Assistant/Session` (a reply whose last round closes no reasoning and gives no answer), `Apps/Assistant/Prompts/general.json` (`write_file` against `edit_file` after a build error) @ 0.21.0-dev+201

Found 2026-12-19 in the first windowed-calculator run (`conversation-20261219180343-4b0f19`, Gemma 4 26B-A4B Q4_0): after fixing the first build's wide-string errors, `cl` reported C2664 "argument 9 from 'const int' to 'HWND'" on `CreateWindow("BUTTON", b.label, b.id, ...)` (one argument too many); Mila replaced the whole 6 KB `main.cpp` with `write_file` five times, each keeping the stray `b.id`, built four times, and once called a tool that does not exist (`cmake_build`). Round 22 thought for 57 s, wrote the program inside its reasoning, never closed it, and stopped: no answer, no call, so the reply ended empty over an unbuilt write. The page showed nothing to say it failed. Not looked at: what the window drew for the empty reply.

## A new chat in the Workspace is not added to the Chats list, nor named

`Apps/Assistant/Session` (`beginChatIn`, `askForChatName`), `Apps/Assistant/Ui/views/workspace-explorer.js` @ 0.21.0-dev+199

2026-12-16, in the dev window: a new Workspace chat did not appear under Chats and was not named. Not looked into (the week's tokens ran out): whether the session stores and names it and the page does not list it, or it is never stored.

## Mila is never told that an app it made failed while shown, and what an app shows never reaches Mila

`Apps/Assistant/Ui/views/project-app.js` (`record`, `app.failed`), `Apps/Assistant/Ui/state.js` (`appViews`, whose comment says it goes "to Mila with the next message"), `Apps/Assistant/Session` @ 0.21.0-dev+198

2026-12-16: Mila, as the assistant, needs to hear from the harness or a tool when something has not worked and action is needed. `write_app`'s check feeds problems back before a version is kept, but an app already kept that fails while shown (Ants' app, kept under the kit before +198's rule for pages no one can reach) is known only to the window, which shows "There was a problem opening ..." and an *Ask Mila to fix it* button. Found the same day: `AssistantProjectApps.md` 4.7's "what the app tells Mila the person sees" is kept in the page and never sent. Seen the same day: asked by the button, Mila got only the person's words, and `read_app` gives the document, not why it failed, so it guessed, and its new version kept the fault. Proposed, not decided: the window tells the session with the kit's reason; Mila says in words what happened and fixes it, the button going; 4.7 wired in the same change. still to decide: Mila starting a reply of its own at once, or raising it with the person's next message (leaning to at once when nothing else runs). Also open: a waiting note (from a chat that read outside content) is no longer shown to the person at +198, so nothing accepts it and new chats never get it; what replaces the person's check (`AssistantInterface.md` 5.6) is undecided.

## A project made inside another gets its folder beside the parent's, not inside it

`Apps/Assistant/Session` (where a made project's folder goes); `Specifications/Apps/AssistantWorkspaceNodes.md` 5 ("The tree is a record, not the folders") @ 0.21.0-dev+197

2026-12-16: Ants, within Creatures, has `Documents\Mila\Ants`, not `Documents\Mila\Creatures\Ants`, so the person's file manager does not match the tree. Section 5's rule was proposed, never decided. Leaning, not decided: a folder Mila makes for a new project inside another goes inside the parent's when that folder is one Mila made too; moving a project in the tree never moves files, so the two can still part after a move. Flagged for now.

## An unfinished setup interview cannot be taken up again once Mila Assistant has one conversation

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`conversation.open` views only), `Apps/Assistant/Ui/tests/onboarding.test.js` (skipped test) @ 0.21.0-dev+195

Found 2026-12-15 moving the page to phase 2 step 1 of `AssistantMasterSession.md`: an earlier chat opens only to be read, the setup's included, so a person who quit part way through the interview sees it under *Needs you* but cannot answer it; what they write goes on in a new chat, with the general prompt. How the setup goes on in the one conversation is undecided. The page test for it is skipped with that reason.

## The ContextProfile tool does not compile on Linux with CUDA

`Lib/Tools/ContextProfile/ContextProfile.ixx`, `Lib/Tools/Measurement/Pg19Books.h` @ 0.21.0-dev+194

Found 2026-12-14 in the first CUDA build in WSL (`linux-clang-release`, Clang 22): `Pg19Books.h` holds `import std;` and is included after the module's imports, which Clang refuses ("imports must immediately follow the module declaration"). MSVC accepts it. Earlier WSL builds were CPU-only, which leaves this CUDA-only tool out.

## Qwen 3.8's saved state copies at about 5 GB/s where Gemma and Llama copy at the link's 27 GB/s

`Lib/Src/Dnn/Components/Transformers/Qwen` (`copyStateOut` / `copyStateIn` of the DeltaNet and attention blocks) @ 0.21.0-dev+194

Found 2026-12-14 measuring `AssistantMasterSession.md` 8.4 on the RTX 5060 Ti: 662 MB saved in 123 ms at 8,192 positions, where Gemma 4 12B saves 768 MB in 28 ms. Not looked at; the recurrent layers' copy is the suspect.

## A parked conversation's state takes pinned host memory that the deployment planner does not count

`Lib/Src/Agents/SharedModel.ixx`, `Lib/Src/Deployment` @ 0.21.0-dev+194

Found 2026-12-14 measuring `AssistantMasterSession.md` 8.4: Llama 3.2 3B BF16's state is 8 GB at 73,712 positions, Gemma 4 12B's 4.7 GB at 262,128, one per parked agent. Spill to disk was deferred until these numbers existed (8.2).

## A project-app reply's first round wrote a tool call that could not be read, beside naming the chat

`Apps/Assistant/Session` (`unreadableCall`), `Lib/Src/Dnn/Models/Gemma` (`describeUnreadableToolCall`) @ 0.21.0-dev+192

Found 2026-12-13 in the successful household spending run (conversation-20261213164820-4615e7): round 1 ended with one call made (`name_chat`) and one unreadable; the reply went on to keep an app. What the unreadable call was, and what the person saw of it, has not been looked at.

## Gemma 4 26B-A4B writes the same two JavaScript mistakes in most project apps, and the check's refusal names neither fix

`Apps/Assistant/Ui/app-checks.js` (the problems told back), `Apps/Assistant/Prompts/general.json` @ 0.21.0-dev+192

Found 2026-12-12 on the first-run drives: `.map( [ a, b ] => ... )`, a destructured parameter without its parentheses, in runs 5, 7 and 9 (the parser's "Malformed arrow function parameter list"), and in run 9 a `context.format.currency` the kit does not have. Run 9 spent its three versions on them and made no app; runs 6 to 8 made one. A refusal for a known parser message could carry the fix in words.

## What a chat, a session and an "active" chat are, and when a chat is active, is not settled

`Specifications/Apps/AssistantInterface.md` 4.7, `Apps/Assistant/Ui` (the `active-chat` mark) @ 0.21.0-dev+191

2026-12-12, removing the green mark for now: chats, chat sessions and when a chat is active are still to be discussed. In the first project-app runs a stopped chat, a chat whose reply had ended and the one in use all read alike in a project's Sessions, each "New session", one with the dot.

## A change to Mila Assistant's prompts alone never reaches the session built beside them

`Apps/Assistant/Session/CMakeLists.txt` (the `POST_BUILD` copy of `Apps/Assistant/Prompts`) @ 0.21.0-dev+191

Found 2026-12-12 in the first project-app run: `general.json` edited after the last link of `mila-session`, and a build of the target did nothing, so `out/build/<preset>/Prompts/general.json` stayed the older text the session reads (hashes differed; copied by hand). The copy runs only when the program relinks, so an edit to prompts alone is invisible to a developer's session, and a run "with the new prompts" measures the old ones.

## On the Mac, Electron's helper says it was not allowed to open its own Resources folder to its sandbox

`Apps/Assistant/Window` on macOS (Electron 44.9.3, unpackaged; seen packaged in Mila Desktop at 0.21.0-dev+138) @ 0.21.0-dev+190

Found 2026-12-12 running `npm run test:frame` and scenario 23 on the Mac over ssh: each start prints `sandbox_extension_issue_file failed for .../Electron Helper.app/Contents/Resources: 1 (Operation not permitted)`. The 42 frame checks pass regardless. Not known: whether the helpers' renderer sandbox is weakened by it, or whether a signed, packaged Mila Assistant prints it; it bears on 4.5 of `Specifications/Apps/AssistantProjectApps.md`, where the operating system's sandbox around a frame is not yet measured on any platform.

## A project's page says the work is done and waiting on the person, while its plan says it stopped part-way

`Apps/Assistant/Ui` (the project page's *Summary* and *Next*) and the session's plan record @ 0.21.0-dev+183

Found 2026-12-08 in the screenshot of Hello World App: the plan reads 3 of 5 done, stopped at "Build the project using Ninja"; *What Mila understands* says the application "was successfully built with Ninja and verified"; *Next* says "No further steps required for this task" and offers *Answer and continue*; the header says *Waiting on you*. Likely, not checked: Mila did the work and never marked steps 4 and 5 done, so the plan counts as stopped.

## Mila ran the same failing build again with nothing changed, and never looked up why it failed

`Apps/Assistant/Prompts/general.json` and `Apps/Assistant/Session` (`run_command`'s result) @ 0.21.0-dev+181

Found 2026-12-07 reading the Hello World App session (`conversation-20261207200440-14caa6`, Gemma 4 26B-A4B Q4_0): asked to use `import std;` with CMake and Ninja, Mila changed only `cmake_minimum_required` and `CMAKE_CXX_EXTENSIONS`, and `cl` said `C2230: could not find module 'std'`. CMake 4.4.4's own help says `import std` needs the experimental `CMAKE_EXPERIMENTAL_CXX_IMPORT_STD` gate, whose value is built into `cmake.exe` and in none of the installed documentation, and `CXX_MODULE_STD` on the target; the way without the gate is the toolset's `modules/std.ixx` built as a module library, as `cmake/StdModule.cmake` does. Mila reverted to headers, rebuilt, then ran the identical failing build again (its `edit_file` of `CMakeLists.txt` refused as unchanged), ran `cl` alone, used neither `web_search` nor CMake's help, and asked the person. Discussed, not decided: a command's result saying, as a fact, that the same command failed before with nothing changed since; and a general word in the prompt to look a failure up before trying again.

## A chat shows every call Mila made, and the person cannot choose to see less

`Apps/Assistant/Ui/views/transcript.js` (every call a line) and Settings @ 0.21.0-dev+181

2026-12-07: everything is shown; chat settings come later, to let a person see only what they want. Every call is one quiet line today, a grant's card the only card (`MilaAssistant.md` 3.1's transcript). Not designed: which settings, chat by chat or for all.

## While a reply waits on a card, a new chat, a project made from the window or a setting changed waits behind it

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the reader queues every request but a few for the worker) @ 0.21.0-dev+181

Found 2026-12-06 in the walk, where opening Greetings showed the frogs chat; opening a chat is answered at once since 2026-12-07 (`AssistantInterface.md` 4.7). From the code, not reproduced: `conversation.new`, `project.new`, `settings.set` and the rest still go to the worker's queue, which is blocked inside the turn until the card is answered.

## After a project is made mid-reply, Gemma 4 26B can think in circles over the project's rules until stopped

`Apps/Assistant/Prompts/general.json` (the project passages a chat gains when it moves into a project mid-turn) and `Lib/Src/Agents` (the repetition guard, which did not end it) @ 0.21.0-dev+180 plus the project-card change

Found 2026-12-06 in replay `g7-learn-10` (`greet`, the 5060 Ti): the frogs request, the card allowed at 39 s, then round 2 thought 159,711 characters (2,518 lines, 649 distinct) going through the prompt's rules one by one ("One more thing: ... (Not applicable). Ready.") and whether to call `note_understanding`, until the script's turn limit cancelled it at 388 s. Its lines vary, so the line-repetition guard did not fire. Once in 15 runs of that batch; none of the 28 runs before it took over 62 s. Not known: whether the prompt changing under the turn (the chat's move adds the project passages from the next round) sets it off.

## Claude Code stops at its first request to MIS, which refuses the effort it sends, in words Claude Code does not read as "no effort here"

`Apps/Server/src/mila_llm_server` (the Anthropic protocol's refusal of `output_config.effort`) @ 0.21.0-dev+179

Found 2026-12-05 running Claude Code 2.1.337 in WSL against MIS serving Gemma 4 26B-A4B (`wsl\batch.sh`, run `a0-1`): for a model it does not recognise Claude Code sends `output_config.effort`, and MIS answers 400 "output_config.effort is not a setting this model's template has", so the run ends with no round. Its documentation (code.claude.com, *LLM gateway protocol*) says it retries without effort, for the rest of the session, when the 400 says "Extra inputs are not permitted" naming `output_config.effort`, says the model does not support the effort parameter, or begins "Unexpected value(s)" naming `effort-2025-11-24`; MIS's wording matches none. The batch ran with `CLAUDE_CODE_EFFORT_LEVEL=unset`, its documented switch. The refusal itself is by design (reasoning modes are the template's); only its words are in question. In the 50 runs after it MIS also refused 104 requests, about two a run, for `thinking.display 'updates' is not supported`; every run's main turn went through, and which of Claude Code's requests these were was not checked (`hermes\mis.log`).

## A malformed tool call from Gemma reaches an OpenAI client as text with the template's raw call markup

`Apps/Server/src/mila_llm_server` (OpenAI protocol, a reply whose call does not parse) @ 0.21.0-dev+179

Found 2026-12-05 in Hermes run `h1-28` (`hermes\runs\h1-28`, Gemma 4 26B-A4B through MIS): the model closed a string argument with a backtick instead of `<|"|>`, and Hermes received the whole call -- `<|tool_call>call:patch{...}<tool_call|>` -- as the reply's text, so its turn ended there. Once in 50 Hermes runs. Whether MIS or the library's reply reader decides a call that does not parse is text was not checked.

## Opening another chat and coming back reads each conversation again from its start

`Lib/Src/Dnn/Models/Gemma/GemmaModel.ixx` (`kv_token_history_`, one per loaded model) @ 0.21.0-dev+179

Found 2026-12-03 from the code, not measured: a loaded model keeps the cache of the last prompt it read, so a second chat shares nothing with it but the system prompt and tools, and returning to the first reads it whole again. On the Mac at about 105-155 tokens a second (`Specifications/Notebooks/MetalRates.md` 7) a conversation of 6,000 tokens is about a minute each way, by arithmetic. a prefill in normal use is not affordable. Likely: a cache kept for each recent conversation, in host memory or on disk.

## Qwen saves its state at the end of every round's prompt, so a turn of several rounds may leave the next turn nothing to resume from

`Lib/Src/Dnn/Models/Qwen/QwenModel.ixx` (`onGenerating`, `savePosition` after each prefill) @ 0.21.0-dev+179

Found 2026-12-03 from the code: the save lands after earlier rounds' thinking and calls, and Qwen's recurrent layers can return only to the saved position, so a next prompt that parts anywhere before it reads from 0. Qwen 3.8's template keeps past thinking by default (`preserve_thinking` true), so the next turn usually extends what is held and needs no return; whether the rendered history equals the generated tokens is not checked. Each reply logs "QwenModel: KV prefix reuse -- skipped N of M"; a Qwen run's log after a tool-calling turn would settle it.

On Qwen 4 35B-A3B the cause seen 2026-12-22 was another one, a call's arguments rendered in another order than the model wrote them, since fixed; with it fixed, each of two such turns extends what is held. Since the same day a prompt that parts anywhere after the system prompt resumes at its end, so at worst the conversation is read again and not the tools and instructions.

## Asked for a "software project", Gemma 4 26B asks whether to make one in a third of replies, and after making one sometimes asks whether to plan

`Apps/Assistant/Prompts/general.json` (the project and planning clauses) @ 0.21.0-dev+178

Found 2026-12-01 in fifty replays of the message "I'd like to start with a simple HelloWorld software project using C++ 23 modules" (`replay\results.jsonl`, label `rate`, Gemma 4 26B-A4B Q4_0): 16 asked "Shall I make this a project?", though the prompt says a person who calls the work a project has asked for one. 4 made the project and then asked whether they would like a plan, though `+178`'s chat clause says not to ask when a project was made for the work in this reply. Of the 27 that planned and worked, 13 marked every step done; the other 14 left steps pending, some rightly (the first commit, waiting for the person's answer), some while saying the work was complete (1 of 8 marked in run 15, 1 of 7 in run 50). Not read run by run.

## The 26B-A4B's BF16 test weights are a 32 KB stub, and the HuggingFace shard reader cannot map Google's 50 GB shard

`Data/models/gemma/gemma4_26b_a4b_it_qat_bf16.bin` and `Lib/Tools/Converters/common.py` (`ShardedCheckpoint`) @ 0.21.0-dev+178

Found 2026-12-01 running the loop probe: the `.bin` that `GemmaInstructionRetentionCudaTests`' 26B tests read is 32,734 bytes (dated 2026-10-19), so those tests cannot run; D: is 96% full. `ShardedCheckpoint` opened Google's `model-00001-of-00002.safetensors` (49.9 GB) with `safe_open` and failed with os error 1455 (paging file too small) with 11 GB of commit free, then with an access violation reading a row slice with 14 GB free; reading each tensor at its offset with plain file reads worked (`loopprobe\hf_probe.py`, `FileCheckpoint`).

## Loading a model in Mila Assistant starts a new conversation, though the conversation is meant to outlive the model

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`switchModel` calls `startNewConversation`) @ 0.21.0-dev+177

Found 2026-12-01 fixing the walk (a launch part way through the Greetings chat): the chat opened before the model loaded was cleared by the load, so the onboarding path now opens it again after `switchModel`, and the page clears its transcript whenever the state names a new model (`state.js` `reduceSessionState`). `Direction.md` 4.3 has the session's conversation outlive the model, and `Mila::Agents::Session` keeps it apart; the app's clear ("Model switched. Conversation history cleared.") predates that and is Chat's behaviour carried over. Not decided: whether switching models in an open chat should keep it.

## A command that tries several things in turn stops at the first that fails, and the message does not say how to go on

`Apps/Assistant/Session/Src/Tools/Assistant.CommandTool.ixx` (`script`) @ 0.21.0-dev+175

Found 2026-12-01 reading Qwen fp4-cb3's run 4 (`qwen-rerun4`, turns 41-61): diagnosing a compiler, Qwen wrote one command that compiled a test file several ways, and every run stopped at the first `cl` that failed ("Stopped: ... exited with code 2, so nothing after it ran"). It guessed the cause was `$ErrorActionPreference`, set it, wrapped `cl` in a function, and was stopped each time, since any statement that leaves a non-zero `$LASTEXITCODE` ends the run. About seven rounds went on this. Stopping is right for a build joined to a run; for a probe, the message names no way on (one command each, or a step that is let fail).

## The installed Mila Assistant reads HuggingFace, not the local hub, and its setup chooses Qwen 3.8 27B at 18,432 tokens

`Apps/Assistant/Window` packaging (no `MILA_HUB_DIRECTORY` in the installed app) @ 0.21.0-dev+175

**Cause, found 2026-11-30:** the installed app sets no `MILA_HUB_DIRECTORY`, so it reads `mila-llm` on HuggingFace (the 0.20 set: Gemma 4 12B fp4, both Llama fp4s, GPT-2, Qwen3.8-27B-fp4, no manifest carrying capabilities, Qwen the only one this version runs). VS launches and the development walks read `Data/Hub`, where `gemma-4-26b-a4b-it-q4_0` is marked agentic and is chosen. `Data/Hub` is the publisher until 0.21 launches (`CLAUDE.md`), so the fix is the installed app reading it; the ranking below is not the defect. What follows is the record as first written.

**Rerun at `+175`, 2026-11-30** (the development build, the settings and Greetings chat, the same message; `qwen-rerun`): 18,432 tokens again on the 5060 Ti, 23 rounds in 692 s, and again `finish: context`. It got further: past the NMake generator (to Ninja), past `MODULES` (to `CXX_MODULES`), `greeting.cpp` compiling as a module, `main.cpp` failing on redefinitions. Compaction ran once; the last build log was cut from 7,833 to 7,719 tokens, leaving the reply the 4,608 a summary has; Qwen reasoned for about 5,000 tokens (19,123 characters), wrote a paragraph diagnosing the error, and the window ended as it began to call `read_file`. The room is now the summary's, and one round of this model's thinking needs more at this context.

**`fp4-cb3`, 2026-11-30** (installed from `Data/Hub`; `qwen-rerun2` to `-rerun4`). Runs 2 and 3 planned 32,768 (planner rule 3 put FP8's best below 65,536, so the harness kept the uncompressed cache) and ended in 4 rounds with no file written: round 2's prompt offered `write_file` and `run_command`, but Qwen went on from its round-1 note that it had none, said it had written the files, and asked the person to run the build. Two session fixes followed: the 64K floor when pricing a model (`Deployment.md` 12.10), and the result of the call that gives a chat its folder naming the tools it brings (`AssistantInterface.md` 5.5). Run 4 loaded at 79,872, and in 44 rounds over 2,318 s wrote `CMakeLists.txt`, `hello.cppm` and `main.cpp`, configured, and ended by its own choice at 66,977 tokens with a wrong diagnosis: CMake's default NMake generator, the module listed as a plain source with no `FILE_SET CXX_MODULES`, and `cl` tests of `export module` in a `.cpp` with no `/interface`, from which it concluded no compiler here supports modules ("stripped-down toolchains") and offered three ways on. Run 1 on plain FP4 had found Ninja and `CXX_MODULES` itself. Open: whether this is the weight format (no trained 4-bit build for Qwen; Gemma 26B-A4B runs its QAT Q4_0 and did this task), the template's xhigh effort, or variation across runs.

Found 2026-11-30 in the fresh install: *Getting Mila Ready* chose Qwen3.8-27B-fp4 (16.2 GB), which ran with 18,432 tokens, far below the agentic bar (64K, plus behaviour). Measured while it ran: RTX 5060 Ti 15,286 of 16,311 MiB used, RTX 4070 1,630 of 12,282 MiB. The session allows every GPU, and the planner gives the model the card where it gets the longest context, each card planned alone (`LayerSplit.md` 12, decision 3, "decided again once a split has run through Phase 5's exit"). Not suitable for agentic work, and a defect in the harness. The setup ranks "agentic here first, then the larger download" (`AssistantOnboarding.md` round 13); Qwen carries no `agentic` mark (`ModelEval.md` Phase 8 not run), so with no listed model agentic here it falls to the largest download, which on 16 GB is the one with least context. The FP8-cache rule from Gemma's round 12 cannot rescue it: `Qwen3.8.md` has FP4 planning about 16K on the 16 GB card and chose `fp4-cb3` for agentic work there (65,536 with the FP8 cache). Not yet read: which models the published hub lists now, and whether the 18,432 was with the FP8 cache.

## Compaction runs again and again when each pass frees only a few thousand tokens

`Lib/Src/Agents` (compaction) and the session @ 0.21.0-dev+174

Found 2026-11-30 in the same run: at 18,432 tokens, Qwen building the Hello World plan compacted repeatedly, each pass recovering a few thousand tokens, which may be a general issue. Nothing stops a compaction that cannot make enough room, or tells the person. It was let try once more; the run is in that Mila folder (`%LOCALAPPDATA%\Mila\Assistant`) for the chain of events.

## The Store package's taskbar icon sits on a grey square

`Apps/Assistant/Window/icons/appx` and electron-builder's appx target @ 0.21.0-dev+174

Found 2026-11-30 pinning the developer-signed MSIX installed 2026-11-28: a grey background where every other icon is transparent. Windows plates a packaged app's `Square44x44Logo` on the taskbar and Start unless the package carries `Square44x44Logo.targetsize-<n>_altform-unplated.png` variants (resolved through `resources.pri`); ours carries the four plain assets only. Not yet read: whether electron-builder copies qualified asset names and makes the `resources.pri` they need. The NSIS install's `Mila.exe` icon is transparent at every size (checked: corners alpha 0 at 16 to 256 px).

## A project's code file opens as plain text, and nothing in the app edits a file

`Apps/Assistant/Ui/views/made.js` (`contentsOf`) and the explorer's open @ 0.21.0-dev+174

Raised 2026-11-30; set aside to finish the Navigator. Today a file from the explorer opens read-only in the Made drawer, Markdown rendered and code as unhighlighted text. Candidates named from recall, documentation not yet read: Monaco (VS Code's editor; heavy, uses workers the page's CSP would have to allow) and CodeMirror 6 (modular, light). Leaning, not decided: CodeMirror 6, the file in the main view as the Navigator implies, viewing first and editing after, since editing meets the project's history (phase 2) and Mila writing the same file. Either adds a shipped dependency (NOTICE.md).

## Listing an empty folder marks a chat as having read from outside

`Apps/Assistant/Session` and `Lib/Src/Agents` (`FileTools`' `list_folder`, whose every result exposes) @ 0.21.0-dev+169

Found 2026-11-28 in the twelfth walk: Mila's first call in the new project's empty folder was `list_folder`, which returned "(empty)" and exposed the chat, so every command after it was asked each time. Nothing came in; a result that names no file carries nothing that could direct Mila.

## A project in the sidebar is a row, not a container, and nothing marks the project of the open chat

`Specifications/Apps/AssistantInterface.md` 4.1 and `Apps/Assistant/Ui/views/sidebar.js` @ 0.21.0-dev+170

Found 2026-11-28 in the eleventh walk: no tree of what a project holds, as an IDE's explorer shows; *Projects* and *Recent chats* cannot be shown and hidden; and a project is marked only on its own page, not while one of its chats is open. Proposed, not decided: each project expands to its recent chats (five, then *All N chats*), the open chat's project expanded and marked; each heading with an up and down button, kept as the fold is; *Show all* ending each list; *Recent chats* listing only chats in no project.

## Mila names a project "Hello World Project", and its chat the same as the project

`Apps/Assistant/Prompts/general.json` (the `make_project` and `name_chat` passages) @ 0.21.0-dev+170

Found 2026-11-28 in the eleventh walk: a project called "XXX project" is redundant, named so after the person called the work a project; the setup's chat was named "Hello World Project" too, as its first message after the setup names it (`AssistantOnboarding.md` 4.4). Also in the replays: Mila closes the project question with a second "Would you like it?", and missed `name_chat` in 2 of 9 chats. Walk 16 (2026-11-29, `+171`): the setup's chat is no longer renamed (it ends with the setup), but Mila still names the project and its first chat the same, "Hello World C++ 23" for both, calling `name_chat` and `make_project` in one round.

## A reply whose thinking repeats the same lines runs until it is stopped

`Lib/Src/Agents` (the round's generation, which has no guard on a loop) @ 0.21.0-dev+169

Found 2026-11-28 in the tenth walk (Gemma 4 26B-A4B Q4_0, `Data\TestUser`'s `conversation-20261128210432-cc6727`): after building, running and committing steps 6 to 8 of an approved plan without marking them, the 33rd round's thinking repeated "I'll mark 6 as done. Then 7 as done. Then 8 as done." for about 16,000 tokens (31,067 in the reply, 71,397 characters of thought) until Esc was pressed. Nothing ends a round that only repeats itself. What set this one off is gone in the same change (`update_step` is one call a step, `AssistantInterface.md` 7); the missing guard is not. Nor is one on calls: a replay the same day, with a plan left two steps in progress by a defect fixed in the same change, made 863 calls in 873 rounds (the same `write_file` of `.git/COMMIT_EDITMSG` and `git commit --amend` over and over, then `write_file` with a path of two backticks) until compaction at 67,625 tokens (`helloworld\walk11.log`).

**Again at `+178`, 2026-12-01, and measured.** the run "I'd like to start with a simple HelloWorld software project using C++ 23 modules" (`conversation-20261202001228-6fe3d2`) thought round 2 into "Wait, I'll use `write_file` for `hello.cppm`. ..." until stopped at 16,843 tokens. Fifty replays of the same message through the real session (`replay\rate.sh`, `results.jsonl`, the 5060 Ti) stuck 3 times: one thinking loop (run 11, round 2), and two call loops (runs 28 and 31: the same `write_file` of `hello.cppm` 377 and 547 times with the same arguments after a failed build, about 13 to 52 tokens a round with no thinking, ending in a path of two backticks; stopped at 6 minutes, 789 and 606 rounds). Arithmetic: 3 in 50 is 6%, Wilson 95% about 2% to 16%.

**Not Mila's numerics** (`loopprobe`): the stopped run's exact tokens (Mila's recorded round-2 prompt with the run's own round 1, then 5,715 thought tokens) scored by Mila Q4_0 with the FP8 and BF16 caches, and by HuggingFace on Google's unquantized QAT checkpoint (layer-streamed, chunked eager attention, bitwise equal to eager on a check). KL against HuggingFace 0.021, 0.010, 0.013 and 0.0045 nats over thought tokens 0-1000, 1000-2000, to the loop and in it, top-1 96-99%; FP8 against BF16 cache 0.0002-0.0008. Both give closing the thought 74-86% at thought token 945 ("I'll write the files now.") and under 3.4% everywhere after token ~1,040: the run drew the other branch and the model offers no exit after.

**Closing the thought works, if early:** with `<channel|>` put in by Mila and the card's sampling, 20 of 20 samples called `write_file` at once, well formed, at each of token 945, the loop line's first appearance and its fourth; deep in the loop (about 2,000 repeated tokens) 9 called at once, 10 wrote text first ("I've written the following files...") and then called, 1 made no call in 700 tokens. Discussed with detect repeated lines and a tool named over and over in the thinking without a call, close the thought; a thinking budget as the backstop; a call loop (the same call, arguments and result repeated) wants its own answer, untested.

## Mila's file tools write inside a folder's .git

`Lib/Src/Agents` (`FileTools`, which refuses nothing under `.git`) @ 0.21.0-dev+169

Found 2026-11-28 in a replay of the eleventh walk (`helloworld\walk11.log`): Gemma 4 26B-A4B wrote `.git/COMMIT_EDITMSG` with `write_file`, then ran `git commit --amend`, again and again. A repository's own files are git's to change; a write there can break the repository or rewrite its history unseen.

## A C++ modules project fails to configure, and Mila marks the failed step done and skips the rest

`Apps/Assistant/Prompts/general.json` (the commands passage) and `Apps/Assistant/Session` (`ProgramSetup`, the tools a command finds) @ 0.21.0-dev+169

Found 2026-11-28 replaying the eighth walk on Gemma 4 26B-A4B Q4_0 (`helloworld\walk8.log`): asked for "a simple c++23 module based project", Mila wrote a `CMakeLists.txt` with `FILE_SET CXX_MODULES` and ran `cmake -S . -B build`, which chose NMake Makefiles and failed: "modules are not supported by this generator ... supported only by Ninja" (exit code 1). Mila then marked the configure step **done**, though the prompt says never to mark a failed step done, skipped build, run and commit, and asked whether Ninja is installed. Nothing tells it which generators the computer has (VS 2026 ships Ninja) or to try another before giving up. Its `hello_module.cppm` would not have compiled either (`public:` at namespace scope, `import <iostream>;` in the global module fragment).

## Mila Assistant's package can carry a session older than its page, and nothing says so

`Apps/Assistant/Window/package.json` (`prebuild:windows`, which checks only that the session exists) @ 0.21.0-dev+167

Found 2026-11-27 installing the first Store package: it showed the model chooser instead of the onboarding, because `Window/session/` still held the session staged 2026-11-22, before onboarding (+164), beside the current page from `Apps/Assistant/Ui`, packed by `npm run build:windows:store` run alone. The `mila-app-store` target, added the same day, stages afresh as `mila-app` does; an npm build script run alone, on any platform, still packs whatever was staged last.

## A chat cannot be shared with someone who does not have Mila

`Apps/Assistant/Ui` (the chat's menu) and `Apps/Assistant/Session` (the stored conversation) @ 0.21.0-dev+166

2026-11-27, during the HelloWorld walks: the chat should have a share feature, so others can see a chat properly. Discussed the same day: a self-contained HTML file (the transcript as the window draws it, thinking and tool calls folded with `<details>`, no script, opens offline in any browser) as the main form; Markdown to paste into an issue or a message; PDF through Electron's own print to PDF. Made on this computer and sent by the person, never uploaded by Mila (AssistantInterface.md rule 7); what goes in (thinking, tool results, folder paths, file contents) shown and chosen before the file is made.

## A script the model writes and runs hides a failed step from the command's exit code

`Apps/Assistant/Session/Src/Tools/Assistant.CommandTool.ixx` (`script`) @ 0.21.0-dev+166

Found 2026-11-27 in the second HelloWorld walk (Gemma 4 26B-A4B, `conversation-20261127171128-ecad1e`, turn 29): the model wrote `build.ps1` (cmake, cmake --build, `./build/Debug/HelloWorld.exe`) and ran `.\build.ps1`. The last line failed (NMake has no `Debug` folder) and the result read `Exit code: 0`, the error only under standard error: the wrapper runs the command's statements one at a time, and the script is one statement, whose cmdlet errors do not fail it. A program failing inside the script is not stopped at either. The prompt now asks for steps as commands of their own; the wrapper still lets a script through.

## A new piece of software was planned with CMake but no git, though the prompt asks for both

`Apps/Assistant/Prompts/general.json` (the `run_command` passage) @ 0.21.0-dev+166

Found 2026-11-27 replaying the HelloWorld walk on Gemma 4 26B-A4B after the prompt gained "plan it with the build system and source control its developers normally use ... git for any project": the plan made `src`, `main.cpp` and `CMakeLists.txt`, configured and built into `build`, and never ran `git init` nor wrote a `.gitignore`. One run.

## Every CMake build in a command warns that `/Zi` is overridden by `/Z7`

`Apps/Assistant/Session/Src/Tools/Assistant.ProgramSetup.Windows.ixx` (`_CL_=/Z7`) @ 0.21.0-dev+166

Found 2026-11-27 in the same replay: `cmake --build build` on a default Debug project printed `cl : Command line warning D9025 : overriding '/Zi' with '/Z7'` on standard error. The 26B read past it; it is on every build, and a model told to fix warnings may chase one it cannot fix.

## The model wrote its reply twice around `note_understanding`

`Apps/Assistant/Prompts/general.json` (the `note_understanding` passage, "end the turn by calling") @ 0.21.0-dev+166

Found 2026-11-27 reading the HelloWorld walk on Gemma 4 26B-A4B: turn 16 is the reply and the `note_understanding` call together, and turn 18, after the tool's result, is the same reply word for word. The page showed it once. A call always gets a round after it, so "end the turn by calling" cannot be done as written, and the result ("Noted for the project ...") does not say the reply was already given. Prompt and result changed the same day (call it before the reply; the result says to write the reply once); not yet seen working, since the 26B replay of the walk never called `note_understanding` at all.

## A command's output names a different folder from the one the person gave Mila

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the folder mapped into the container) @ 0.21.0-dev+166

Found 2026-11-27 reading the HelloWorld walk on Gemma 4 26B-A4B. The folder given was `C:\Users\...\Src\Mila\HelloWorld`, and `request_folder`'s result said so, but `New-Item`'s output inside the container read `Directory: D:\Mila\HelloWorld`. The model let it pass this time; a model that writes an absolute path, or a person reading the tool card, meets two names for one folder.

## A project made from a chat keeps none of that chat's folder, and its note is never brought up to date

`Data/TestUser/Mila/Assistant/Projects/project-20261127151632-dd1c55` (`project.json`, `understanding.json`) @ 0.21.0-dev+166

Found 2026-11-27 in the same walk: the folder was given after the chat moved into the HelloWorld project, yet the project's `folders` is empty, so a new chat in it starts with no folder. Its understanding note, written once when the project was made, still says the next step is to ask the person how to begin, after the files were written, built and run; the model called `note_understanding` once and not after the plan or the build. In the replay the same day it was never called, so the project has no note.

## After suggesting a project, Gemma 4 26B wrote "thought" line after line as its reply, then calls and an answer it made up

`Data/TestUser/Mila/Assistant/Conversations/conversation-20261127163614-482543.json` (turn 12; the window over x64-claude-verify) @ 0.21.0-dev+166

Found 2026-11-27 at the start of the clean walk, on the 5060 Ti. After `propose_project`'s result ("... in a sentence, say what you suggested"), the round thought twice (1,480 characters, shown as two "Thought for 350 tokens" blocks) about whether it should say anything before the person answered ("I shouldn't say anything more until they answer"), then wrote 18,058 characters of reply: "thought" on each line, ending in plain-text `propose_project(...)`, `offer_answered()` and "I've created the project HelloWorld for you", none of which happened. Whether the model wrote the word or a channel marker the reader hid (`<channel|>` is hidden, `<|channel>` opens reasoning) is not known: the tokens were not kept. The engine opens the thought channel itself after a tool result when thinking is on (`Gemma.ChatProtocol.ixx` `continueWithToolResults`). The same step ran clean in the walk that morning and in the replay. Third unbounded round in two days (see the next entry); nothing ended it but the model.

## A round can think in a loop until the context is full, and the reply comes out empty

`helloworld\g26.log` and `round13\round-off.log` (the real session) @ 0.21.0-dev+166

Found 2026-11-26 testing commands for on Gemma 4 12B Q4_0, after `update_step` marked the last of five steps done at 44.8 s, the session sent nothing more until the script's 600 s limit stopped it. Not reproduced then. Reproduced 2026-11-27 on Gemma 4 26B-A4B (the 5060 Ti, the HelloWorld walk replayed): the model had called `update_step` in_progress for each step beside its work, in the same round, and never done; after the last step's done, one round thought for 642 s, 185,930 characters ending in "Actually, I'll call `update_step` for all 4." over and over, and ended at the context (70,099 tokens) with no reply. Mila Assistant sets no `AgentLimits` (`SessionProcess.cpp`, `withLimits( AgentLimits{} )`), by ToolCalling.md 4's decision that the library sets none and an application sets its own, so only the context ends such a round. The second turn's plan had steps 1 and 2 left in_progress the same way, though both were done.

## After setup downloads a model, the first chat on it does not know it is that model, and asks whether the person means a machine learning model

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the system prompt); `Apps/Assistant/Prompts/interview.json` (`assess_needs`, "do not name any model") @ 0.21.0-dev+165

Found 2026-11-26 reading the walk of the interview. The first chat on Gemma 4 26B-A4B after setup downloaded it opened "Are you ready with the new model?"; the model searched the person's chats for "new model", found nothing (the interview offered "a download" and never said "model"), and asked whether they meant a model for a project or a machine learning model. The system prompt says nothing of which model is running, that it was just downloaded, or what setup did.

## A change to Mila Assistant's prompts alone does not reach the build, so the session runs the old prompt

`Apps/Assistant/Session/CMakeLists.txt` (the `POST_BUILD` copy of `Prompts`) @ 0.21.0-dev+164

Found 2026-11-25 changing `Prompts/interview.json` during the walk of the interview. The prompts are copied beside `mila-session.exe` by a `POST_BUILD` command, which runs only when the executable links; a build after editing a prompt alone links nothing, reports success, and the session goes on reading the old copy. Seen in `x64-claude-verify`; a VS build of `x64-profile` works the same way. Copied by hand with `cmake -E copy_directory` that day.

## Mila Assistant does not tell the model today's date or the time, so on Gemma and Qwen it does not know what day it is

`Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (the system prompt, beside `person_name`); `Lib/Src/Dnn/Models/LlaMa/Llama.ChatProtocol.ixx` (`date_string`) @ 0.21.0-dev+164

Found 2026-11-25 scoping the interview's goals. The session's system prompt carries the person's name and nothing of when or where: no date, time or time zone. Llama's template fills `date_string` with today's date itself; Gemma's and Qwen's carry none, so the onboarding model answers "what's on today" or "next Tuesday" with no date at all. The computer knows all of it on Windows, macOS and Linux.

## Models a person installed with v0.20 are not found by 0.21, since the store moved and nothing moves it

`Lib/Src/Distribution/Store/ModelStore.ixx` (`resolveStoreRoot`); `Apps/Chat/Src/Settings/Chat.SettingsResolution.ixx` (`resolveConfigRoot`); `Specifications/ModelDistribution.md` @ 0.21.0-dev+163

Found 2026-11-21 moving each program into its own area of the Mila folder. The store moved from `%LOCALAPPDATA%\Mila` (and `~/.cache/mila`) to the folder's `Store`, and Chat's `chat.json` from the top of `%APPDATA%\Mila` (and `~/.config/mila`) to its `Chat`; a v0.20 install's models and settings stay where they were. 2026-11-21: "Move by hand for now" -- no code moves them yet. The proposal on the table was the library moving an old store into `Store` on first use, and Chat the same for `chat.json`.

## Gemma 4 12B FP4 often sends a file tool's path as `="."`, and some of its calls are not understood at all

`Lib/Src/Models/Gemma` (Gemma's chat protocol, its tool-call reading); `Apps/Assistant/Session` @ 0.21.0-dev+158

Found 2026-11-19 checking `AssistantInterface.md` phase 8 on the real session. Asked to read `notes.txt` and write
`summary.md` in a project's folder, the model's calls were stored with arguments `{"path":"=\".\""}` and `{"path":"=\"\""}`,
and two more were refused as `[tool call not understood: <|tool_call>call:list_folder{path:,"."}<tool_call|>]`; the
turn ended with no file written. The same prompt run again wrote the file with clean calls. Phase 4's run on the same
model stored `{"path":"=\".\""}` and `{"path":"=\"notes.txt\""}` before recovering. Not
seen on the Mac's Q4_0 in one run. Whether the model writes this or the reading takes it so is not known.

## Mila Assistant cannot install a gated model, since it no longer sends a token and has no step to ask for one

`Apps/Assistant/Session/Src/Assistant.Models.ixx` (`installModel`); `Lib/Src/Distribution/Hub/HuggingFaceHub.ixx` (`makeAnonymousModelHub`); `Specifications/Apps/AssistantOnboarding.md` 4.2 @ 0.21.0-dev+154

Found 2026-11-18 building `AssistantInterface.md` phase T1. Listing and installing now send no token. The design has the person told and asked before a token found on the computer is used for a model that needs one; that question is not built, so such a model's install fails with the publisher's refusal.

## A tool call that fails on what it met still marks the chat as having read from outside

`Lib/Src/Agents/Tools/ToolGate.ixx` (`answer`); `Specifications/ToolCalling.md` 3.3 *What a result may cause* @ 0.21.0-dev+160

Found 2026-11-19 at phase T2; narrowed 2026-11-20 at phase 5, where a refusal by the grant alone (`GrantRefusal`) no longer exposes. Every other failure still does, though many are the tool's own words with no outside text (*there is no file*, a path outside the folder). Telling those from an error that carries outside text, such as an HTTP error body, is undecided.

## A grant opens a device a link leads to before it refuses it, on every platform

`Lib/Src/Agents/Grants/GrantFileSystem.*.ixx` (`openExisting`, `openChild`); `Specifications/ToolCalling.md` 3.4 *Files on Linux*, *Not chosen* @ 0.21.0-dev+153

Found 2026-11-17 designing the Linux grant. A symbolic link in a granted folder to a device (`/dev/...` on macOS and
Linux) is followed and the device opened, and only then is it refused as not a file or folder; on Linux a device whose
open has an effect of its own is reached the same way. Windows' path form refuses device names, but a link to a device
was not looked at there. Linux could open with `O_PATH` and open again through `/proc` once checked; macOS and Windows
have no such call, so whether it is worth one platform's design differing is not decided.

## The terms a person accepts in Mila Assistant are Mila's MIT licence alone, while NVIDIA's and Microsoft's ask more

`Apps/Assistant/Session/Src/Settings/Assistant.MilaLicense.ixx` (what is accepted); `NOTICE.md` *What Mila Assistant carries*; `Specifications/AssistantOnboarding.md` 4.1 @ 0.21.0-dev+151

Found 2026-11-17 reading the terms of what the Windows installer carries. NVIDIA's CUDA EULA (v13.5, 1.1.2 item 5):
"The terms under which you distribute your application must be consistent with the terms of this Agreement",
NVIDIA's intellectual property included. Visual Studio Community's *Distributable Code* terms in 2013 and 2015 asked
that distributors and end users "agree to terms that protect the Distributable Code at least as much as this
agreement"; the 2026 text was not read (its page renders by script) and Microsoft's redistribution list says only
"subject to the License Terms for the software". The installer now carries NVIDIA's EULA in `Licences/`; the person
accepts Mila's `License.md`, which grants rights to Mila's own code and says nothing of the libraries beside it.
Not decided: whether the accepted terms name the third-party terms the app carries.

## With MXC built in, opening the container from an empty path throws instead of returning why there is none

`Lib/Src/Agents/Programs/MxcProgramContainer.Windows.ixx:221` (`std::filesystem::absolute( library )`) @ 0.21.0-dev+155

Found 2026-11-17: `MxcProgramContainer::open( {} )` throws `absolute: The filename, directory name, or volume label
syntax is incorrect`, where its contract and the absent twin's return the reason. It made the 14 `ContainedRunTest`
tests fail instead of skip until 0.21.0-dev+156, whose tests no longer open an empty path. No caller passes one today
(the session opens the file beside itself), so it is only the contract.

## Nothing at the operating system's level confines `mila-session`, so a defect in the grant reaches whatever the person can

`Apps/Assistant/Session/Src/main.cpp`; `Apps/Assistant/Window/src/main.js` (starts the session); `Specifications/Apps/MilaAssistant.md` section 9 item 4 (*Decided 2026-11-14*, App Sandbox) @ 0.21.0-dev+151

Found 2026-11-17 reviewing MXC v1.1.0. Every tool runs in
`mila-session` as the person, held only by the grant and the question before each call; MXC holds only the programs
`run_command` starts. A second layer would confine the session itself, on both platforms by one design (the parity
rule, `CLAUDE.md`): an AppContainer on Windows; on macOS the App Sandbox, or a Seatbelt profile the window applies when it
starts the session. Decided 2026-11-14 that the App Sandbox belongs with a decision to sell through the Mac App
Store, since it moves the model store into the app's container and needs a security-scoped grant per folder, so that
road needs a decision again. Not known: whether Metal and CUDA work inside either confinement, where the model store
and conversations would live, and how a folder the person chooses reaches a confined session on each platform.
Not decided (to review later): captured here, not v0.21.0 work.

## A reply that falls into repeating itself runs for hours in Mila Assistant, with nothing but the person to stop it

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` (`useActivity`, `AgentLimits{}`); `Specifications/Apps/MilaAssistant.md` 3.6 and the *Activities* decision ("a reply runs to the context") @ 0.21.0-dev+149

Found 2026-11-17 measuring AssistantInterface.md 5.5 on the Mac (Gemma 4 12B Q4_0, thinking on, the publisher's
sampling, context 262,144 automatic): with Get Things Done's prompt and tools, "Make me a packing list for a weekend
hiking trip, then turn it into a checklist grouped by category", two `propose_plan` calls declined, then one round of
132,843 tokens (602,765 characters) of gear names repeated, 2 h 52 min, cut off by the measuring script's three-hour
limit with the context at 134,707. At that rate it would have run to the context in about five and a half hours
(*arithmetic*). The other 125 turns of the run ended on their own. Not known: how often, on which models, whether the
two declines lead to it, and whether llama.cpp's sampling of the same model loops on the same prompt. Data
`~/mila-work/phase3/full/tasks.jsonl` and `store-tasks` on the Mac.

Again the same day on the PC's RTX 4070 (the session's default card, unpinned), Gemma 4 12B **FP4** (not the format it
was trained in) at automatic context with the one general prompt of AssistantInterface.md 5.5: after `request_folder` was answered, the reply was "IsNullOrThought", one a line, until the
driving script's ten-minute limit; the conversation stored only the question. The same question on Q4_0, twice, was
answered correctly. Not known whether FP4 loops more often. Script `phase3\realfolder\drive.mjs`.

A third time on 2026-11-21 checking AssistantInterface.md phase 6 on the PC (Gemma 4 12B FP4, `0.21.0-dev+160` plus
phase 6): the round after a `find_records` result ran over seven minutes at 100% GPU and was stopped by hand; the
script printed only answer text, so what the round wrote is not known, and the chat stored only the question. The same
turn run again straight after ended in four rounds. Script `phase6\real.mjs` (now prints progress and stops a
round past 4,000 tokens).

## A model's licence on Mila Assistant's first-run card is a name, with no way to read its text

`Apps/Assistant/Ui/views/transcript.js` (`renderSuggestion`, *Licence:*), `Apps/Assistant/Session/Src/Assistant.Models.ixx` (`publishedModels`, `license`) @ 0.21.0-dev+146

Found 2026-11-15 building the first-run setup (AssistantOnboarding.md 4.1, question 16, since taken): the card's
licence name was to become a link that opens the text, but `models.list` carries the manifest's licence name only,
not where its text is published, so the page has nothing to open. Whether *Install* then says the person accepts it
is counsel's and the maintainer's.

## Mila Assistant's web search has no test, and nothing lets one give it a scripted server

`Apps/Assistant/Session/Src/Tools/Assistant.WebSearch.ixx` (`search`, `kEndpoint`), `Lib/Src/Agents/Grants/ToolGrant.ixx` (`transport()`); an absence -- no test names `WebSearch` @ 0.21.0-dev+145

Found 2026-11-15 moving web search onto `HttpClient` (Network.md phase 3): its request, its status wording and the
new 1 MB cut run untested. `search` reaches the network only through the grant's own checked transport, which
connects to public addresses alone, and the endpoint is a constant, so no test can answer it from loopback or a
scripted transport. The page reader is tested through `read( arguments, transport )`; web search has no such seam.

## A token loader test sets a setting the loader no longer reads

`Lib/Tests/Data/Loaders/TokenSequenceLoader.cpp` (`CustomConfig_VerboseLogging`, `config.max_queue_size = 5`), `Lib/Src/Data/Loaders/TokenSequenceLoader.Config.ixx` (`max_queue_size`) @ 0.21.0-dev+145

Found 2026-11-15 building on the Mac: Clang warns that `max_queue_size` is deprecated (the queue gave way to double
buffering), the only warning in an all-targets Mac build. MSVC says nothing. Either the field can go, or the test
is setting it for no effect. Not looked into further.

## A local hub's files are opened by a narrow path on Windows, and the warning that would say so is not silenced

`Lib/Src/Distribution/Implementation/LocalDirectoryHub.cpp` (`openForReading`) @ 0.21.0-dev+144

Found 2026-11-15 building the Networking move: MSVC 14.52 reports C4996 for the `std::fopen` there despite the
`#pragma warning( suppress : 4996 )` above it, the only warning in an all-targets build. The call opens
`path.string()`, which on Windows is the path in the ANSI code page, so a hub folder whose path holds a character
outside it would not open. Not tried.

## Mila Assistant's first run on the Mac installs from a local folder, not the publisher

`Lib/Src/Distribution/Hub/LocalDirectoryHub.ixx` (`MILA_HUB_DIRECTORY`) @ 0.21.0-dev+142

A workaround chosen, 2026-11-13: until evaluations exist and the published models are republished after 0.21 development (the two entries below), the first run is shown with `MILA_HUB_DIRECTORY` naming a folder that holds one locally packaged model, `gemma-4-12b-it-q4_0` with its new card (`Lib/Tools/ExportArtifact/ModelCards/gemma-4-12b-it-q4_0/`), so it is the only model the planner can place; nothing loads from HuggingFace for this pass. The suggestion's ranking is unchanged; nothing is faked in it. Comes out when the publisher carries a model the Mac can run. Folder on the Mac: `~/mila-work/hub`. Widened 2026-11-24 to a local test store: the onboarding of rounds 8 and 9 is developed on the PC against `Data/Hub` and a test person's Mila folder, `Data/TestUser`, both gitignored, its package carrying the `onboarding` mark; `gemma-4-12b-it-q4_0` is to be published before 0.21 (`ModelDistribution.md`, *A model replaced by another*).

## The published Gemma 4 12B fp4 cannot be loaded by this version of Mila

`Lib/Src/Dnn/Models/Gemma/GemmaModel.ixx` (`requireStoredTableMatches`) @ 0.21.0-dev+142

Found 2026-11-13 planning the published list on the Mac (`AssistantOnboarding.md`). `mila-llm/gemma-4-12b-it-fp4`'s weights header (digest d49c6c16...) stores `temb.wte` as F8_E4M3; since 0.21.0-dev+31 a quantized Gemma body is read only with the table as INT6 per 32, and the FP8 table is refused. The break was decided: `+31`'s commit is BREAKING for "quantized Gemma packages exported before 0.21.0-dev+31", with re-export or "the republished package" as the remedy, so the model was to be republished before 0.21.0 ships. `ModelDistribution.md` *Compatibility* (decided 2026-10-03, the same day) asks that a format a published minor wrote be read by the next minor; whether `+31` is the exception to it is not written down. Header kept in `~/mila-work/sweep/onboarding142/store/headers` on the Mac. Nothing is republished until 0.21 development is finished and the release backlog run down. Decided 2026-11-24: the hub keeps one Gemma 4 12B; the FP4 is made private at 0.21's publish, and the Q4_0 replaces it (`ModelDistribution.md`, *A model replaced by another*). Still open there: whether 0.21 reads a 0.20 FP4 on a person's disk or refuses it with the Q4_0's install named.

## The published Llama manifests do not record which Llama they are, and this version of Mila refuses them

`Lib/Src/Deployment/Implementation/ModelHandle.cpp` (`check`, `ChatTemplateNotRecorded`) @ 0.21.0-dev+142

Found 2026-11-13, same run. `mila-llm/Llama-3.1-8B-Instruct-fp4` and `Llama-3.2-3B-Instruct-fp4` publish manifests with no `architecture_version`, which a Llama needs to choose its chat template; an install copies the empty value into the record, so the installed model is refused too, and the refusal's advice (remove it and install it again) cannot help. Same *Compatibility* rule as the entry above: the fix is republishing the manifests, or a reading of the 0.20 manifests that does not guess the version from the name. Nothing is republished until 0.21 development is finished and the release backlog run down.

## The turn after a long thinking reply waits while the reply's answer is read again

`Lib/Src/Dnn/Models/Gemma/GemmaModel.ixx` (prompt prefix reuse) @ 0.21.0-dev+138

Found 2026-11-13 in Mila Assistant on the Mac, Gemma 4 12B Q4_0, thinking on: the turn after a 2,048-token reply took 11.3 s to its first token, every other turn 1.17 to 1.36 s (the conversation's stored stats, timed from the round's start). Gemma 4's template leaves a reply's thinking out of the history, so the cached prompt stops matching where that reply began and its answer, about 1,400 tokens, is read again. Not checked: Qwen 3.8's template, which also drops past thinking, and what llama.cpp does with the same conversation. Logs `mac\desktop138`.

## Three Gemma 4 26B tests fail on the PC because their BF16 weights file is 32 KB

`Data/models/gemma/gemma4_26b_a4b_it_qat_bf16.bin` (test data, gitignored) @ 0.21.0-dev+138

Found 2026-11-13 running the full suite in `x64-claude-verify`: `GemmaMixtureOfExpertsLoadCudaTests` (both loads) and `GemmaMixtureOfExpertsParityCudaTests.LayerStream_MatchesHuggingFaceReference` throw "Failed to read rank of 'tf_layer_24.ffn.mlp.fc_down.weight'". The file is 32,734 bytes, dated 2026-10-19; the worklog noted it absent at +76. Who wrote the stub is not known.

## Mila's prompt on a Mac is about 250 ms slower after 30 s of idle, its memory wired or not

`Lib/Src/Dnn/Compute/Devices/Metal/MetalExecutionContext.ixx` @ 0.21.0-dev+137

Found 2026-11-12 measuring residency (`Metal/MetalBackend.md` 5, W3a). Gemma 4 12B Q4_0 at 32K, Safari and Xcode open: a prompt at once after the first took 637 to 669 ms, and after 30 s of idle 885 to 1012 ms, with the weights and cache held wired by a renewed residency set or not. Not known: where the time goes (host encoding, GPU clocks, a lazily rebuilt object, the console path). LM Studio's time to first token stayed at 261 to 284 ms on the same schedule, but through its server with a different request, template and reply cap, against mila-chat driven through pipes: not a comparison. Like for like is MIS against LM Studio's server, the same request, one streaming client. Logs `metal\sweep\switch` and `lmstudio`.

## On a 16 GB Mac, Gemma 4 12B's first prompt at automatic context waits 1 to 8 seconds for macOS to free memory

`Lib/Src/Dnn/Compute/Devices/Metal/MetalDevice.ixx` (`getMemoryInfo`) @ 0.21.0-dev+135

Found 2026-11-11 timing mila-chat's first reply. Automatic context takes 262,144, the model then holds 12.8 GB, and `getMemoryInfo` offers the planner the whole of `recommendedMaxWorkingSetSize` (12.71 GB) as though nothing else on the Mac needed memory. Metal stops holding idle buffers in place about 2 s after their last use, so between the load and the first prompt the weights become ordinary memory; the first prompt then pins 12.8 GB with almost nothing free, and macOS compresses 2 to 9 GB (part of it the weights) and swaps up to 0.9 GB before it can. First prefill of "Hello": 948 to 8423 ms at 262,144, 652 to 1154 ms at 8192. Since `0.21.0-dev+137` the load leaves no copy of the weights in the file cache (11 s to 1.7 s), and a trial of that read at +135 left this unchanged. Not measured: a prompt after the model has sat idle, and what context the Mac's real free memory would allow. Scripts and logs `metal\first-prompt`. Measured since, 2026-11-12: idle, other applications, a renewed residency set and coming back after another app (`Metal/MetalBackend.md` 5, W3a and W3b; `metal\sweep`). At `0.21.0-dev+138`, 2026-11-13, in the packaged Mila Assistant (its settings at `auto`): the plan came to 12,250,639,620 bytes, and the lock while Mila is in front held 11.4 to 11.5 GB of it before macOS refused the rest at the system's lock limit, leaving 0.06 GiB free. Each time Safari was in front macOS compressed 3 to 4 GiB of the let-go model, so each return re-read it. Logs `mac\desktop138`.

## Nobody has measured what the first load of a model on a Mac pays to prepare its kernels

`Lib/Src/Dnn/Compute/Devices/Metal/Implementation/MetalKernelLibrary.cpp` (`pipeline`) @ 0.21.0-dev+134

Found 2026-11-11 moving the kernels' compile into the build (`MetalBackend.md` 4.3). The first time the Mac saw the new library, preparing all 217 pipelines took 12.4 s; every run after took 7 ms, and after one kernel changed, 72 ms. A model prepares only its own kernels, when its operations are constructed, and that first load was not timed: every kernel was already prepared by the time a model ran. Not known either: whether a Mac that compiled the same kernels from source at run time paid the same, since those readings may all have found pipelines already prepared.

## Sampling's Metal kernel draws two compiler warnings in every build

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Sampling/Kernels/Sampling.metal`:703 (`shared_base`, `shared_start`) @ 0.21.0-dev+134

Found 2026-11-11, once the build compiled the kernels and printed what the run-time compile had kept to itself. Both are threadgroup variables written by thread 0 and read by every thread after a barrier, reported as used uninitialized whenever the `if` is false (`-Wsometimes-uninitialized`). Not looked into: whether the read is always after the write, and how to say so to the compiler. With them gone the kernels could build with warnings as errors.

## Metal's kernel files share one scope, and all but one leave their macros defined

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`MILA_QUANTIZED_LANES` and 12 more across the kernel files) @ 0.21.0-dev+134

Found 2026-11-11 reviewing the kernel library. The 23 kernel files compile as one source (`MetalBackend.md` 4.3), each repeating `#include <metal_stdlib>` and `using namespace metal;` as if it were alone. Every struct, constant and helper is in one global scope, kept apart only by an operation's prefix; no collision exists today. Only `Moe.metal` undefines its macros; the other 13 `MILA_` macros stay defined for every file after. A collision stops a Mac build.

## On a 16 GB Mac, Gemma 4 12B planned at 98.5% of the working set loads and then fails its first prompt for want of GPU memory

`Lib/Src/Deployment/Planning/PrefillScoreRowsRule.ixx` (`choosePrefillScoreRows`) @ 0.21.0-dev+133

Found 2026-11-10 checking the plan of the build with prefill score rows (`Specifications/Metal/MetalGlobalAttentionPrefill.md` fact 14). Q4_0, FP16, context 262,144: 11.408 GiB of an 11.840 GiB working set (96.4%) runs; with a 32-row score block, 11.658 GiB (98.5%), the load succeeds, device allocation equals the plan, and the first prefill of 512 fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. Reproduced twice with the +131 binary run before, between and after. Not found: what the run needs beyond the plan, and whether a fused plan at 98.5% fails the same way (BACKLOG's Mac item says the planner takes a context at 99% of the working set and the model runs, measured on Llama). Worked around in the rule, which takes a block only where it fits twice over; that margin goes when the cost is priced.

## A small Gemma network's weights are priced 9,216 bytes under what it allocates on a Mac

`Lib/Tests/Dnn/Components/Transformers/Gemma/Gemma.PrefillScoreRows.Metal.cpp` @ 0.21.0-dev+133

Found 2026-11-10 writing the test of a build with a block of prefill score rows. The tiny Gemma network of `Lib/Tests/Common/TinyDecodeNetworks.h` (FP16, unquantized, context 256, chunk 64), priced by `getRequiredMemory` at the device's allocation granularity, reports 6,029,312 parameter bytes and allocates 6,038,528, with or without a block; its state and scratch match to the byte. Not looked into: which parameter, and whether a published model's plan carries the same gap. The test compares state and scratch only and says so.

## On a Mac, a sliding layer that prefilled unfused would be given score buffers narrower than the op strides them by

`Lib/Src/Dnn/Components/Transformers/Gemma/Gemma.ixx` (`prefillScoreWidth`) @ 0.21.0-dev+133

Found 2026-11-10 reading the unfused prefill for the block loop. `prefillScoreWidth` sizes the score buffers to the ring (window + chunk - 1) when only the sliding layers miss the fused kernel, which is what CUDA's op reads; `MetalGqaOp` strides its score rows by the context whatever the cache holds. No model reaches it: Metal fuses a head of 256 at every precision it runs. Since +133 the op refuses score buffers narrower than the context (`scoreBlockRows`) where it would have written past them, so the gap is a refusal and not a wrong answer.

## On a Mac under memory pressure, the first prompt timed after a held one reads up to a fifth slow, and the kernels' time does not

`Lib/Tools/MetalModelTiming/ModelTiming.cpp` (`depthRates`) @ 0.21.0-dev+131

Found 2026-11-10 measuring Gemma 4 12B Q4_0 beside llama.cpp (`Specifications/Notebooks/MetalRates.md` 7.1). 512 tokens after 4096 held read 133.0 tokens a second in eight readings of four loads with 0.5 GB of swap in use; with 1.1 GB in use, after a full-context planner load, the first timed reading of a load was 106.5 and 117.0 and the next three 133.0. The profiled GPU time was the same throughout, so the time is on the host, where is not known. The session of 2026-11-09 that gave 0.89 and 0.75 of llama.cpp read 140 and 106 to 110 in every reading, with 0.76 GB in use. A comparison takes several readings a cell and says how much swap was in use.

## On a Mac, an FP8 KV cache is widened to FP16 in a separate pass before prefill attention, where CUDA widens it inside the tile

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Attention/GQA/MetalGqaOp.ixx` (`gqa_expand_fp8_rows`) @ 0.21.0-dev+131

Found 2026-11-10 while checking which cache Gemma 4 12B ran with on the Mac (it was uncompressed FP16: nothing requests FP8, `Quantization.md` KV decision 5). `Quantization.md` KV decision 2 says the flash kernels read FP8 directly with no transient 16-bit buffers, and CUDA does; Metal's fused prefill expands each KV head's K and V into FP16 in the context's scratch first (`MetalBackend.md` 4.5, "twice what the unfused pipeline expanded"). Contradicts decision 2 and backend parity (`MetalBackend.md` 4.5 decision). Metal's FP8 prefill rate is unmeasured; CUDA's FP8 prefill penalty and its fix are in `Quantization.md` *The FP8 prefill penalty*.

## A TensorOp matrix product scoped to one SIMD-group gave wrong values past 128 channels on the M1 Pro, with no error

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Attention/GQA/Kernels/GroupedQueryAttention.Flash.metal` @ 0.21.0-dev+128

Found building the fused prefill, 2026-11-08 (`Specifications/Metal/MetalBackend.md` 4.5): `matmul2d` at `execution_simdgroup`, Q x K^T with K = 256 or 512 and P x V with N = 256 or 512 in the same kernel, FP16 and BF16, returned outputs 0.7 to 1.3 relative error from the reference, nothing reported; at 128 they matched. Summing over 128-channel slices fixed every geometry. Not isolated: which product, K or N, or whether wider scopes (`execution_simdgroups<N>`, which `gqa_value_tiles` uses at N = 16) have the same edge. Apple's MSL specification and `MPPTensorOpsMatMul2d.h` (macOS 27.2 SDK) state no such limit. Untested elsewhere than the M1 Pro.

## Metal's one-row FP4 and codebook products shift every code, and read their weights well under the M1 Pro's 200 GB/s

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`linear_quantized_lanes`, `linear_codebook_lanes`) @ 0.21.0-dev+134

Q4_0 and six bits left the lanes for a kernel that masks its codes in place (`Specifications/Notebooks/MetalMatrixPath.md` 7.1, 7.2), and Q4_0 now runs within 2 to 7% of reading its bytes. FP4's one row still reads about 138 GB/s on Llama 3.1 8B (`MetalRates.md` 7), slower in the one-row shape than on its lanes with its codes decoded by arithmetic or by a table; the codebooks' lanes are unmeasured on a model.

## Gemma 4 12B's six-bit head reads at about 140 GB/s in a decode step, where the same kernel alone reads 164

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Linear/Kernels/LinearQuantized.metal` (`linear_quantized_row`, `Int6Row`) @ 0.21.0-dev+134

Found 2026-11-11 (`Specifications/Notebooks/MetalRates.md` 7.4): 5.39 ms a token for 755 MB in the model's profile; 1.245 ms for a quarter of the outputs alone, in a form that held the activations as vectors. Not separated: the form, the full head's size, or what runs before it. A wide RMSNorm launch likewise takes 7.3 us in the model against 4.1 alone.

## About 510 small kernel launches take 5.4 ms of Gemma 4 12B's 47 ms decode step on a Mac

`Lib/Src/Dnn/Compute/Devices/Metal/` (`split_columns`, `rope_decode`, `gqa_decode_merge`, `residual`, `geglu`, `scale`, `gqa_write_decode`) @ 0.21.0-dev+134

Found 2026-11-11 (`Specifications/Notebooks/MetalRates.md` 7.4): each already gives a thread one value, and a launch that does nothing costs 2.2 us, so only fewer launches would move them: CUDA's fusions, not yet on Metal. RoPE's decode takes 16 us a launch and the sliding layers' merge 20, neither looked at.

## Nobody has checked whether CUDA's one-row Q4_0 product is limited by arithmetic, as Metal's was

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Int4/CudaInt4Gemm.cu`, `Kernels/DecodeRows/CudaDecodeRows.cu` @ 0.21.0-dev+127

Raised by 2026-11-07, after Metal's Q4_0 lanes were found limited by arithmetic. CUDA's path is a different design: it quantizes the activations to INT8 and multiplies on integer MMA. What an Nsight Compute profile of Gemma 4 12B's decode products on the 5060 Ti would say, memory- or compute-bound and at what share of the card's bandwidth, has not been looked at.

## A top-p test on 4099 FP16 logits disagreed with the reference on two draws, under two different Metal kernels

`Lib/Tests/Dnn/Samplers/Sampling.Metal.cpp`, logits `randomLogits( 4099, 90 )` with one at -30000, `top_p = 0.9` or `top_k = 40` @ 0.21.0-dev+127

Seen building the multi-threadgroup sampler, 2026-11-07: draws at uniforms 0.789 and 0.930 gave tokens 3330 and 3926 against the reference's 3328 and 3923, both with a histogram cut on float bin edges and with the radix cut on keys, so not the cut's arithmetic. Suspected, not shown: ties among 4099 FP16 logits at the nucleus edge, which the kernels keep whole and the test's reference splits by token order. Which of the two settings failed was not split. The test was replaced by ladders of distinct values.

## Mila's Metal rates on Llama 3.2 3B fell 5 to 8% between +122 and +127

`mila-metal-model-timing`, Llama 3.2 3B BF16 weights at FP16, M1 Pro @ 0.21.0-dev+127

2026-11-07, same tool and shapes as `Notebooks/MetalFirstModel.md` section 4: prefill 512 at 511 tokens/s (was 555), decode 19.1 (19.4), decode after 4096 17.5 (18.65 after the attention rebuild). llama.cpp b12138 on the same Mac the same day held or rose (627 / 25.3 / 23.3 against 649 / 24.3 / 22.4), so the Mac is not the cause. Spreads are within 3%. Not bisected. At `+130` (2026-11-09, `Notebooks/MetalRates.md` 7) decode is 20.88 and after 4096 18.88, above `+122`; prefill 512 is still 512.6.

## A session that fails as it starts hangs silently instead of saying why

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` (`run`, the `reader` jthread) @ 0.21.0-dev+126

Found running the packaged session on the Mac, 2026-11-07: it found its prompts against the working directory (fixed the same day in `main.cpp`'s `executable_directory`), so `useActivity( "ask" )` threw before the request loop. The exception left `run` while the reader thread was blocked reading standard input, and the `jthread`'s destructor joined it, so the process answered nothing and printed nothing until its input closed; `main`'s "Fatal error" is reached only then. A stack sample shows the main thread in `~jthread` -> `join` and the reader in `getline`. Not Mac-specific: any throw before the loop does this.

## An edit to a low-level module rebuilds about 530 test targets, which makes a forced failure there cost minutes

`Lib/Src/Dnn/Compute/Registry/DeviceRegistryHelpers.ixx`, `Devices/Device.ixx`; `Lib/Tests` (`import Mila;`) @ 0.21.0-dev+125

Found running change 1's forced failures (`Specifications/Notebooks/DeviceAssumptions.md`): each mutant of a device module rebuilt about 530 `MilaTests` targets, so eleven mutants were estimated at 40 to 50 minutes, and the run was cut to the two that mattered most. Two causes, not yet split by measurement: a module's bodies live in its interface unit, so a body edit changes what every importer sees; and most test files `import Mila;`, so every test depends on every module. `ninja -t query` on the build would show how much is each. 2026-11-07: noted, moved on. **Direction agreed the same day:** a module that is not a template, not on a per-token path, and has real bodies or includes a backend header gets an implementation unit in an `Implementation/` folder beside it; value types, accessor classes and templates stay in one `.ixx`; existing code moves when a change touches it substantially. First case: `Agent` and `ModelHandle` in the device-blind handle change, with one body edit's rebuild timed before and after; the convention goes into CLAUDE.md with that number, or is dropped if the saving is not there. **Measured at +127:** an edit to `Agent::baseModelRefusal` rebuilt 263 steps in 268 s in the interface and 19 in 20 s in `Implementation/Agent.cpp`; the convention is in CLAUDE.md. What remains here is the other cause. Separately, tests importing only what they use: white-box tests yes, contract tests and apps stay on `import Mila;`, to be measured after the file-name pass.

## `TPrecision` is named for no one thing, and documented six ways where it is documented at all

`Lib/Src` (about 109 files declare `TensorDataType TPrecision`, about 38 carry a `@tparam` for it); `Specifications/OperationDispatch.md` line 40 @ 0.21.0-dev+125

The decision is `OperationDispatch.md`'s: the activations' element type and the compute precision, the operation owning anything it widens internally, and through `TWeight`'s default the element type of unquantized weights. The `@tparam` lines say "compute and activation precision", "logits precision", "tensor data precision for this component", "abstract tensor precision", "tensor element type and cuBLASLt compute type" and, in `CudaMoeOp`, "activation and weight precision". `Linear` calls the same parameter `TComputePrecision`. No rule asks for `@tparam` lines; CLAUDE.md's Doxygen rule is the file comment's. 2026-11-07: document it to that meaning and rename it for its context, after the device decisions.

## The ROCm device folder is a Vulkan placeholder, and a ROCm build cannot compile

`Lib/Src/Dnn/Compute/Devices/Rocm/RocmDevice.ixx`, `Registry/DeviceRegistrar.ixx:70`, `Lib/CMakeLists.txt:1268` @ 0.21.0-dev+125

`RocmDevice.ixx` declares `module Compute.VulkanDevice` and a `VulkanDevice` returning `DeviceType::Vulkan`, which `DeviceType` does not have; it is not in the ROCm file set. `DeviceRegistrar` calls `RocmDeviceRegistrar::registerDevices()`, which no file defines. `DeviceType.ixx` still marks Metal and ROCm `FUTURE`.

## Metal's quantized model gate compares two engines' noise, so FP8 misses CUDA's bar by chance

`Lib/Tests/Dnn/Models/LlaMa/LlamaModel.HuggingFaceReference.Metal.cpp` (`Fp8`, `Fp8QuantizedAtLoad`, `Fp8Cache`, fail); `Specifications/Notebooks/MetalQuantizedWeights.md` 2.3 @ 0.21.0-dev+123

The gate holds Metal to "no further from HuggingFace FP32 than CUDA's run of the same weights". Both carry the format's same rounding, so it compares two draws of each engine's small difference: FP8 and the FP8 cache miss on one number each by 1% to 15%, with every argmax and greedy token HuggingFace's, and FP4 passes. Run again 2026-12-23 at `0.21.0-dev+215`, the same six tests miss, and with the FP8 cache the mean log-likelihood difference is 0.0031 in FP16 and 0.0027 in BF16 against 0.00098, where the one miss logged on 2026-11-07 was 0.0010: some change to Metal after 2026-11-07 moved it, which one is not known. Holding Metal to CUDA's run directly fails on FP4, where CUDA's prefill rounds activations to FP8 (`kUseFp8ActivationPrefill`, inferred cause of Metal scoring the sequence 0.012 better). Decided: HuggingFace FP32 on each format's weights decoded to full precision is the reference, with Phase 4's bars (`Metal/MetalBackend.md` section 10). Gemma 4 12B is gated that way first (`Notebooks/MetalGemma.md` 1.1); Llama's FP8 and FP4 tests are not yet moved to it, so they still fail as above. The 8B's FP32 run needs the layer-streamed driver Gemma's capture uses.

The `Fp8Cache` likelihood difference against the bar of 0.0009, Llama 3.2 3B on the M1 Pro: 0.0010 in FP16 at `+126`; at `+128` unfused 0.0019 FP16 and 0.0025 BF16 (with BF16's logits at 0.0558 against 0.0530); with the fused prefill as tuned and committed (2026-11-08, `Metal/MetalBackend.md` 4.5) 0.0028 FP16 and 0.0015 BF16, BF16's logits 0.0563. Every argmax unchanged. The FP8 weight tests moved under 1% with the fused prefill. The BF16 `SequenceLogLikelihoodAndRanges` miss of `+128` passes with it.

## CUDA's quantize at load writes codes for weights that are not finite, where Metal's refuses the tensor

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Linear/Kernels/Quantization/CudaFp8WeightQuantization.cu` (`quantize_fp8_per_channel_kernel`), and the FP4 kernel beside it @ 0.21.0-dev+122

Found writing Metal's quantize to CUDA's bytes, from reading, not run. `fmaxf` passes over a NaN, so a row holding one gets the scale of its other weights and the NaN becomes E4M3's not-a-number code; an infinity makes the scale infinite and every code of its row a NaN. Nothing is refused and nothing is logged, so a damaged checkpoint quantizes into a model that runs and is wrong. Metal counts such weights and refuses the tensor by name (`MetalLinearOp::quantize`, `Notebooks/MetalQuantizedWeights.md` 2.1), as its BF16-to-FP16 load already refuses a value FP16 cannot hold.

## Llama 3.2 3B at BF16 on Metal scores a sequence further from HuggingFace than either accepted BF16 run

`Lib/Tests/Dnn/Models/LlaMa/LlamaModel.HuggingFaceReference.Metal.cpp` (`Bf16.SequenceLogLikelihoodAndRanges`, fails); `Specifications/Notebooks/MetalFirstModel.md` 2 @ 0.21.0-dev+121

Mean negative log-likelihood over 1024 wikitext tokens: +1.25e-3 from HuggingFace FP32, against a bar of 8.97e-4, the further of HuggingFace's own BF16 (+9.0e-4) and Mila's CUDA BF16 (-5.5e-4). Its logits and greedy pass, at the same distance as the other BF16 runs, and FP16 on the same Mac is within 6.8e-5. The M1 selects FP16, so no model runs this path today. Not looked for: which operation loses it. A first step would compare per-layer outputs against CUDA BF16 on the same tokens.

## Every network chooses its load staging by `#ifdef MILA_HAS_CUDA` though the device traits name it

`Lib/Src/Dnn/Components/Transformers/LlaMa/Llama.ixx` (`loadParameters`); the same in `Gemma.ixx`, `Gemma.Drafter.ixx`, `Qwen.ixx`, `GptTransformer.ixx` @ 0.21.0-dev+120

Each streams its weights through `CudaPinnedMemoryResource` under `#ifdef MILA_HAS_CUDA` and `if constexpr ( Cuda )`, and through `CpuMemoryResource` otherwise. `DeviceTypeTraits<D>::host_staging_memory_resource` already names the staging resource per device (Cuda pinned, Cpu and Metal their own), and `TokenEmbedding` and `Component` use it. `streamTensorBlobs` takes a device index only for pinned memory, which is why the branch exists. Found running Llama on Metal, where the CPU branch serves and Metal's own staging resource goes unused.

## An agent cannot start a process and keep working while it runs

`Lib/Src/Agents/Programs/ProgramContainer.ixx`; `Lib/Src/Agents/Grants/ToolGrant.ixx` (`runProgram`); `Specifications/ContainedPrograms.md` 4 @ 0.21.0-dev+119

2026-11-05: the case that matters is long-lived, an agent running a process across its tool calls. `ProgramContainer::run` starts a program and waits for it, and nothing it starts outlives the run, so a dev server cannot stay up while later tool calls test against it, except inside one command. The model sees output only when the run ends, and nothing can be typed into a running program. `run_command` caps a run at 600 seconds. Under the wait, `MxcProgramContainer` already uses `mxc_spawn_json`, reads each output stream on its own thread and polls `mxc_sandbox_try_wait` (`ContainedPrograms.md` 4.8), so MXC gives what a handle would stand on. Not designed: a handle that lasts across calls, how long it may live, when the person is asked, and how a model reads its output and stops it. Windows only, as all of the container is.

## Rope's angle loses accuracy far into a context, on both backends

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Encodings/Rope/Kernels/Rope.Angle.cuh`; `Lib/Src/Dnn/Compute/Devices/Metal/Operations/Encodings/Rope/Kernels/Rope.metal` @ 0.21.0-dev+120

Both compute position times frequency in single precision before taking the cosine and sine. Arithmetic, not measured: at position 8192 and a frequency of 1, the angle's own rounding is about 5e-4 radians, and at 128000 about 8e-3. Found writing Metal's Rope test against a double-precision reference, which holds the bar only to position 2048. Reducing the angle before the multiplication would remove it.

## The token loader's test hung the full suite for two and a half hours

`Lib/Tests/Data/Loaders/TokenSequenceLoader.cpp` (`Reset_Functionality`); `Lib/Src/Data/Loaders/TokenSequenceLoader.ixx` (`~TokenSequenceLoader`, `producerThreadFunc`) @ 73e4c0ad

Seen 2026-11-04 in a full suite on the compaction build: the log stopped at this test at 15:56 and the process used no CPU when looked at, 2.5 hours later. It passed in 190 ms in the run before, and 123 repeats alone passed, cut off by the machine's reboot. Read, not proven: the destructor sets `stop_` without holding `mutex_`, so it can fall between the producer's check of `stop_` and its untimed `cv_producer_.wait`; the notify is lost, and `join` never returns. The test destroys the loader just as the producer reaches that wait. The likely fix is to set `stop_` under the lock.

## Compaction summarizes old tool results that could be cut without asking the model

`Lib/Src/Agents/Agent.ixx` `compactConversation` · `Specifications/Agents/Compaction.md` section 4 @ 0.21.0-dev+116

Tool results are most of the tokens in the sessions measured (`Notebooks/CompactionSummaries.md`), and every one but the latest
goes to the model to summarize. Hermes first replaces long old outputs with a stub, with no model call
(`agent/context_compressor.py`, read in part). A step here would sit after clearing reasoning and before the summary: if it
brings the prompt below the trigger, no summary is written, which on Qwen 3.8 could replace minutes of generation. Against it:
it changes the prompt from the first result cut, so what follows is read again, from zero on Qwen; and whether a model reads a
file again after losing it is unmeasured. Measured on the captured sessions first, as its own change (2026-11-03: file it).
Beside it: Codex keeps recent user messages word for word along with its summary (`codex-rs/core/src/compact.rs`), where here
only the message being answered and the policy's `kept` list are sure to survive.

## An agent does not know how much of its context it has left

`Lib/Src/Agents/Agent.ixx` `addResult` · `Apps/Server/src/mila_llm_server/conversation.py`, `InferenceServerWire.md` 3.6 @ 0.21.0-dev+116

The model is told nothing of its budget, so it cannot plan around it: whether to read a large file, or finish now. Claude Code 2.1.300
sends `<total_tokens>N tokens left</total_tokens>` after every tool result. The agent could add one line to a result as it renders:
no tool, which would cost a round and be asked only when the model already suspects a problem; no new turn; and only the end of the
prompt changes, so the cached prefix holds. The number should be the reliable depth, not the context limit. It informs and never
enforces: the runtime keeps every limit. Unmeasured whether a model uses it or rushes because of it, every round or only at
thresholds; no evidence found beyond blogs. Measured on the captured sessions, with the pruning entry above (2026-11-03: file it).
Master and worker streams would need this and more (`.internal/Ideas/AgentStreams.md`).

## The inference server's streamed chat reply arrives whole, after the model has finished

`Apps/Server/src/mila_llm_server/routes/factory.py` `_stream_chat` · `Specifications/InferenceServerWire.md` 3.5, Phase 4 @ 0.21.0-dev+116

Every chat API, asked to stream, sends an opening chunk and keepalives while the model works, then the reply in one piece
once the turn ends (found by reading it; 2026-11-03: "It should" stream). So a client shows nothing until the end,
however long the reply, and cannot time a prefill from its first token. Dated `+68`. The spec plans the fix as Phase 4 and
recommends it for v0.22.0, and nothing in `BACKLOG.md` or `Issues/` carried it. The reason it gives, that the parse runs
after the model finishes, no longer holds in the library: `Conversation::ReplyReader` has routed reasoning, answer and calls
as they arrive since Chat moved onto it. The binding does not expose the reader, and it knows no consumer, so that is
where the fix starts.

## Zeroing a view on CUDA writes past the view, and can run past its buffer

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Zero.ixx:69` @ 0.21.0-dev+117

`bytes` is `getStorageSize()`, the whole buffer's, and `dst` is `rawData()`, which starts at the view's offset. So a view at offset k zeroes k elements past the buffer's end. Found by reading, while the same line failed a test on Metal. Not run on CUDA, and whether any caller zeroes a view has not been looked at. `Tensor::getStorageSize` has other callers, none checked for views.

## Host accessors on a pinned or managed FP16 or BF16 tensor read elements as `float`

`Lib/Src/Dnn/Tensors/Tensor.ixx:351` `item`, `:386` `operator[]`, `:509` `data`; `TensorHostTypeMap.ixx:80` @ 0.21.0-dev+117

`TensorHostTypeMap` maps FP16 and BF16 to `float`, and the accessors cast the buffer to it, so element i reads 4 bytes at 4i of a 2-byte array. Found by reading while deciding that a Metal tensor has no host accessors (`MetalBackend.md` 5). Not run on CUDA, and which callers use these on a reduced-precision tensor has not been looked at. `Tensor::outputBuffer` uses the same map.

## Clang warns on two operations' `setParameters` and on `TensorOps.Random` reaching a TU-local entity

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Convolutions/CudaCausalConv1dOp.ixx:58`, `.../DeltaNet/CudaGatedDeltaRuleOp.ixx:64`, `Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Random.ixx:266` @ 0.21.0-dev+114

Clang 22, a library build: `setParameters` overrides but is not marked `override` in both operations
(`-Winconsistent-missing-override`), and instantiating `fill_uniform` and `fill_normal` references the TU-local `cudaMalloc<float>`
and its `devPtr` and `size` (`-Wreference-tu-local-entity-in-other-tu`). 11 warnings, none from Agents. MSVC gives none of them.

## A pnpm project may not build under Mila Assistant's commands, which tell Node to keep links as named

`Apps/Assistant/Session/Src/Tools/Assistant.ProgramSetup.ixx` (`NODE_OPTIONS`) @ 7cf45bdd

Measured 2026-10-31 (`Notebooks/MxcConformance.md` 7.1): in MXC's container Node's resolving of a script's real
path stats the drive's root, which is refused, so every `node` and `npm` run failed; `--preserve-symlinks
--preserve-symlinks-main` lets them run. pnpm lays `node_modules` out as links into its store and relies on real
paths; a pnpm project under those options is not measured. `dotnet build`'s first run in the container also reports
installing a development certificate; where it lands is not measured.

## A command run through the grant reaches every public host or none, never only the hosts a project needs

`Specifications/ContainedPrograms.md` decision 11; an absence -- no allow list by host name @ 7cf45bdd

2026-10-31: after phase 3 (network per call), a list of hosts allowed per project in Mila Assistant, and a
question for each new host. MXC's egress rules match address, protocol and port only; names are out of its scope
(`docs/backends/process-container/networking.md`). Its proxy mode (`runtimeConfig.networkProxy`, "Model 2") sends
WinHTTP traffic and `HTTP_PROXY`/`HTTPS_PROXY` to a loopback proxy the host runs, and asks for `egress.default: deny`
with `ingress.default: allow`. Unmeasured: what that ingress opens, and which tools (npm, git, pip, curl, dotnet)
go through the proxy inside the container. The proxy would decide the grant's network, so it is `Lib/Src`.

Seen again 2026-11-18 (`Specifications/Notebooks/MilaVisionEvidence.md` 4, G6): the question for such a command shows the
command and cannot show what its program will send, so it cannot meet the vision's "approve that specific thing".

## Microsoft has not been told of three accesses MXC's policy accepts that no grant gives

`mxc-cpp` (`policy-conformance-2.ps1`, `-3.ps1`); an absence -- no report made to Microsoft @ 7b5248a2

Measured 2026-10-27 on MXC v1.0.1, Windows 11 build 26300.9711: with the UI on, a contained process reads the
person's screen in every `processContainer.ui.isolation` mode, and no policy field refuses it; and a file with one
name inside a read-write folder and another outside it, or in a denied folder, is accepted for read and write through
its inside name (bubblewrap on Linux the same). MXC's `SECURITY.md` sends security reports to MSRC, never to public
GitHub issues, and Codex ships with the UI on (`codex-rs/mxc-sandbox/src/policy.rs`), so a public issue would tell
everyone first. 2026-10-27: report after the design spec; filed under the maintainer's account.

Also measured 2026-10-27 (`ContainedPrograms.md` phase 1): with no folder granted, a contained process reads much of
`HKCU` -- `Environment`, `Software`, `Software\Classes` -- and the policy has no registry field. 2026-10-31
(`ContainedPrograms.md` decision 8): a known gap for Mila Assistant, and told to Microsoft with the other two.

## On NTFS a contained run walks its folders whole before every run

`Lib/Src/Agents/Programs/SecondNameWatch.ixx` (`watcher_reports_every_name_`) @ 7b5248a2

2026-10-31 (`ContainedPrograms.md` decision 7, narrowed): `ReadDirectoryChangesW` on NTFS reports no name made
outside for a file inside, so off ReFS every run walks the granted folders whole -- about 115 ms for 7,500 files,
5.5 s for 358,000 (`Notebooks/MxcConformance.md` section 7). NTFS's change journal records a link added
(`USN_REASON_HARD_LINK_CHANGE`); whether it can be read without an administrator is unmeasured.

## The grant refuses a file with a second name even when every name lies inside the folder

`Lib/Src/Agents/Grants/ToolGrant.ixx` (`requireOneName`) @ 7b5248a2

2026-10-27 (`ContainedPrograms.md` decision 5): kept for v0.21.0. `FindFirstFileNameW` and
`FindNextFileNameW` list a file's names, so the grant could accept a file whose names all lie within granted
folders giving at least the access asked, as the container's walk does (`ContainedPrograms.md` 4.3). A project
whose files are linked between two of its own folders is refused today.

## Two installed models that think are recorded as not thinking, so neither app offers their switch

`mila-store show gemma-4-12b-it-fp4` and `mila-store show Qwen3.8-27B-fp4` in the store @ e9c9430f

Seen 2026-10-27: both list their capabilities as `instruct` alone, while the store's `gemma-4-26B-A4B-it-q4_0` and
the scratch store's `gemma-4-12b-it-q4_0` list `thinking` too. `ModelCapabilities::thinking` is read from the
record, so `Agent::thinks()` is false for both whatever the template's switch says, and Chat and Mila Assistant show
no thinking switch for them. Likely packages installed before the manifest carried thinking; not checked against
what the hub publishes now.

## In Get Things Done, Gemma 4 12B looks at the folder before it proposes a plan about half the time

`filetools\drive_tasks.py` (the session drive's "the first call proposes a plan" check); `Apps/Assistant/Prompts/tasks.json` (`Apps/Chat/Prompts/tasks.json` until +105) @ cc07f776

Measured 2026-10-27 on Gemma 4 12B Q4_0 at the publisher's sampling: the first call was `list_folder` in 2 of 3 runs
on `+103`'s session and 3 of 3 on the session change after it, `propose_plan` otherwise; the plan, its steps and the
edit ran correctly every time. The same model chose both ways on one build, so the check measures the model's choice,
not the session. On `+105`'s session (Mila Assistant on `Mila::Agents` alone, same prompt and tool schemas byte for byte):
`list_folder` first in 4 of 6 runs, then a plan carried out correctly; `propose_plan` first in 1; and once no plan
at all -- three edits, then an answer claiming a README change it never made. Whether the prompt should allow a look first, or the check should, is not decided.

## Nobody has read whether Tavily's terms let Mila Assistant keep search results in a saved conversation

`Apps/Assistant/Session/Src/Tools/Assistant.WebSearch.ixx`; an absence -- Tavily's terms of service not read @ da647c29

Found 2026-10-26 adding Tavily web search: a saved conversation keeps every tool result, search results included, and
Tavily's credits page says nothing on keeping or showing results. Brave grants that only on some plans.

## Two of the agent's answers to a stop or a cut have no test that fails without them

`Lib/Src/Agents/Agent.ixx` (`respond`, `dropIncompleteLastCharacter`) @ 6f077474

Found 2026-10-25 writing the limit tests: a round with several calls, stopped at its first, gives every call after
it a stopped result -- the tests' model makes one call per round, so nothing reaches them. And a result cut between
two bytes of one character drops the character's leading bytes; the test's result is ASCII, so no cut lands inside
a character.

## GPT-2 cannot be opened by name, because it has no deployment planner

`Lib/Src/Dnn/Models/Gpt/GptModel.ixx` (`load`); an absence -- no `planDeployment`, no `load( path, request )` @ 1f310d50

Found 2026-10-25 building the architecture list (`ModelHandle.md` 3.3): GPT-2 has a model and a tokenizer, but
its one `load` takes a config and no deployment request, so it cannot be an entry and `gpt2-small` cannot be
opened through the model handle. The spec's proof that adding an architecture is one list entry was GPT-2 (H5).

## Llama 3.1 8B FP4 answers as though a tool's result were made up

`Lib/Tests/Agents/Agent.Cuda.cpp` (`askForTheWeather`); scratch-store package `Llama-3.1-8B-Instruct-fp4` @ efa24591

Measured 2026-10-25 through `Mila::Agents::Agent`, the publisher's sampling, seeds 1 to 6, one question about the weather
in Paris and a tool returning "Sunny, 17 degrees Celsius." The rendered prompt is Meta's template: the result is an
`ipython` turn, quoted as the template quotes a string. With the tools in the first user message, the template's
default, it called once every time and then used the result once in six: "This is just an example response and may
not reflect the actual weather", "The function `get_weather` is not defined in the given code snippet". With them in
the system message, two of six; with that and Chat's when-to-call system prompt, one of six, three runs making no
call. Its manifest says `agentic: false`, so the agent's gate does not ask it to. 3.2 3B in the same runs: zero of
twenty-four. Data `agent\llama_sweep.txt`, `llama_sweep2.txt`.

## Llama 3.2 3B offered a tool in the system message says it will call it and does not

`Apps/Chat/Prompts/tools-weather.json`; scratch-store package `Llama-3.2-3B-Instruct-fp4` @ e8df2aef

Measured 2026-10-25 at temperature 0, ten questions that need no tool and six about the weather now. With the
tools in the system message and the system prompt saying when to call, as Chat now renders them, 3B FP4 and BF16
alike answered all ten directly and called `get_weather` for none of the six: "I'll check the current weather
for Berlin." and stop, or a sentence and then the call, which the Llama grammar reads as text. With the tools in
the first user message, the template's default, it called for all sixteen. Meta's documented 3.2 prompt, with
pythonic calls (llama-models `text_prompt_format.md`), plus the same sentence: ten of ten, three of six. Data
`llama-tools\` (`mila-3b-*`, `meta-3b-fp4.jsonl`, `chat-live-Llama-3.2-3B-Instruct-fp4.jsonl`).

## Llama 3.1 8B FP4 writes some tool calls in a shape its template does not define

`Lib/Src/Dnn/Models/LlaMa/Llama.ChatProtocol.ixx` (`templateReplyGrammar`); scratch-store package
`Llama-3.1-8B-Instruct-fp4` @ e8df2aef

Measured 2026-10-25 through the server at temperature 0, tools in the system message
(`chat_template_kwargs.tools_in_user_message: false`) and a system prompt saying when to call: of six weather
questions, three became calls, two were written `{"type": "function", "function": "get_weather", "parameters":
{...}}`, and one was a sentence and then the call. The server answered those three as text, as it does any call
that does not parse. The same questions on Q4_0 weights, Mila's and llama.cpp's alike, gave six well-formed calls,
and on FP8 weights quantized on load six as well. In Chat, which now renders that way, two of six (the answers
used the result) and two answered empty. Data `llama-tools\mis-8b-fp4-guidance.jsonl`,
`mila-8b-fp8-guidance.jsonl`, `chat-live-Llama-3.1-8B-Instruct-fp4.jsonl`.

## Chat's tool definitions are documented as written into the system prompt by Chat

`Apps/Chat/Src/Chat.SystemPrompt.ixx` (`ToolDefinition`'s comment) @ 5e7de360

Since `+94` every family's template places the tools itself, and Chat writes none into the system turn; the
comment still says Chat serializes them, with Llama's pythonic wording. Fixing it brings the module under the
one-type rule, and it holds five types.

## .NET bindings for Mila

an absence -- no file in the repository or in `.internal/` names them @ a8f5360a

2026-10-20, while choosing the toolkit for Chat's desktop window (`Specifications/Apps/MilaAssistant.md`
section 9): .NET bindings have a future. Like the Python binding: a projection of the C++ API
(`Lib/Bindings/`).

Specified 2026-10-21 in `Specifications/DotNetBinding.md`: P/Invoke over a C ABI, experimental until
v0.22.0 or later.

## The .NET binding no longer matches the C++ API it projects

`Lib/Bindings/DotNet/Mila/Model.cs` (`Generate`), `LoadOptions.cs`, `ChatProtocol.cs` (`FormatPrompt`), `Lib/Bindings/Native/mila.h` @ 0.21.0-dev+218

Found 2026-12-24 comparing the two after `generate` gained a result. `Model.Generate` returns only a `FinishReason`, where C++ and Python return a `GenerateResult` with the prompt tokens reused. `LoadOptions` cannot leave a draft model out, and its `DeviceIndex` is 0 unless set, where the others choose the device. `FormatPrompt` takes no template variables, so a prompt cannot be rendered with thinking off although `GenerateOptions.Thinking` can say it was. The rule is `DotNetBinding.md` 1. Nothing fails when they part, because the C# library runs against a mock and the shared surface (phase 1b) is not built; a commit check that compares the overlap, with the deliberate differences listed, would.

## Mila Assistant's download is unsigned, has no updates and does not say it needs an NVIDIA GPU

`Specifications/Apps/MilaAssistant.md` section 9.4; an absence -- no signing, no update channel, no stated
requirement @ c8f71f60

2026-10-24: Mila Assistant is the end-user showcase. Since +101 its installer carries the session, the
CUDA libraries it loads and the Visual C++ runtime, so no toolkit is needed. Still missing: the NVIDIA GPU
requirement stated before the download, code signing (SmartScreen warns on an unsigned one), and updates.

## The installed Qwen 3.8 27B FP4 package does not say it can think or call tools

`%LOCALAPPDATA%\Mila\models\qwen3.8-27b-fp4.json` capabilities; an absence -- no `thinking`, no `tools` @ c8f71f60

Found 2026-10-24 driving Mila Assistant's session process: the installed record declares `instruct` and `agentic`
only, so Chat and Mila Assistant run Qwen 3.8 27B FP4 with no reasoning switch and no effort levels, and the
console's status line has no Thinking clause (the phase 2 baseline shows the same). The fp4-cb3 package built
with `--thinking --tools` declares both. Not checked: whether the published package's `mila.json` or only this
install lacks them.

Also Gemma 4 12B FP4 (2026-10-24, Mila Assistant's window): the `gemma-4-12b-it-fp4.json`, installed 2026-10-03,
has no `capabilities` block at all, so the session reports `thinking_capable: false` for a model that thinks.

## A tool call ran in Mila Assistant's window without the person being asked, once

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` `approveToolCall` @ a9087567

2026-10-24, the first scripted window run over the real session (Llama 3.2 3B FP4, tools-weather, scratch
store): the first turn's `get_weather` call ran and its result was stored, while the script clicked nothing; a
later call in a new conversation did ask. Not reproduced in five later runs (two window runs of the same
sequence with every page message recorded, two single-turn window runs, one over stdio): each asked. That run's
files were overwritten by the next, so what the page received is not known.

## A client that sends on `turn.end` is refused as busy

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` `respond` @ a9087567

`turn.end` is sent from inside the turn and `busy` clears after it, so a `turn.send` written on reading
`turn.end` gets "A reply is still being written" (seen 2026-10-24 from a stdio script). The page waits for
`session.state`, so it does not hit this; `MilaAssistant.md` 4.1 does not say which message a client waits for.

## The session sends a thought break when the model is not thinking

`Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx` `thoughtBreak` @ a9087567

Gemma 4 12B Q4_0 with thinking off, 2026-10-24: `turn.thought_break` after the tool result, with no thought
text before or after it. `MilaAssistant.md` 4.1 says it means the reasoning resumed. The page shows nothing for it.

## Mila Assistant's Models view stays open after a load, and offers Load while one runs

`Apps/Assistant/Ui/views/models.js` @ a9087567

2026-10-24, the window over the real session: choosing Load leaves the person on the Models view once the model
is loaded, and the row's Load button stays during the load (progress shows above the list).

Also, installing `gpt2-small` from it (2026-10-24): after the install the published list is gone again ("Show
available models"); the list offers `gpt2-small`, a base model the app refuses to chat with, and labels its
quantization "none"; and the installed base model keeps a Load button that can only be refused.

## A tool that needs a shell has nothing on Windows to hold it to its grant

`Specifications/ToolCalling.md` sections 3.4 and 6; an absence -- no sandbox under the containment interface @ 571b5063

2026-10-26: interested in Microsoft's execution containers (MXC) and NVIDIA OpenShell for the agent. OpenShell
sandboxes a whole agent; its Windows design (NVIDIA/OpenShell#2050, RFC 0013, tracked by #4450) runs MXC through
`wxc-exec.exe` -- AppContainer and a low-integrity token, unelevated, Windows 11 build 26100 or later. Per that design:
read-write and read-only paths are set at creation, denied paths "limited / unsupported"; network filtering by host, IP
or CIDR only, `allowedHosts`/`blockedHosts` "not yet enforced on Windows", so OpenShell's host proxy is the real network
enforcer; mapping five policies onto MXC gave 64 access-broadening errors. #2050 closed stale, "not planned",
2026-10-13; #4450 showed 6 of 9 sub-issues done. Fits Mila per tool, not per agent: the loop runs in the model's
process (section 1). Section 6 records MXC kept out for now. Measured 2026-10-26, a standalone
C++23 program calling `mxc_ffi.dll` v1.0.1 (outside the repository): a process container launches in 40-70 ms; reads
and writes outside the one read-write folder and all network were refused, beside the same accesses inside it
allowed; the process runs as the person's own account; with the UI disabled `whoami.exe` fails to start
(0xC0000142), allowed it runs. Unmeasured: whether it holds a grant as completely as section 3.4's file and network
checks describe.

Measured 2026-10-27 (`Specifications/Notebooks/MxcConformance.md`) and designed (`Specifications/ContainedPrograms.md`,
draft): It was decided the same day that MXC goes into v0.21.0 as an experiment, off by default.

## No CI job builds Mila Assistant's installer

`.github/workflows/assistant.yml`; an absence -- the `windows-installer` job removed @ 793bddb5

Removed 2026-10-26 when the installer began carrying the session (`MilaAssistant.md` 9.4): `npm run build:windows`
refuses to run without `Window/session/` staged from a C++ build, and the app's workflow (`assistant.yml`) has no C++ build. Before
that the job's upload was an installer that ran only the mock. Nothing builds the installer now but a person
with a Release build directory (`Apps/Assistant/README.md`, *Staging it for the window*).

## A chat's preview of Mila's last reply can stop mid-word, with nothing to say it was cut

`Apps/Assistant/Session/Src/Implementation/ConversationSummary.cpp` (`flattened`, `kReplyStartBytes`) @ 0.21.0-dev+149

Found 2026-11-16 checking AssistantInterface.md phase 2 on the real session with Gemma 4 12B: `reply_start` is cut at
160 bytes, which kept a character whole but ended "... at every step. This a". A wide window shows the whole 160
bytes in *All chats*, the overview and the risen conversation's lists, so the cut reads as the reply's own words. The
page cannot tell a cut from a reply that short; the summary could end a cut one at a word, or mark it.

## Making a project in a chat has Gemma read the whole conversation again, about 40 s on the Mac

`Lib/Src/Agents/Implementation/Agent.cpp` (`nextRound`, a changed framing); `Apps/Assistant/Session/Src/Implementation/SessionProcess.cpp` (`systemPrompt`, `refreshTools`) @ 0.21.0-dev+178

Measured 2026-12-02 with round recording on (Mac M1 Pro, Gemma 4 12B Q4_0, `mac\mxc\measure.mjs`, log kept on the Mac as `~/mila-work/mxc-checks/measure-app.log`): the round after `make_project` waited 39.6 s for its first token. The project brings its tools and changes the system prompt, both at the prompt's start, so everything after them is read again. The round before it, the person's "yes", waited 24.7 s: the chat had been named, which takes the naming passage out of the prompt, and the reply before it was long with thinking (`BACKLOG.md`, *A Gemma reply longer than about 1,024 tokens*); which of the two made it was not separated. A new chat's first message waits 26 s for about 3,750 tokens of prompt and tools. Likely: the parts that change kept after the parts that do not, the tools a project brings declared from the start, and the prompt's start kept ready for a new chat.

## A saved-state test loads Qwen 3.8 27B on a card too small for it and fails instead of skipping

`Lib/Tests/Dnn/Models/SavedState.Cuda.cpp` (`PausedReplyModelCudaTests.Qwen38_27B_Fp4`) @ 0.21.0-dev+208

Found 2026-12-20 running the Qwen tests on the 4070 alone: the load is refused, WeightsExceedDevice, 14.6 GB at context 8192 against 11.6 GB free, and the test fails on the exception. It loads on `Device::Cuda( 0 )` whatever that card is, so it passes only where CUDA 0 is the 16 GB card.

## A deployment plan made before Mila is initialized says the card is not present

`Lib/Src/Deployment/Planning/DeploymentPlanner.ixx` (`AllowedDeviceAbsent`) @ 0.21.0-dev+208

Found 2026-12-20 writing `Lib/Tools/ExpertRouting`: a tool that called `Qwen4Model::planDeployment` without `Mila::initialize()` was refused with `AllowedDeviceAbsent: not present: CUDA:0` on a machine with the card free. Calling `initialize` first fixed it. The refusal reads as a hardware fault and names nothing about the missing call.

## An Assistant file-watch test fails about one run in three

`Apps/Assistant/Session/Tests/ProjectExplorer.cpp` (`AChangeInAnOpenFolderIsSaidWhileTheRootIsWatched`) @ 0.21.0-dev+208

Found 2026-12-21 running `AssistantSessionTests` on the PC: run alone three times it passed twice (about 2.2 s) and failed once (2.0 s), in a build whose changes touched no file watching. Looks like a timing bound on the watcher's notice; not looked into. Later the same day it failed twice running right after `MilaTests`, then passed six of six alone. On 2026-12-23 it failed every time (13 runs, `0.21.0-dev+214` included) with the temporary folder on D:, a ReFS drive, and passed with it on C:, which is NTFS: no notice came in 2 s for a file added below an open folder. A project kept on such a drive may show its tree late; not tried in the app.

## Packaging hashes a model at about 100 MB/s

`Lib/Tools/ExportArtifact` (`--package`) @ 0.21.0-dev+208

Found 2026-12-21 packaging Qwen 4 35B-A3B Q4_0: 42 GB of files took 441 s and 451 s in two runs, nearly all of it SHA-256. A disk-bound hash on this drive should run several times faster; not yet known whether the hash is single-threaded, reads in small blocks, or reads each file twice.

## The inference server and the bindings cannot name a shared prefix, so their new conversations read the system prompt again

`Lib/Bindings`, `Apps/Server` @ 0.21.0-dev+210

`GenerateParams::shared_prefix` (`PromptCaching.md` 4.8) is set by `Mila::Agents::Agent` alone. A request to MIS on Gemma, Qwen 3.8 or Qwen 4 whose system prompt matches the last one's still reads it from the start when its messages differ: 3.8 s to 0.49 s on Mila Assistant's prompt with Qwen 4. An app exposing what the library has.

## An agent that leaves the model takes the kept system prompt with it

`Lib/Src/Deployment` (`SharedModel::switchTo`) @ 0.21.0-dev+210

The position kept at the end of an agent's system prompt moves out with its state, so an agent new to the cache with the same system prompt reads it from the start, where a new chat of the same agent does not. Found 2026-12-22 building it; no app starts two agents on one prompt today.

## A message typed straight under a project chat's answer went to the workspace, as a new chat

`Apps/Assistant` @ 0.21.0-dev+208

Found 2026-12-21 with Qwen 4 35B-A3B as the master: the first message, about the Hello World project, became a chat in that project; the reply typed straight under its answer was saved as a new workspace chat (`New chat`, no project). A message written in another context begins a new chat by design (`AssistantMasterSession.md` 4.2), so the question left is why the window's context was the workspace while the project's answer was on screen. That its prompt was read again from the start (5.1 s to the first token) was another defect, a call's arguments rendered in another order than the model wrote them, since fixed.

## Qwen 4 writes a yes or no argument as `True`, which is read as text and refused

`Lib/Src/Dnn/Models/Qwen/Qwen.Protocol.ixx` (`typedParameterValue`) @ 0.21.0-dev+210

Found 2026-12-22 in Mila Assistant: `make_project` was called twice with `works_on_files` as `True` and refused as a string, then without it. The value is read as JSON, where only `true` is a boolean. The app's descriptions said "True when"; they now say "true when". Qwen's own template writes `true` (the `configure` golden in `Qwen4.ChatProtocol.cpp`), so the capital form is the model echoing the description, not its trained form. Whether the reader should still take it for a parameter the schema makes a boolean is to be decided; the reader sees no schema today.

## The setup picks one model for the computer, and could pick one for each role and fetch the rest while the person works

`Apps/Assistant/Session/Src/Assistant.Models.ixx`, `Specifications/Apps/AssistantOnboarding.md` 4.4 @ 0.21.0-dev+211

Proposed 2026-12-22: read the computer once, choose the models for its roles (master, agents, supervisor), start on a suitable master, and download the rest in the background on a schedule. A fingerprint of the hardware says when to choose again. The roles beside the master and a machine profile measured at install and when the hardware changes are `Direction/DynamicDeployment.md` 13.3, open; `PinnableHostMemory`, kept in the settings by version, is a first piece of what the fingerprint would key.

## A reply written at temperature 0 spends 0.37 ms a token choosing the largest logit

`Lib/Src/Dnn/Compute/Devices/Cuda/Operations/Sampling/Kernels/Sampling.cu` (`argmax_kernel`) @ 0.21.0-dev+212

Found 2026-12-23 profiling Qwen 4: one thread block walks the whole vocabulary, 248,320 logits, on one of the card's processors. About 2% of a token on Qwen 4; the sampled path already spreads over many blocks. Every model written at temperature 0 pays it.

## Loading Qwen 4 once failed with the device out of memory, late in a long test run

`Lib/Tests/Dnn/Models/Qwen4/Qwen4Model.Parity.Cuda.cpp` (`SplitExperts_Q4_0_KeepsGenerating`) @ 0.21.0-dev+214

Found 2026-12-23 on the 5060 Ti: `CudaMoeOp::build: writing the expert table: out of memory`, and every CUDA test after it in the process failed too, since the context does not recover. The same sequence passed when repeated, and the test passes alone. The cause is not known. In the repeat the plan left 0.05 GiB of the card free and the host had 0.1 GB of physical memory left while the BF16 weights were packed as they loaded; an installed model is packed already.

## A log warning is printed in the middle of Chat's answer

`Apps/Chat/Src/main.cpp` (`SpinnerAwareConsoleSink`), `Lib/Src/Data/Tokenizers/Bpe/BpeTokenizer.ixx` @ 0.21.0-dev+215

Found 2026-12-23 with Qwen 4 in `mila-chat`, on Windows and Linux: the first reply holding a character such as a long dash logs the tokenizer's non-ASCII warning inside a streamed sentence ("above the reorder13:39:40.853 [WARN ] Non-ASCII text ..."). The sink steps around the spinner and not around a streaming reply. The defect it warns of is `BACKLOG.md`'s; that the text lands inside the answer is Chat's.

## A Qwen 4 plan held at the automatic ceiling says the model's trained maximum limited it

`Lib/Src/Deployment/Planning/DeploymentPlanner.ixx`, `Lib/Src/Dnn/Models/Qwen4/Qwen4Model.ixx` (`withContextCeiling`) @ 0.21.0-dev+215

Found 2026-12-23 in `mila-chat --output-format json`: `"context_limit": "TrainedMaximum"` at 262,144 tokens, where the model was trained to 1,048,576 and the limit is `kAutomaticContextCeiling`. A caller reading it concludes the model cannot go further.

## The commit check passes with an empty or unchanged Version.txt

`Publishing/hooks/commit_checks.py`, `Publishing/release/version_sites.py` (`command_check`) @ 0.21.0-dev+215

Found 2026-12-23, when a script had emptied the file: "The release version is written consistently" passed, since the check compares the published sites with each other and reads `Version.txt` only under `--expect`. Likely fix: the hook also refuses a `Version.txt` that is not a version.

## Claude Code's first request of every session is refused twice by the inference server

`Apps/Server/Src/mila_llm_server/protocols/anthropic/messages.py` (`thinking.display`) @ 0.21.0-dev+221

Found 2026-12-24 with Claude Code 2.1.337, which sends `thinking.display: "updates"`; the server accepts only `summarized` and `omitted`, answers 400 twice, and the client then drops the setting and works. Anthropic documents `updates` as text in progress-update blocks and an empty string in reasoning blocks. No model here writes progress updates, so it is met as `omitted`. Likely fix: one accepted value and a test.

## Rotary angles lose accuracy on Metal at long positions

`Lib/Src/Dnn/Compute/Devices/Metal/Operations/Encodings/Rope/Kernels/Rope.metal`, `Lib/CMakeLists.txt` (`-fmetal-math-fp32-functions=fast`) @ 0.21.0-dev+221

Found 2026-12-24 beside Qwen 4's indexer: the table is made with the fast `cos`, `sin` and `pow`, and at position 262,141 a rotated FP16 value is off by up to 2.71e-3, against 8.5e-4 with the precise functions. Every family on Metal rotates with this table. Not measured: what it does to a long conversation's logits. The table is made once a load, so the precise functions would cost no decode time.

## Two developer tools do not compile on Linux

`Lib/Tools/Drafting`, `Lib/Tools/ContextProfile`, `Lib/Tools/Measurement/*.h` @ 0.21.0-dev+221

Found 2026-12-24 in WSL with Clang 22: the measurement headers hold `import` declarations and are included after other declarations, which Clang refuses. The library, its tests and the apps are not affected. Older than Qwen 4's Metal work.

## Any device memory taken and returned inside a reply makes the card wait at the next synchronize

`Lib/Src/Dnn/Compute/Devices/Cuda/Tensors/Operations/CudaTensorOps.Transfer.ixx` (`cudaMallocAsync`) @ 0.21.0-dev+222

Found 2026-12-25 tracing Qwen 4's draft head: CUDA's default pool gives its memory back to the system at every synchronize, so each later allocation maps it again, about 0.65 ms, and the synchronize itself returned about 0.18 ms late. The draft head no longer allocates in a round, which was worth 1.6 ms of each. A copy that converts between formats still takes its staging memory this way, in every family. Likely fix: a release threshold on the pool, 64 MiB in the trial, to be weighed against the memory it keeps; or no conversion on a path that repeats.

## Gemma's and Qwen 3.8's context profiles are of replies no user gets

`Lib/Tools/ContextProfile/ContextProfile.ixx` (`openForReplies`), `Lib/Tools/Measurement/ModelReplies.h` @ 0.21.0-dev+223

Found 2026-12-25: the recall and tools arms wrote every reply one token at a time on the bare network, so with no draft model. Qwen 4's are written by the loaded model since; the other families' are not, though Gemma 4 decodes with Google's drafter where a package carries one. Likely fix: the same path for each, which needs the draft model's file for a configuration and a run beside the old figures.

## The exporter cannot write a model trained to fewer than 512 tokens

`Lib/Tools/ExportArtifact/ExportArtifact.ixx` (`kExportContextLength`) @ 0.21.0-dev+221

Found 2026-12-24 with the tiny Qwen 4 network, trained to 64: every export plans a context of 512 and is refused. Its packed test files are written by `Converters/Qwen4/tiny_packed_files.py` instead, whose bytes equal those of an exporter built with 64. Likely fix: the smaller of 512 and the model's own length.

## One of the agent tasks has two fair answers, and only one passes

`Lib/Tools/Evaluation/hermes_tasks/t13_log_trace/task.py` @ 0.21.0-dev+224

Found 2026-12-25 from Codex's failures on Qwen 4: the person who has to be traced is listed under two accounts with a joining date each and no leaving date, and the header says a row is one account "they have belonged to". The task wants the later account. Codex stops to say both may be current, in both runs on `+221`, once on `+224` and in 4 of 8 repeats there. Likely fix: a leaving date on the first account, or a line saying a user is in one account at a time. Passes and failures of this task from before the change are then not comparable with those after it.

## Two Mila programs can take the same card, and the second plans on whatever memory the first has left

`Lib/Src/Deployment/ModelHandle.ixx`, `Lib/Src/Deployment/Planning/` @ 0.21.0-dev+225

Found 2026-12-26 in a design discussion: nothing records which program is using a device, so a second one gets a shorter context or a refusal about memory with no word of the cause, and the two slow each other. The rule is decided in `Specifications/Deployment.md` 12.12: one owner, first come first served, a second program refused with the owner named. Its open points are listed there, among them how a claim ends when a program crashes, on Windows, macOS and Linux.

## Mila Assistant cannot work through a long job while the person is away

`Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx`, `Specifications/Apps/AssistantMasterSession.md` 4.4 @ 0.21.0-dev+225

Found 2026-12-26 in a design discussion: nothing works through a plan by itself, and its steps have no check and leave no notes. The plan is saved in the project since the same day. A command is asked about until contained commands run unasked (`AssistantInterface.md` 5.6), so a run with nobody there stops at its first command unless commands were allowed for that chat. Beside BACKLOG's item on workers, which does not name a plan of several tasks.

## Gemma 4 12B at Q4_0 falls into a loop inside a call or in markers, and nothing stops it

`Lib/Src/Agents/Implementation/Agent.cpp` (`respond`, the repetition watch), `Specifications/Agents/RepetitionGuard.md` 4.1 and its status line @ 0.21.0-dev+225

Found 2026-12-26 with Gemma 4 12B Q4_0 on the 5060 Ti, in the last two of eight scripted sessions of the same two messages ("make a plan for a bird table", "Good. Draw it."). Tokens came every 20 ms throughout, so nothing hung; two different repetitions, neither seen by the guard:

- **Run 7, inside a call's arguments:** `write_file`'s text drew a table in characters and repeated one leg line for the rest of its 8,972 tokens, until the script stopped it at 180 s. The watch leaves a call's arguments out on purpose, since a file may rightly repeat lines (4.1). `RepetitionGuard.md` already lists this kind as open.
- **Run 8, in markers:** after two sentences the model wrote `<|channel>` over and over. The reader holds a thought's first line until its newline, to tell the label from reasoning (`ReplyReader::stepReasoningHeader`), so all 5,484 markers waited there and the watch got no text; given the text, it would still find no line to compare.

The round had no reply limit (`budget` null), so only the context, 262,144 tokens, would end it: over an hour at that speed (arithmetic). The person sees Mila working and nothing more. An earlier session stopped at 60 s after the same message was probably the same; its record is gone. The prompt is not the cause as far as its ending goes: Google's template (read 2026-12-26) opens the thought after a tool result as Mila does. Longest block of 1 to 16 lines repeated, over the 2,223 different replies recorded under `D:\Claude`, calls included: run 7's 867 times, a known thinking loop's 16, then 8, in a table drawn rightly; over the repository's own text files, 6. Neither set holds much data, such as tables of zeros.

**Cause, measured 2026-12-26: the model's own choices, likelier with the Q4_0 layers at the two states measured, and not Mila's engine.** HuggingFace at FP32 was run over the recorded tokens of both sessions, on Mila's package, on Google's unquantized QAT weights and on the original instruct weights:

- Every token of the two sessions that was scored (all but the loops past their first 160 tokens) lies within top-k 64 and top-p 0.95 of the package's reference, but one at the boundary (0.954 of the mass above it).
- Run 7, after the first leg line, the chance that the next 14 lines repeat it: 21% on the package, 0.5% unquantized QAT, 0.3% original. By about the 27th line every set of weights repeats it with about 99.5% or more a line, so nothing ends it.
- Run 8, the third `<|channel>` in a row: 30% on the package, 1.7% and 4.7% on the others. The first is 3 to 5% on all three. After the third, the next is 95% or more on all three.
- Mila's INT6 token table is not it: with Google's unquantized table under the same layers the figures are 22% and 29%. The layers' codes equal Google's GGUF bit for bit (`ModelFamilyParity.md` 8.2).

These are two loops, scored on text the Q4_0 model wrote, which favours it; how often loops come on each set of weights is not measured. Not known: whether Qwen 4 loops this way.

**Reported by others** (read 2026-12-26): the model does this in other engines and without quantization. In [discussion 41](https://huggingface.co/google/gemma-4-12B-it/discussions/41) of Google's 12B page it wrote `thought` over and over in about 3 of 5 trials of an agent prompt of some 7,800 tokens at 4 bits, and a second person's 48 seeds at FP16, card sampling, a prompt of some 23,000 tokens and llama.cpp with a q8_0 cache failed 44% of the time (35% with the template then proposed). Google said it had reproduced it and answered with the template of 2026-07-15, whose ending Mila's prompt matches; after it the same person no longer saw that loop, and put its cause down to CUDA before 13.3, unexplained ([discussion 38](https://huggingface.co/google/gemma-4-12B-it/discussions/38)). None of these reports is of `<|channel>` repeated, or of a loop inside a call's text.

## Gemma's misplaced thought markers are fed back to it within a turn

`Lib/Src/Agents/Implementation/Agent.cpp` (`continued_`, set where `closesItsCalls` holds) @ 0.21.0-dev+225

Found 2026-12-26 looking for the cause of the loops above. After a round with calls, the next round's prompt continues the tokens the model wrote, which keeps the prefix in the cache, so an empty thought opened after a closed one stays in what it reads; Google's template would render the turn without it. At one recorded state (HuggingFace at FP32 on Mila's Q4_0 package), the chance of another `<channel|>` with no thought open was 77% with the stray markers in the prompt and 6% with them removed; `<|channel>`, the marker of the loop, was 5% and 6%, so this did not cause the loop. One state only: how often it happens, and what it costs a person, are not measured. Rendering the turn afresh would lose the cached prefix from the first difference on. Google's [prompt formatting page](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4) says thoughts must not be removed between the calls of one turn, which Mila keeps to; it says nothing of empty or misplaced ones.

## Mila's Gemma 4 tokenizer lacks a fix Google made for 210 broken tokens

`Data/Models/Gemma/gemma_tokenizer.bin` and the `gemma_tokenizer.bin` of the Gemma packages, `Lib/Tools/Converters/Gemma/` @ 0.21.0-dev+225

Found 2026-12-26 reading the 12B's page: on 2026-10-30 Google merged [a change to `tokenizer.json`](https://huggingface.co/google/gemma-4-12B-it/discussions/55) that removes 239 merges, so that 210 tokens the model never learned are no longer made from text; asked to repeat such a string, the model wrote something else (its example is `adiganik`). Mila's file was made on 2026-06-20 and the checkpoint it can be made from here has the old 514,906 merges against 514,667. No weights or token ids change. The QAT repository the 12B package comes from does not have the change yet. A person would meet it only with one of these rare strings in a message or a file. Not checked: the 26B's repository, and what a chat saved with the old tokenizer needs.

## Mila can start a second project for work asked for inside one

`Apps/Assistant/Prompts/general.json` (the `make_project` passages), `Apps/Assistant/Session/Src/Implementation/SessionProcess.ChatTools.cpp` (`focusRefusal`) @ 0.21.0-dev+225

Found 2026-12-26 in a scripted session with Gemma 4 12B Q4_0: in the project "Shed", asked to make a plan and write its first file, Mila made a project "Shed Planning" without asking, in one of three sessions that began with the same words, and the plan and the file went there. `make_project` is allowed by rule and is not held back while a project is in focus, so only the prompt keeps the work where the person is; the prompt's words about a new piece of work needing its own project fit a request like this one. The person would find the work in a project they did not make, with a folder of its own. With "In this project" in the request it did not happen, in one session. Likely fix: with a project in focus, the call is refused unless the person agreed to a new project, as another plan is refused while one has steps left.

## A file changed just as the Project Explorer opens can be missed on Windows

`Apps/Assistant/Session/Src/Explorer/Assistant.FolderWatcher.Windows.ixx` (constructor, `run`) @ 0.21.0-dev+225

Found 2026-12-26: `ProjectExplorerTest.AChangeInAnOpenFolderIsSaidWhileTheRootIsWatched` fails every time with its folder on a ReFS drive, in a build of 2026-12-23 too, and passes on NTFS. The watcher asks Windows for changes from its own thread, after the constructor has returned, so a file made at once comes before the first request and is never said. With 200 ms between the two it passes, 5 runs of 5. A person would see a file missing from the tree until its folder is read again. Likely fix: the constructor waits until the first request is made. macOS's and Linux's watchers are not checked for the same.

## A project's history: what a first look at real folders has to settle

`Apps/Assistant/Session/Src/History/` @ 0.21.0-dev+225

Found 2026-12-26 building it, none seen in use:

- A project that is a large folder, photographs say, has all of it copied into `.mila/History` before Mila's first change, up to half the drive's free space, and the reply waits meanwhile with nothing said. How long is not measured.
- `Data/Records`, which Mila's connectors write in the background, is recorded as the person's change.
- A project whose folder lies inside another project's: the outer one's commands can reach the inner one's `.mila`, since a folder off limits lies directly in the granted folder.
- Deleting a project leaves its `.mila` in the folder, where `AssistantProjects.md` says the history goes with it.

## Mila says a drawing is finished when its file cannot be opened

`Apps/Assistant/Session`, `Lib/Src/Agents` (`FileTools`' `write_file`) @ 0.21.0-dev+225

Found 2026-12-26 asking Qwen 4 35B-A3B Q8_0 to draw a bird table, in five fresh chats: two of the five SVG files are not valid XML, so a browser shows nothing, and both replies said the drawing was done. One has `--` inside a comment, the other gives a line `x` twice. Both files are byte for byte what the model wrote, so the tool and the reader of its call are not at fault. Nothing checks a file after it is written, and `write_file` answers only that it was created. In one of the three good runs the model checked its file with a command of its own.

This is the check of a step's result that the long session needs (`AssistantMasterSession.md` 4.4): the plan's step was marked done on a file that does not open.

## A plan does not always hold what the person asked for

`Apps/Assistant/Session/Src/Tools/Assistant.TaskPlan.ixx`, `Apps/Assistant/Prompts/general.json` (`make_plan`, `change_plan`) @ 0.21.0-dev+225

Found 2026-12-26 with Qwen 4 35B-A3B Q8_0, one scenario five times and another five times:

- Told to drop the plan and make another, four of five ended it with `change_plan` and called `make_plan`, as the description says. One gave the new steps to `change_plan`, so the dropped plan's two finished steps stay at the head of the new one and the project's page says 2 of 5 finished with nothing of it begun.
- Asked for a last step to paint the shed, one of five wrote a step that lists the paint instead, and told the person that painting was the last step.
- Asked for a plan of three named steps, two of five made five steps and one made four. Whether that is wrong is a decision: the added ones were sensible, and the person sees the plan.
