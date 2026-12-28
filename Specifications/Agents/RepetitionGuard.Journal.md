# Repetition Guard: Journal

How `RepetitionGuard.md` was designed and built, in dated entries. It decides nothing; the spec does. What came before the
first entry is in `../Notebooks/AgentLoops.md`.

## 2026-12-06: circles over the project's rules

In replay `g7-learn-10` on the RTX 5060 Ti (a greeting, then a request about frogs), Gemma 4 26B-A4B was allowed a project at
39 s. Round 2 then thought 159,711 characters, 2,518 lines of which 649 were distinct, going through the prompt's rules one by
one ("One more thing: ... (Not applicable). Ready.") and whether to call `note_understanding`, until the script's turn limit
stopped it at 388 s. Its lines vary, so the guard did not see it: the same kind as `f1-46` of `AgentLoops.md` 13. It came once
in the 15 runs of that batch, and none of the 28 runs before it took over 62 s. Not known: whether the prompt changing under
the turn, as the chat's move into a project then did, set it off.

## 2026-12-26: two loops the guard does not see

Gemma 4 12B Q4_0 on the RTX 5060 Ti, at `0.21.0-dev+225`, in the last two of eight scripted sessions of the same two messages
("make a plan for a bird table", "Good. Draw it."). Tokens came every 20 ms throughout, so nothing hung.

- **Run 7, inside a call's arguments.** `write_file`'s text drew a table in characters and repeated one leg line for the rest
  of its 8,972 tokens, until the script stopped it at 180 s. The watch leaves a call's arguments out on purpose, since a file
  may rightly repeat lines (4.1).
- **Run 8, in markers.** After two sentences the model wrote `<|channel>` over and over. The reader holds a thought's first
  line until its newline, to tell the label from reasoning (`ReplyReader::stepReasoningHeader`), so all 5,484 markers waited
  there and the watch got no text. Given the text, it would still find no line to compare.

The round had no reply limit, so only the context, 262,144 tokens, would have ended it: over an hour at that speed
(arithmetic). An earlier session that stopped at 60 s after the same message was probably the same; its record is gone.

**How much rightful text repeats.** The longest block of 1 to 16 lines repeated, over the 2,223 different replies recorded
until then, calls included: run 7's 867 times, a known thinking loop's 16, then 8, in a table drawn rightly. Over the
repository's own text files it is 6. Neither set holds much data, such as tables of zeros.

**The cause is the model's own choices, likelier with the Q4_0 layers at the two states measured, and not Mila's engine.**
HuggingFace at FP32 was run over the recorded tokens of both sessions, on Mila's package, on Google's unquantized QAT weights
and on the original instruct weights:

- Every token scored (all but the loops past their first 160) lies within top-k 64 and top-p 0.95 of the package's reference,
  but one at the boundary, with 0.954 of the mass above it.
- Run 7, after the first leg line, the chance that the next 14 lines repeat it: 21% on the package, 0.5% unquantized QAT, 0.3%
  original. By about the 27th line every set of weights repeats it with about 99.5% or more a line, so nothing ends it.
- Run 8, the third `<|channel>` in a row: 30% on the package, 1.7% and 4.7% on the others. The first is 3 to 5% on all three,
  and after the third the next is 95% or more on all three.
- Mila's INT6 token table is not it: with Google's unquantized table under the same layers the figures are 22% and 29%. The
  layers' codes equal Google's GGUF bit for bit (`../Dnn/Models/ModelFamilyParity.md` 8.2).
- Nor is the prompt's ending: Google's template opens the thought after a tool result as Mila does.

These are two loops scored on text the Q4_0 model wrote, which favours it. How often loops come on each set of weights is not
measured, nor whether Qwen 4 loops this way; its nine plan and drawing runs that day had none.

**Others see it too, in other engines and without quantization** (read that day). In
[discussion 41](https://huggingface.co/google/gemma-4-12B-it/discussions/41) of Google's 12B page it wrote `thought` over and
over in about 3 of 5 trials of an agent prompt of some 7,800 tokens at 4 bits, and a second person's 48 seeds at FP16, card
sampling, a prompt of some 23,000 tokens and llama.cpp with a q8_0 cache failed 44% of the time, 35% with the template then
proposed. Google reproduced it and answered with the template of 2026-07-15, whose ending Mila's prompt matches. After it the
same person no longer saw that loop, and put its cause down to CUDA before 13.3, unexplained
([discussion 38](https://huggingface.co/google/gemma-4-12B-it/discussions/38)). None of these reports is of `<|channel>`
repeated, or of a loop inside a call's text.
