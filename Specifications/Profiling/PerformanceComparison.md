# Performance Comparison

How the website's comparison of Mila with llama.cpp is measured, and what it may claim.

**Status:** design, fixed 2026-09-29. The script, `Lib/Profiling/Benchmarks/benchmark_comparison.py`, runs Llama 3.1 8B and
Gemma 4 12B today. What is left is `BACKLOG.md`, *Performance Next to llama.cpp*.

**Area:** rates only. Whether a build is as good as its original is `../Tools/ModelEval.md`, and how deep into a conversation it
stays so is `../Tools/ContextProfile.md`.

---

## 1. What it is for

The page is evidence of quality: performance as good as llama.cpp's, measured the same way, shows that Mila is professional
work. Every cell is shown as measured, ahead or behind. A cell where Mila is behind is never dropped, and closing it is not a
condition of a release.

## 2. The cells

- **Rows:** every model published at the tag.
- **Prefill:** 512, 2K, 8K and 32K tokens, and the longest context both engines fit.
- **Generation:** 128 tokens (llama-bench's `tg128`) with an empty context, at 8K and 32K, and at the longest.
- **The longest cell** is the largest multiple of 8K that both engines load on the card with that cell's KV format: Mila's
  figure from its own planner, llama.cpp's from whether it loads. It is not the model's own maximum, which no 16 GB card
  holds for most of these models.

Each cell is averaged over at least three runs on the 16 GB reference card, the RTX 5060 Ti. llama.cpp runs `llama-bench` with
flash attention and every layer on the GPU.

## 3. What makes a cell fair

A win that comes from the setup is not a win. Every cell holds these, and the page states them:

- **Like against like.** The same weights in the same format where both engines load them, which is a head-to-head; otherwise
  each runs the format a user would pick for that model on that card, named in the table. A tensor stored differently is named
  in the cell: Gemma's output head is six bits per 32 in Mila and Q6_K in Google's GGUF. The KV cache matches too: where Mila
  runs FP8, llama.cpp runs its 8-bit cache (`-ctk q8_0 -ctv q8_0`), and BF16 stands against FP16 otherwise.
- **llama.cpp at its best.** Its batch and micro-batch sizes (`-b`, `-ub`) are swept per cell and its fastest setting kept and
  recorded. Mila runs the plan it chooses for itself, with nothing a user could not set.
- **The same conditions.** One card and one driver, both builds' versions and CUDA runtimes recorded; each engine sized to the
  test; a warm-up and at least three runs in both, mean and spread shown; nothing else running on the machine.
- **The same work timed.** What each engine's timer includes is stated. Where one counts work the other does not -- Mila's
  generation includes on-device sampling and the token's readback -- it is measured and either removed or shown.

## 4. The page

Per model, a table of every cell and two graphs: prefill tokens a second against prompt length, and generation tokens a second
against context depth, both engines on each. One script in the repository drives both engines and writes the data file, and
the site renders tables and graphs from it, so a rerun is the page's update and no number is copied by hand. The page
gives the card, the method and the command that reruns it.

Its public copy is written once the numbers exist, says only what the cells show, and is measured once, on the CUDA toolkit the
tag ships. The landing page's performance claim links to it and claims nothing the cells do not show.
