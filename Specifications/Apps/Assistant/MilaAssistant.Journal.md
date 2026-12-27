# Mila Assistant: Journal

How `MilaAssistant.md` was designed and built, in dated entries. It decides nothing; the spec does.

## 2026-10-20: a window over Chat's session

It began as `ChatDesktop.md`: a window for Chat, for the developer deciding whether to build on Mila. The choices that
have lasted were made that day. The session would be its own process and the window a client of it over a written schema,
so neither's fault takes the other down; the page would be plain HTML with no build step; and the window would be Electron,
one presentation layer for three platforms, at the cost of keeping a Chromium current.

## 2026-10-24: the session split, and a real model in the window

The first real step was taking Chat apart. `ChatSession` came to hold the model and the settings and never draw or read
input, its events going out through `SessionEvents` and its requests being its methods, while the console kept the
formatter, the renderer, the spinner and the slash commands. Streams of a piped 24-line session, on Llama 3.2 3B and 3.1
8B, Gemma 4 12B and 26B-A4B and Qwen 3.8 27B, came out byte for byte as before the split, once the spinner's frames and the
timestamps were taken out, and a mutant in the streamed thought break was caught.

Two defects surfaced with it. `/context` ended the process on Qwen before any turn, and on Llama after any reply, because
the floor rendered the history as a prompt; it measures the history with the next turn's user message now. And a word
still being streamed when a tool call interrupted the reply was printed after the trace line.

The session process followed the same day, then the window over it. On the RTX 5060 Ti a script drove the process over
stdio: Llama 3.2 3B FP4 for the buffered reply, the length and context endings, a load refused and a tool call; Gemma 4
26B-A4B Q4_0 for the streamed reasoning; Qwen 3.8 27B FP4 for a call with reasoning through the template; and `gpt2-small`,
the smallest published model, installed into an empty store in 196 progress messages and removed with every file
reclaimed. Through the window, a reply of 18,264 tokens, the multiplication tables to 40 by 40, streamed with no frame over
17 ms. The real session showed the schema wrong in one place: a stored tool call kept too little, so a reopened card showed
the tool's name twice, lost *Declined*, and dropped a call the person had stopped.

The same day the app's name and audience turned over. It had been a window for developers. It became Mila's own application
for the person at the computer, beside Chat rather than over it, and the release moved two weeks, to 2026-12-04, for it; that
date has since passed, and v0.21.0 carries far more than those phases.

## 2026-10-26: activities, for three weeks

The layout until then had a model picker in its header and sampling on the main path, the shape of LM Studio. It was
replaced by the work a person came to do: four cards, *Ask & Explore*, *Build & Code*, *Research & Analyze* and *Get Things
Done*, each with its own prompt, tools and grant, the model kept resident across a change. On Gemma 4 12B Q4_0 it listed a
folder, read a file, fixed a bug with one exact edit, took a declined write as declined, and read a Wikipedia article and
answered from it.

What the cards got wrong was making the person choose before saying anything. On 2026-11-16 they went: one prompt, every
tool, and a folder asked for when the work first needs one (`AssistantInterface.md`). What stayed from them is section 1's
argument, that the person chooses the work and Mila the intelligence.

## 2026-10-27: the shared session dissolved

The split had been shaped so that `Mila::Agents` could take it over, and it was sooner than planned. An agent became a model
and a session in the library, and the target the two front ends shared, `MilaChatSession`, went. At `0.21.0-dev+105` the
window's session read its own settings and prompts and lost Chat's canned weather tool; at `+108` Chat's became part of
`mila-chat`, with no family's code left in it.

## 2026-11 and 2026-12: past the page's first design

Projects, the workspace as a tree, a project's own app and one conversation in place of many each took a spec of their own,
and this document's layout fell behind them. On 2026-11-21 it was renamed `MilaAssistant.md`, with the application. For the
Mac, the store and the signed download were both tried on paper and then on the machine: inside the App Sandbox a second
sandbox is refused, and with it every command Mila runs, so on 2026-12-02 the Mac's Mila became the signed download.

## 2026-12-27: the top document again

A reading of every spec against the current direction found this one describing an application that no longer existed: a
Chat session that had been dissolved, activities that had gone, a macOS session waiting for a Metal backend that runs. It
was brought to what is built and given the table of features and their specs, and its history came here.
