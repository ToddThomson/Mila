# Chat

Paths are under `Apps/Chat/Src/`. The API boundary and the instruct-only rule are in the root
[`CLAUDE.md`](../../CLAUDE.md), *Chat Harness*.

Key files:
- `Chat.Session.ixx` — `ChatSession`: the model as one `Mila::Agents::Agent`, which runs every turn and its tool calls; model hot-switching, the round measurements; never draws or reads input, and reports through `SessionEvents`
- `Console/Chat.ConsoleFrontEnd.ixx` — the console over the session: slash commands, tables, the live display, Ctrl+C stops a reply
- `Models/Chat.ModelCatalog.ixx` — resolves a store name to a loadable model, and owns the load refusals
- `Settings/Chat.Config.ixx` — `ChatConfig`: the model a store name resolved to (its `WeightQuantization`), its device, context length, effort and sampling
- `Models/Chat.Footprint.ixx` — what a model would allocate at a context length, without allocating it
- `Console/Chat.Renderer.ixx` — `ConsoleRenderer` (standalone non-exported module): braille spinner, solid-color response blocks, word-wrap with leading-indent preservation, Unicode welcome box, ANSI stats line
- `Settings/Chat.SettingsResolution.ixx` — the layered config resolution, compiled defaults included
- `main.cpp` — entry point and the command line

Models are named by their store name, not by an alias table — `/model <name>` reports, `/model load <name> [quant]` loads, and lookup case-folds. See `Specifications/Apps/Chat/ChatConfiguration.md` for the layered config resolution.

Every family streams live: each round's reply is read as it arrives by the template's `Conversation::ReplyReader` in the library, which routes reasoning, answer and calls by the template's own markers, and is the same reader `parseReply` runs, so what streamed is what was parsed. The console's stream validator still checks the streamed transcript against the buffered render.
