# A question aside

How an application asks its model one short question that never joins the conversation: a chat's name first, then a
session's summary and a project's note.

**Status:** built 2026-12-22 in Mila Assistant (`SessionProcess::generateAside`), on what the library already offers. An
`Agent::answerAside` in `Mila::Agents`, proposed 2026-12-13, was not built: the application asks through the model handle.

---

## 1. A chat is named in a prompt of its own

Two ways of naming a chat within its conversation were built and replaced:

- **A tool, `name_chat`, offered until the chat had a name.** A call the model may make is one it may skip: Gemma 4
  26B-A4B named none of four chats on 2026-12-12 and Gemma 4 12B named none the next day. The tool leaving once the
  chat was named also changed the prompt near its start, so the next message would read all of it again.
- **A question after the first reply, at the conversation's end.** It carried every tool, and Qwen 4 35B-A3B answered by
  calling another one (2026-12-21); Gemma 4 26B-A4B twice reached its reply cap with no name. It also moved the model past the
  conversation, which a model with recurrent layers cannot step back from.

So the name is asked for apart from the conversation: a system prompt of one line, no tools, thinking off where the
template has the choice, and the person's own messages quoted between lines (`Assistant.ChatNaming`). Tried on twelve
first messages, commands and a request to ignore the question among them, Qwen 4 35B-A3B Q4_0 and Gemma 4 26B-A4B Q4_0
each named twelve.

## 2. Mila Assistant's use

- **When:** as the first reply ends, before the turn is said to be over, so the person's first words never wait for a
  name. A greeting says nothing to name a chat for: the model answers *None*, the chat stays *New chat*, and the next
  reply's end asks again with everything the person has written, up to 2,000 characters.
- **The conversation is set aside and put back** (`ILanguageModel::saveState` and `restoreState`) around the question, so
  the next message reads only itself. The same holds for the session summaries and project notes, which are asked at the
  conversation's end since they are about it. A state that cannot be saved, for want of host memory, is a warning: the
  answer is as good and the next message reads the chat again.
- **The answer** is read by `chatName`, which takes off a label, quotes, emphasis or a full stop. Another chat's name takes
  a number. It is stored and shown as a `name_chat` call, *Mila named this chat "..."*, though the model is offered no
  such tool.

Measured on Qwen 4 35B-A3B Q4_0 (5060 Ti, automatic context, 2026-12-22): the reply's end to the turn's end took 0.8 to
1.0 s with the question and nothing without it, and the message after a chat was named had its first token in 0.38 s. In the same runs, driven
through `mila-session`, every chat given something to be named for was named: ten on Qwen 4 and nine on Gemma 4 26B-A4B.

## 3. What it does not do

- It does not pass for the person's words (*decided* 2026-12-30, not built): the question is a user turn because the templates answer only one, and its
  first words are to say that the app is asking (`../Apps/Assistant/AssistantWhatTheModelIsTold.md` 3).
- It is not a hidden turn. Nothing of it is stored with the chat, and the model never reads it again.
- It does not run tools, and is not offered as a way to run them.
- It is not compaction's summary, which replaces turns; it shares only the reading of the reply.

## 4. Tests

`Apps/Assistant/Session/Tests/ChatNaming.cpp`: the question quotes only what the person wrote, a chat with nothing written
is asked nothing, a long message is cut between characters, and a name is read without what a model puts around it. That the
conversation comes back as it was is `saveState`'s own test; that the next message reads only itself was seen in real chats.
