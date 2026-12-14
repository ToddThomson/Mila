# A question aside

How an agent asks its model one short question about the conversation without the question or its answer joining the
conversation: first, the name of a chat that has none.

**Status:** proposed 2026-12-13, and overtaken the same evening. Todd asked for it that day ("We still cannot name a chat!
This is just such a basic thing and it doesn't work. It must!"), after deciding on 2026-12-12 that Mila names an unnamed
chat in one extra model round when its first reply ends (`../Apps/AssistantWorkspaceNodes.md` 5.3, *Open*, choice B).
**Decided that evening** (Todd): "The first thing that Mila MUST do is name the chat upon receipt of the first message
that the user starts the chat with", which he takes up at the start of the next session. *Built meanwhile, to be
replaced:* the question asked in the app after an unnamed first reply (`SessionProcess::askForChatName`), through the
agent's public `prompt` and the model's `generate`, with no library change; its reply cap of 1,024 tokens is a number of
Claude's, not Mila's (section 5 and *Thinking* below are unmeasured). On Gemma 4 26B-A4B in Todd's test workspace it
ran five times: one name; one `name_chat` call, refused then and accepted since; two replies that reached the cap (512,
then 1,024), whose tokens were not looked at; one that failed before failures were logged.

---

## 1. Why the prompt alone does not name a chat

Mila Assistant offers `name_chat` in a chat's first reply, and its prompt asks the model to call it before anything else
(`Apps/Assistant/Prompts/general.json`, passage `name_chat`). Models skip it:

- Gemma 4 26B-A4B Q4_0, Todd's run of 2026-12-13 14:44: a chat in Household spending replied, called three tools, and
  never `name_chat`. On 2026-12-12 it named none of four chats (5.3).
- Gemma 4 12B Q4_0, my run of the same day: the Workspace chat replied and named nothing.

A call the model may make is one it may skip. A name has to come from a question the model has to answer.

## 2. The shape

```cpp
/// The model's answer to one question about the conversation as it stands, which never joins it: no turn is added,
/// and nothing the next response reads is changed. Between responses.
std::optional<std::string> Agent::answerAside( std::string_view question, const AsideLimits& limits,
    std::stop_token stop = {} );

struct AsideLimits
{
    dim_t reply_tokens{ 256 };   // reasoning and answer together
};
```

- **What the model reads:** the conversation rendered as the next response would render it, the same system prompt,
  tools and template variables, then `question` as a user turn, then the generation prompt. Nothing about the render
  differs before the question, so the prefix the model's cache holds from the last response is reused
  (`../PromptCaching.md`): only the question is prefilled.
- **What it writes:** read with the template's own `ReplyReader`, as `writeSummary` reads a compaction summary
  (`Compaction.md`). The answer is the reply's content. A tool call, an empty answer, or a reply that runs out of
  `reply_tokens` is no answer: `std::nullopt`, with nothing run.
- **What it leaves:** `Session::turns()` exactly as before. The model's cache then holds the conversation and the aside;
  the next response shares the conversation's prefix with it and prefills from where they part, which is where its own
  message begins. So the aside costs its own prefill and decode once, and nothing later.
- **Thinking:** as the conversation has it. Turning it off would change a template variable, and with it, in some
  templates, the text before the question, which would read the conversation again. A model that thinks spends part of
  `reply_tokens` on it; 256 is a guess to be measured (section 5), not a rule.
- **Stop:** a stop ends the aside with no answer.

The agent knows nothing of chats or names. "One question, answered aside" is the whole of the library's part; what is
asked, and what is done with the answer, is the program's.

## 3. Mila Assistant's use

When a chat's first reply ends and the chat has no name -- the model did not call `name_chat`, and the person did not
name it -- the session asks, before it says the turn is over:

> Give this chat a name of two to five words, from the user's own words for what they want in it, such as Lisbon Trip
> Dates or Budget App in Python. Write only the name.

The answer goes through `chatName` and the same checks as a `name_chat` call, and is kept as named by Mila. The window
shows it as it shows a `name_chat` call: *Mila named this chat "..."*. No answer leaves the chat *New chat*, and the next
reply's prompt still offers `name_chat`, so a later reply may name it.

`name_chat` stays: a model that calls it names the chat in the reply itself, with no aside.

## 4. What it does not do

- It is not a hidden turn. Nothing of it is stored with the chat, and the model never reads it again.
- It does not run tools, and is not offered as a way to run them.
- It is not compaction's summary, which replaces turns; it shares only the reading of the reply.

## 5. Before it is kept

Measured on Gemma 4 26B-A4B Q4_0 and Gemma 4 12B Q4_0 at their defaults, thinking on:

1. Of twenty first replies with no `name_chat`, how many asides give a name `chatName` accepts, and how many tokens
   each spent.
2. The time an aside adds at the end of a first reply, and that the next response's prefill is no longer than without
   it (the cache's prefix held).

`reply_tokens` is set from 1, not before.

## 6. Tests

- `Agent`: an aside leaves `Session::turns()` unchanged; its prompt is the next response's prompt up to the question; a
  tool call, an empty reply and a reply cut short are each no answer.
- Session: an unnamed first reply is followed by one aside; a chat named by `name_chat` or by the person is not; an
  answer `chatName` refuses leaves the chat unnamed.
