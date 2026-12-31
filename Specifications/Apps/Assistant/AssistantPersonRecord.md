# What Mila Knows of the Person

How Mila Assistant learns about the person it works for, keeps it, and gives it to the chats that need it: the overall
half of the context Mila builds, beside each project's journal (`../../Direction/MilaVision.md` 1.1 and 6).

**Status:** direction decided 2026-12-06 (section 1); phase 1 built the same day, with nothing in it platform-specific.
Phases 2 and 3 are *proposed* and not built. Section 3.1, what waits for the person, was decided
2026-12-28 and is built (`0.21.0-dev+237`), but for two ways of deleting a chat.

## 1. Decided

- **Mila learns about the person as another person would** (2026-12-06): through exchanges in sessions, at their end
  or during them, and through scheduled supervisor runs or other processes that read the workspace's projects.
- **Said and inferred are marked:** every entry says which it is.
- **The greeting asks only what matters overall,** and the rest is learned along the way, in chats and project
  sessions. The context Mila builds is per project and overall; the person's is the overall half.
- **No fixed recipe:** what was said once in the greeting was put word for word in every chat's prompt, as what the
  person wanted help with, and steered every chat towards it, a chat about a trip included.

## 2. The record

One record per workspace: a list of entries, each

| Field | |
|---|---|
| `id` | the entry's own, `person-<time>-<random>` |
| `text` | one short statement about the person, in plain words: "Is a retired software engineer", "Likes short answers" |
| `kind` | `said` -- the person said it, in these or nearly these words -- or `inferred` -- Mila concluded it |
| `from` | where it came from: a chat (its id and title), `setup`, `settings` (the person wrote it there), or a process |
| `by` | who wrote it: the model's name, or `person` |
| `time` | when, ISO 8601 in UTC |
| `state` | *Not built:* `kept`, or `waiting` for the person (3.1) |

*Where:* `person.json` in the Assistant area, beside `settings.json`; it is to move to the Workspace's `.mila`, the Workspace's
memory, with the chats (`AssistantProjects.md` 10.1).

The name Mila calls the person stays the setting it is (`person_name`), since the app uses it itself. A full name
offered on the way is an entry, `said`, so it is no longer lost (a walk, 2026-12-06).

Entries are kept until the person deletes them; a deleted entry is gone from the file, not marked. A correction is a
deletion and the person's own entry, or the model's new one. The record is the person's to see in full (section 5).

## 3. How Mila learns

- **Phase 1, during a chat** (*built first*). The model keeps an entry with `remember_about_user` when the person tells
  it something about themselves that would matter in a later chat -- their work, how they like answers, people and
  places they mention, what they are working towards -- as `said`; and when it concludes something the exchange
  supports but the person did not say, as `inferred`, worded as a conclusion. Allowed without asking, since it changes
  nothing outside Mila and the person sees the call in the chat and the entry in Settings. Not kept: anything the
  person asks Mila to forget or calls private, secrets such as passwords, and what is about someone else alone.
- **Phase 2, at the end of a chat** (*proposed, not built*). Said is best caught when it is said; inferred is best
  drawn from a whole exchange. When a chat ends, a pass reads it and the record,
  and adds, or proposes deleting, inferred entries. When a chat ends is `AssistantMasterSession.md` 5's, and Mila already writes
  a project's summary there, while the chat is still in the cache.
- **Phase 3, across the workspace** (*proposed, not built*). Scheduled processes, the supervisor's among them
  (`../../Direction/MilaVision.md` 9.3), read the projects' journals and chats and write what they find, `from` naming the
  process. These are inferred by nature.

### 3.1 What waits for the person

**Decided 2026-12-28, built `0.21.0-dev+237`.** An entry goes into every later chat, where a model trusts it most. So one that outside words
could have planted waits until the person keeps it.

- **From a chat with outside content, an entry waits.** Outside content is `AssistantInterface.md` 5.6's: a page, a file, a paste, an attachment and
  the rest. The model may still call `remember_about_user` unasked, and the reply goes on. The name Mila calls the person follows
  the same rule.
- **What waits reaches no prompt,** no search and no process. That is the entry, in Mila's words. The sentence the person typed is their own and can be found (3.2).
- **One list, never a question each time.** Settings, *About you*, opens with *Waiting for you*: each entry, the chat it came from and
  what that chat had read, with *Keep* and *Remove*. The card in the chat says the entry waits and links there.
- **What is already saved is not trusted either.** When this first runs, every saved entry goes on the list if its chat had outside
  content, or if its chat cannot be checked: the chat is gone, or it is older than the mark on pasted text and so cannot say
  what was typed. **That is every entry a chat has made until now.** What the person wrote in Settings stays kept.
- **Deleting a chat asks about what was remembered from it.** The question lists those entries, kept and waiting, each to keep or remove. One
  kept says it came from a chat since deleted. The same is to hold when Mila is asked to delete it, and for each chat of a deleted
  project; **those two are not built,** and leave the entries as they are.

*The tests:* a scripted model that obeys a planted instruction, and the entry in no other chat's prompt until it is kept; a record from
before the rule, sorted as above; a chat deleted with each answer.

### 3.2 What removing an entry does

*Decided 2026-12-30, built at `0.21.0-dev+249`.* **What is removed is not found again.** It holds for an entry that waited and for one that was kept.

- **The message it came from, and Mila's reply, are left out of every later search** (`AssistantWhatTheModelIsTold.md` 5), which says that a result was left out and why, and never that the words were not there. The stored `remember_about_user` call says which exchange that was; where more than
  one kept the same text, each is left out. The chat still shows them, since it is the person's record.
- **While an entry waits, the typed words are found.** A page may have planted the entry, and cannot have planted what the person typed.
- **What it does not reach:** the same thing said in another message, or a project's note or summary that holds it, since code cannot recognise every way of saying a thing; and the chat it was said in, while that
  goes on. Anything else in that message is no longer found either. So the window never says that Mila forgets it everywhere.
- **How it is told:** nothing is stored of what was removed. A stored `remember_about_user` call that kept something, and whose text no entry made by then still holds, had its entry removed. An entry with the same text made
  later is a new one, and brings the earlier exchange back into no search.
- **One name cannot be traced:** what the person is to be called, kept by `remember_name`, where it waited because the first conversation had read from outside, and was then removed. A name that is kept and one that is removed both leave the record,
  so the exchange is still found.
- *Open:* once chats are kept in a project's `Sessions` folder, which the model's file tools may read (`AssistantProjects.md` 10.1), a file search there would find the sentence again.
- **Deleting the chat goes further:** it also takes the notes that rest on it.

*The tests:* an entry removed, waiting and kept, and its exchange shown by no search, which says that one was left out; the same words typed in another chat still found; an entry
made before this was built, traced by its stored call.

## 4. How a chat is given it

Every chat's system prompt says what Mila knows of the person, each entry with its kind:

```
What you know of the user from earlier chats, each marked as something they said or something you concluded:
- (they said) Is a retired software engineer.
- (you concluded) Prefers to see the commands Mila runs.
```

So a model treats a conclusion as one, and can be corrected. A chat is given the record as it stood when the chat opened,
and keeps that view: an entry added later would change its system prompt, and every turn after it would prefill the
whole conversation again, which normal use cannot afford. What a chat learns is in its own turns
already. The newest entries come first, up to a budget of 4,000
characters (*proposed*, a number no measurement set); past it, older entries are not shown. A tool to read the rest, as
the journal's view has, comes when a record grows past the budget, which no walk has yet reached.

The two fixed lines the greeting used to give every chat ("What the user told you about themselves", "What the user
would like your help with") are gone.

## 5. What the person sees and changes

Settings, *About you*: what Mila calls them, then every entry, newest first, each with *Said* or *Inferred*, where it
came from and when, and a delete control; and a box to add their own (`said`, `from` `settings`, `by` `person`). The
area's note says every chat is given this. The chat shows each `remember_about_user` call as its card, "Remembering
about you", so nothing is kept unseen.

## 6. The greeting

The interview asks what to call the person, says what Mila can do, and offers the model choice. It no longer asks about
the person or what they would like help with; what they tell it anyway is kept as `said` entries. The setup's one
objective is *What to call you*; `note_uses` is gone, and `skip_question` takes `name` or `setup`.

**Moving an older workspace:** a `person_about` or `person_uses` in its settings becomes a `said` entry from `setup`,
once, and leaves the settings.

## 7. Protection

The record is among the most sensitive files Mila keeps, and it is plain JSON, as every file Mila Assistant keeps is.
Whether they are encrypted is undecided (2026-12-27): `AssistantStoreProtection.md`.

## 8. Modules

| Module | Type |
|---|---|
| `Assistant.PersonRecord` | `PersonRecord`: the entries, read and written whole, added, deleted, and the prompt's view |

## 9. Open

- Whether an inferred entry from a chat with no outside content also waits for a yes, or is kept and shown in
  Settings as phase 1 does.
- Which model runs phase 2's pass.
- The budget, once a record is large enough to measure what a model does with it.
- Whether a project keeps entries about the person that matter only there, or its journal is enough.
