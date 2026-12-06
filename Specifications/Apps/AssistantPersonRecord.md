# What Mila Knows of the Person

How Mila Assistant learns about the person it works for, keeps it, and gives it to the chats that need it: the overall
half of the context Mila builds, beside each project's journal (`../Direction/MilaVision.md` 1.1 and 6).

**Status:** direction decided 2026-12-06 (Todd, section 1); the design below is *proposed*, phase 1 being built the same
day on Windows, macOS and Linux alike (nothing in it is platform-specific). Phases 2 and 3 are not built.

## 1. What Todd decided

- **Mila learns about the person as another person would** (Todd, 2026-12-06: "I want Mila to learn about the user
  just as another person would through session exchanges (at the end of a session or during?) (but also through
  scheduled supervisor or special processes that look at the workspace projects)").
- **Said and inferred are marked** ("Said and inferred are v important markers"): every entry says which it is.
- **The greeting asks only what matters overall** ("In the 'Greetings' chat we should ask for things that are important
  overall (or just learn as we go along through chats and project sessions)"). The context Mila builds is per project
  and overall ("specifically by project and overall"); the person's is the overall half.
- **No pigeonholing** ("we are pigeonholing again"): what was said once in the greeting was put word for word in every
  chat's prompt, "What the user would like your help with: design software and code using C++ 23", a chat about a trip
  included.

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

*Where:* built first as `person.json` beside `settings.json`; it moves to the Workspace's `.mila`, the Workspace's
memory, with the chats (Todd, 2026-12-06, `AssistantProjects.md` 10.1).

The name Mila calls the person stays the setting it is (`person_name`), since the app uses it itself. A full name
offered on the way is an entry, `said`, so it is no longer lost (Todd's walk, 2026-12-06).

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
  drawn from a whole exchange. When a chat is left -- another opened, or the app idle -- a pass reads it and the record,
  and adds, or proposes deleting, inferred entries. What counts as the end of a chat is part of this phase: a chat has
  no end today.
- **Phase 3, across the workspace** (*proposed, not built*). Scheduled processes, the supervisor's among them
  (`../Direction/MilaVision.md` 9.3), read the projects' journals and chats and write what they find, `from` naming the
  process. These are inferred by nature.

## 4. How a chat is given it

Every chat's system prompt says what Mila knows of the person, each entry with its kind:

```
What you know of the user from earlier chats, each marked as something they said or something you concluded:
- (they said) Is a retired software engineer.
- (you concluded) Prefers to see the commands Mila runs.
```

So a model treats a conclusion as one, and can be corrected. A chat is given the record as it stood when the chat opened,
and keeps that view: an entry added later would change its system prompt, and every turn after it would prefill the
whole conversation again, which normal use cannot afford (Todd, 2026-12-03). What a chat learns is in its own turns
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

The record is among the most sensitive files Mila keeps. The vision's promise is encryption at rest with the platform's
key store (`../Direction/MilaVision.md` 6); no store of Mila Assistant's has it yet, this one included. Admitted to
v0.21.0 for every file Mila remembers (Todd, 2026-12-06): `AssistantStoreProtection.md`.

## 8. Modules

| Module | Type |
|---|---|
| `Assistant.PersonRecord` | `PersonRecord`: the entries, read and written whole, added, deleted, and the prompt's view |

## 9. Open

- Whether an inferred entry is shown to the person for a yes before every chat is given it, or kept and shown in
  Settings as phase 1 does.
- What phase 2 counts as the end of a chat, and which model runs its pass.
- The budget, once a record is large enough to measure what a model does with it.
- Whether a project keeps entries about the person that matter only there, or its journal is enough.
