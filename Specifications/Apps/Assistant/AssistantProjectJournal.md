# Mila Assistant: One Session with the Master, and a Journal for Each Project

**Status:** design for discussion (2026-12-29, section 4.1 and questions 4, 5 and 8 on 2026-12-30), read against `0.21.0-dev+237`, specs and code, nothing run. The
direction in section 1 is *current thinking*, everything else is *proposed*, and nothing is to be built from it yet.
Section 6 lists the decisions it would reverse. `AssistantConversationMemory.md` (2026-12-31, for discussion as well) takes its events and its one session further, and
has no journal for the person to read as a page.

---

## 1. Direction (*current thinking*)

- **A project shows a journal, not a list of chats.** Every chat goes through the one master, so a list of chats no
  longer describes a project.
- **The journal is not the project's history.** An entry gives an account of what happened in the session, with the full
  session it came from. What else an entry holds is open (section 4).
- **A project's journal is in order of date and time.**
- **An entry comes from a chat with the master.** It goes into the journal of the project in focus, or into the Workspace's when none is.
- **There is one session with the master.** Events mark it: the master starting and stopping, and its focus moving.
- **The supervisor's scheduled runs use the same events.**
- **Gaps are recognized:** a quiet gap in the session, and work that has no account yet.

## 2. The shape

```text
Session   the one conversation between the person and the master, across every project
Events    facts the app records as the session goes: started, focus arrived, focus left, quiet, stopped
Journal   what the person reads in a project: entries, each an account written from the events and the session
```

- **Moving to another project no longer cuts the session.** It leaves an event in it. The model's conversation already
  goes on across a move (`AssistantMasterSession.md` 4.1); only the saved chat is split today.
- **Events and the journal are two layers.** Events are facts, written by the app, never by a model. The journal is an
  account for the person, written by a model and checked against the events.
- **The project's page shows its journal** in place of *Chats*. The Workspace has a journal too.

## 3. Events

| Event | When the app records it | What it does |
|---|---|---|
| Master started | The session opens | Entries a crash or a quit left without an account are found |
| Focus arrived | The first message or call in a project, or in the Workspace | Its entry opens, or goes on if one is still open |
| Focus left | The first message or call somewhere else | The entry is ready for its account, once its work has finished |
| Quiet | Nobody has been working for a set time | Open entries close, and the session goes on |
| Master stopped | The app closes | Open entries close |

- **Focus means work:** a message written there or a call that runs there. Looking at a project's page is not focus.
- **Quiet means nobody is working.** A reply, a worker or a long session still running is not a gap.
- **Work outlasts focus.** A worker still running in a project keeps its entry open after the person has moved on.
- **The person's actions are the same facts** (*decided* 2026-12-30): focus among them. Which of them the model is told, and in whose name, is
  `AssistantWhatTheModelIsTold.md` 7's.
- **The record already has a place for these.** `AssistantWorkspaceNodes.md` 3's envelope holds them with `by: app` and
  `standing: fact`, each in the record of the node it happened in.

## 4. A journal entry

| Part | Written by |
|---|---|
| What happened, in a short account | Mila |
| What was decided with the person | Mila |
| What is left open, and the next step | Mila |
| Files made or changed, each linked to its version in history | The app |
| Commands run and how each ended | The app |
| Which outside content came in, and when. Only the parts Mila wrote after it are marked (`AssistantWhatTheModelIsTold.md` 5.2) | The app |
| The person's own note, or a correction | The person |
| The session itself, opened at this project's part | The app |

- **The account is written when Mila is idle,** not as the person moves, since it takes a model call. The best time is
  the quiet gap: the person is away and the card is free.
- **Quitting does not wait for it.** Today's summary may use up to 1,024 tokens, about 23 s at 45 tokens a second
  (arithmetic). The next start, or the supervisor, writes what is missing.
- **The app's parts are there at once,** so an entry without its account still shows what was done.
- **A correction is added beside the account.** The session itself never changes.
- **A marked part informs Mila and never directs it.**

### 4.1 The name, and the session's own words

- **The session as a whole needs no name; each stretch of it in a project does** (*current thinking*). A name hints at what it was about, which a date cannot. A stretch and its
  entry are the same event, so they share one name.
- **The name is a hint, and the project, date and time say which entry it is.** So two entries may have the same name, which two chats may not today.
- **Mila names it after its first reply,** as it names a chat today, and the person can change it. A stretch can turn to something else, so Mila looks at the name once more when it writes the
  account. Until there is a name, the first words of the person's message stand in for it.
- **A name may hold words from outside,** when the stretch had read any. The person always sees it. A search leaves it out until the result is opened (`AssistantWhatTheModelIsTold.md` 5).
- **The session's words are kept once, apart from the journal,** and an entry opens them at its own stretch. A deletion then has one copy to remove, and an account can be checked against what was said.
- **Each project may hold its own stretches,** in the `Sessions` folder `AssistantProjects.md` 10.1 gives it, the one session being all of them in order of time. A project moved or deleted takes its own with it.

## 5. The supervisor

- **It reads the events since its last run,** which say where something happened. If nothing did, it needs no model.
- **It fills gaps:** it writes the accounts that are missing.
- **It has entries of its own,** marked as the supervisor's, in each project it worked in.

Three rules hold it:

1. **Facts first.** An account is compared with the events before it is trusted. `MilaVision.md` 9.3 has the run that
   said it had written files it never wrote.
2. **It never rewrites the master's account.** Where it disagrees, it says so in its own entry.
3. **Its own events are not news,** or each run would give the next one a reason to start.

The master starting work is also its signal to give the card back.

## 6. What this changes in the specs

| Today | Where | Under this proposal |
|---|---|---|
| A chat has one context, and a message elsewhere ends it (2026-12-15) | `AssistantMasterSession.md` 4.2, 5 | Reversed: the session goes on and an event is recorded |
| The project's list is *Chats* (2026-12-15) | `AssistantMasterSession.md` 2 (decision 7), 4.3; `AssistantProjects.md` 8 | Replaced by the journal |
| A quiet gap is judged at the next message, "never by a timer" (2026-12-14) | `AssistantMasterSession.md` 5 | A timer in the app. The reason against one was that it would cut the person off; here it closes an entry and cuts nothing |
| A quiet gap and the app's end each end the master session | `AssistantMasterSession.md` 2 (decision 5), 5 | A gap closes entries only |
| "The project's record is its Journal, writeable by all intelligences" (2026-12-01), holding commands, files and findings | `MilaVision.md` 1.1; `AssistantProjects.md` 7.3; `AssistantWorkspaceNodes.md` 2 to 4 | That record stays as designed and needs another name, such as the project's *record*. *Journal* becomes what the person reads |
| A project session is one chat's part in a project | `AssistantMasterSession.md` 3, 4.3 | It becomes the journal entry |
| The supervisor "reads journals, not transcripts" | `MilaVision.md` 9.3 | It starts from events and accounts, and reads a part of the session only to write a missing account |

It would also settle what `Issues/Vnext.md` leaves open under *What a chat, a session and an "active" chat are*.

**In the code** (`Apps/Assistant/Session`, read at +237, not run): a project's summary is written at *New chat*, at the
quiet gap and when a full context rolls over (`endChat`, `rollOverChat`). It is not written on a move to another project
(`beginChatIn`), on a change of model (`startNewConversation`), or when the app closes. Work ended in those ways has no
summary today, whatever is decided here.

## 7. Local, private, safe and secure

- **Safe, and the hardest point here.** The mark for outside content stays "until the chat ends, and a new chat starts
  clear" (`AssistantInterface.md` 5.6). If the session never ends, one web page read on Monday marks everything until
  Friday, in every project, and Mila asks before far more. Clearing the mark while the model still holds the page would
  be unsafe. See question 1.
- **Permissions.** *Allow for this chat* ends today when the person moves to another project. It must not quietly become
  *allow for the whole session*, so it would end when focus leaves.
- **Private.** One session holds every project's words. An entry opens the session at its own project's part, and
  another project's part should not show there by accident.
- **Local.** Events say when the person worked and on what. They stay on the computer, under the same protection as the
  chats, whose encryption is still undecided (`AssistantStoreProtection.md`).
- **Deleting.** Deleting an entry or a project must also remove its part of the session and whatever was derived from
  it.

## 8. Questions to settle

1. **What clears the outside-content mark in a session that goes on?** Suggested: the mark belongs to the model's
   context, not to the session. That is the mark on what Mila may do; what is stored carries its own (*decided* 2026-12-30, `AssistantWhatTheModelIsTold.md` 5.2). It clears only when the model starts with a clean context, never at a move or a gap by
   itself.
2. **Does the model start with a clean context after a long quiet gap?** The person's conversation goes on either way.
   Clean clears the mark and keeps the context short, and Mila then relies on the journal. Kept remembers everything,
   the mark included.
3. **What happens to *New chat*?** Suggested: it becomes the person's way to give Mila a clean context.
4. **How much of the session does an entry show?** The project's own part only, or the whole session opened at that part?
   Suggested: its own part, under the entry's name, with a way to the whole (4.1).
5. **Does everything get an entry?** Suggested: yes, every stretch. Without a list of chats the journal is the only way from a project to what was said there, so a stretch with no entry could not be reached.
   The app writes its parts at once, and Mila an account only where something was done, decided or left open. A quick question is one line; many in a day can be folded together. This replaces the
   first suggestion, that a quick question leaves none.
6. **How long is a quiet gap?** Four hours today (`kQuietGap`), a starting value.
7. **Does changing the model stay in the same session?** Today it starts a new conversation (`Issues/Vnext.md`).
   Suggested: yes, as one more event.
8. **How is the past found?** *Decided* 2026-12-30: one search finds exchanges of the session itself, so nothing depends on an account having
   mentioned it, and names each by its name, project, date and time (`AssistantWhatTheModelIsTold.md` 5). An entry would be one more kind it finds.

## 9. A possible order, once agreed

1. Settle questions 1 to 4, then change the specs in section 6.
2. The events, recorded by the app. No model.
3. The entry with the app's parts, and the project's page showing the journal.
4. The account, written when idle, with missing ones written at the next start.
5. The supervisor's part, with the supervisor.
