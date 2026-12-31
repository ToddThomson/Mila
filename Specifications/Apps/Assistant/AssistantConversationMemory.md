# Mila Assistant: A Memory for Every Conversation

How Mila makes memories from a conversation, revises them, and has the right part of them at hand: what is kept, what is condensed, who does it and when, and how it comes back to a
model whose context is never large enough.

**Status:** starting design for discussion (2026-12-31), read against `0.21.0-dev+249`, specs only, nothing run. Section 1 is *current thinking* and the first part of section 5 is
*decided*. Everything else is *proposed* unless marked, and nothing is to be built from it yet. It joins what `AssistantProjectJournal.md`,
`AssistantWhatTheModelIsTold.md` 5, `AssistantMasterSession.md` and `../../Direction/MilaVision.md` 1.1 and 6 each describe a part of. Its principle is
`../../Direction/MilaVision.md` 3.3. Section 9 lists where it differs from the other specs, which stand as they are until it is decided. How the design was reached is in
`AssistantConversationMemory.Journal.md`.

---

## 1. Direction (*current thinking*)

**The concept: what two intelligences already share need not be said.** A bookmark can be one line because both ends know the rest. The more the two share, the
fewer words carry the same meaning, and the less the context window has to hold.

**So the purpose of this memory is not to store what was said. The conversation does that. It is to build what Mila and the person know in common,** and to have the right part of it at
hand. Mila then gets better the longer the two work together, on the same model and the same machine.

- **Remembering is Mila's work, never the person's.** An assistant does not put the burden of memory on the person. Every choice below is held to this.
- **Every conversation needs a memory pipeline.** People have one built in. A model has a context window, which is never large enough, and yet it must
  always recall the main points. The window is the model's main limit, and working within it is an engineering problem.
- **The conversation is the full memory, uncompressed.** It belongs to every intelligence in it, and all of them can read it. It flows, and is never changed (section 5).
- **Mila makes its memories from it.** They hold *resultants*, what came out of the conversation, in a database that is journaled, indexed and kept in files.
- **Permanent memory is made from the journaled memory.** The supervisor condenses it on a schedule.
- **The memories are Mila's work and the person's property.** Mila writes them, keeps them and brings them up. The person never has to read them, and can always see them, open the
  words they came from, correct them and delete them. There is no journal to read as a page.
- **Past conversations are not listed.** A list of them makes the person do the remembering, which is Mila's work. Each is still there to be opened and read.
- **The exact words are kept.** Pictures, sound and video may roll off after a time. The words and the entries made from them stay.
- **Any intelligence can search Mila's memory:** the person, the master, the supervisor, and a worker.
- **People do not talk in a straight line.** They leave a topic and come back to it. The overall context and the topic in hand must both survive that.
- **The master and the person have the same rights** to every project in the workspace. Changing topic changes which memory is at hand. It does not make
  either of them forget.
- **It is general:** the same pipeline serves any two or more intelligences in a conversation.
- **Mila and the person share a language:** a few concepts, each with one name that both use (section 7). It is the first part of what they share.

**The open part is the way back:** how journaled and permanent memory return to the model's context. That is what sections 3 and 4 propose.

## 2. The four memories

| Memory | What it holds | Who writes it | Its limit |
|---|---|---|---|
| Conversation | The words, as they were said | Everyone in it | None as it is kept. The model reads as much of it as its context window holds |
| Bookmarks | One for each topic: what it is, and where it was left. The first says why the conversation began | The master, or the person | Kept short |
| Journaled memory | Entries, each a resultant: what was decided, found, made or left open, pointing to the words it came from | The master, with the app's facts beside it | None. It is in files |
| Permanent memory | What still holds, condensed from the entries, each line pointing to its entries | The supervisor | Kept small, because it is read often |

One conversation about a garden shed, which wanders off to a holiday budget and comes back:

| | |
|---|---|
| Bookmark | *Shed: going with cedar, waiting for the price of the hinges.* |
| Entry | *Chose cedar over pine because the corner is damp. Budget 1,800. Hinges not priced yet.* |
| Permanent memory | *The shed is cedar, with a budget of 1,800.* |

- **Only the bookmarks are new.** The other three are in the specs already, under these or other names.
- **The last two are one database, Mila's memory.** *Journaled* says how it is kept: entries are added in order and never written over. The files are the
  memory, and an index is made from them, so a lost or doubtful index is made again.
- **A topic is smaller than a project.** One conversation can cover several topics without leaving a project, and one topic can touch two projects. So the
  project in focus is a strong hint of the topic, and not the topic itself.
- **A bookmark, not a stack** (*current thinking*). A stack returns to topics only in reverse order. A bookmark lets any topic be picked up again, in any order.

## 3. The way out: from the conversation to files

```text
words  -->  bookmark  -->  journaled memory  -->  permanent memory
    at the move    at a pause             on a schedule
```

1. **When the topic moves,** the master leaves a bookmark in the topic: one line on where it stands, and what is open. Coming back moves the same bookmark on.
2. **At the next pause,** the master writes the entry in full, while the words are still in its context. The person never waits for it.
3. **Before words leave the context, their entry exists.** If the window fills first, the entry is written then. This is the one step that may not be skipped.
4. **On a schedule,** the supervisor reads the entries since its last run and brings permanent memory up to date.

**Two things are called compression here, and they differ:**

- **Making memory** draws the meaning out of the conversation. Nothing is lost by it, since the conversation is kept. A poor memory can be made again, also by a better model.
- **Making room** takes a topic's words out of the model's context and leaves its bookmark. The model no longer sees them, and can fetch them.

The first always comes before the second. Compaction today does only the second.

**The master decides what is a resultant,** since it was there and knows why something mattered. The supervisor decides what is still worth keeping
near. The app adds the facts, such as files written and commands run, and an entry is checked against them.

**The person can leave a bookmark too** (*current thinking*). *Bookmark this* says that something matters, and Mila does not have to notice it. *Go back to* a
bookmark picks the topic up again. The person's own bookmark is never dropped to save space, only by the person.

**Each step is compression in Shannon's sense** (*current thinking*). Information is what the receiver could not have predicted, and a model that predicts well needs
to be told little. Shannon showed it with a person who guesses a text letter by letter: only the letters guessed wrong need to be sent, if the other end has an identical twin who
guesses the same way ("Prediction and Entropy of Printed English", Bell System Technical Journal 30, 1951). Three things follow (*proposed*):

- **A good entry holds the surprises:** what the master, with its memory, would not have guessed. That is a way to measure an entry (section 10), and not something to tell a model to
  leave out: a local model's wrong guesses are often confident ones, and it cannot say which they are.
- **The writer and the reader must guess alike.** The master writes an entry for itself later, and another model may read it: the person changes models, and what is shared outlasts any
  one of them. So an entry is written in plain words that need no particular reader, and what another model makes of it is measured. Where it is too little, the words are still there.
- **Shannon set meaning aside, and this design cannot.** The most surprising thing said may be a slip of the tongue. What matters still comes from what the person is
  trying to do, which the first bookmark holds.

**The master notices that the topic moved.** A change of project is a sign the app can give it. Most moves have no such sign, so this is a judgement, and
whether a local model makes it well is the first thing to measure (section 10). There is a cheaper way: the bookmarks are written at the pause as well, looking back over words that are
still in the context, and nobody has to notice a move as it happens.

## 4. The way back: from files to the context

The journaled memory is a log, and permanent memory is a checkpoint made from it. To catch up, read the checkpoint, then the log since. This is how a database
recovers, and it means nothing is missed between two runs of the supervisor.

| When | What comes into the context | How |
|---|---|---|
| Always | The bookmarks, and the small part of permanent memory about the person | Given |
| A topic is opened, or picked up again | That topic's permanent memory, and the entries since it was made | Read by the master |
| Something older is needed | The entry, and from it the original words | Found by search |

- **A model can look for something only if it knows there is something to find.** That is the bookmarks' real work. It is also why they are always
  there, and are carried word for word when the conversation is compacted. The library can carry them already (`kept`, `../../Agents/Compaction.md` 2).
- **Mila brings things up** (*proposed*). A search still asks the person to remember that there is something to find. So when the work touches something left open or
  settled before, Mila says so without being asked. Within a conversation the bookmarks tell it. What tells it of older work is *open* (section 11).
- **Memory answers before the words do.** The words hold *Tuesday* as well as the later *no, Thursday*, and a search may find the first alone. So the memory answers, with the words
  behind it as the evidence.
- **A model does not learn from use.** What the person comes to know stays with them, but Mila knows only what is in its context. So the shared part
  that is always needed must be small, and is given each time. The rest is brought in with its topic.
- **The bookmarks cover this conversation only.** They are not a list of the person's projects, which the model is not given (`AssistantWhatTheModelIsTold.md` 4).
- **When space runs low, the topics that were left go first.** Each shrinks to its bookmark, and the topic in hand keeps its words. Compaction today makes one
  summary of everything older, with all topics blended together.
- **Changing the context has a price.** Gemma keeps what it has read up to the first word that changed. Qwen's recurrent state cannot go back, so it reads all of
  the new context again (`../../Agents/Compaction.md` 5.1): about 60,900 tokens in 16.5 s for Qwen 4 35B-A3B on the RTX 5060 Ti. So topics are shrunk at a pause, several together and
  seldom, and not while the person waits for a reply (*proposed*).
- **It helps before the window is full.** Recall fades with depth: on Gemma 4 26B-A4B at 128K, 30 of 35 misses were confident wrong values
  (`../../Tools/ContextProfile.md`). A short context with good memory may answer better than a long one.

## 5. The conversation is never changed, and memories are revised

*Decided* 2026-12-31:

- **A conversation flows.** Nobody edits or revises it, while it goes on or afterwards. A correction is the next thing said, and is part of the conversation too.
- **It belongs to every intelligence in it,** and all of them can read it.
- **What is revised is a memory,** by a later conversation, a pass of the supervisor, or whatever else learns better.
- **A revised passage carries a mark in the conversation.** An old conversation that no longer holds what is true, and does not say so, is of no use to its reader. The words stay as they were
  said, and everyone who reads them sees the same mark:

  > *Let's do it on Tuesday.*
  > **Revised 8 January:** moved to Thursday.

**Three things hold for the mark:**

1. **It says what changed and what that rests on,** never that the words were false. Mila's memory can be wrong too. Where the person says that a mark is wrong, it goes.
2. **It follows the memory.** When a revision is undone, or revised again, the mark changes with it.
3. **No mark does not mean still true.** It means that Mila knows of no change. How often one is missed is measured (section 10).

*Proposed*, as what follows from it:

- **A search gives the mark with the words,** so that an old passage is not taken for the answer.
- **The mark is worked out when the words are read,** from the memory that points to them, and is not stored among them. So it cannot be left behind by a memory that was made again.
- **A conversation that is going on needs none,** since the correction stands in it.
- **What was said last holds, not what was processed last.** A supervisor that reads Tuesday's conversation on Friday night does not undo what was said on Friday. A revision rests on later words, or on
  a better reading of the same ones, so each memory carries the time of its words.
- **A revised memory keeps what it was and why it changed.** Mila can then say that the plan was first Tuesday, and a wrong revision can be undone.
- **Deleting is not revising.** A password pasted by mistake is to be gone, from the stored words and from every memory made from them.

## 6. Rules that hold it

- **An entry is never written over.** A later one can say that an earlier one no longer holds. Permanent memory then changes, and the entries show why.
- **Everything points back.** A line in permanent memory names its entries, and an entry names its words. A poor condensing can be done again.
- **The person can always look, correct and delete.** Told that something is wrong, Mila adds an entry that says so. If asking and searching were the only ways to look, a wrong
  conclusion could sit in memory unseen, and a model would stand between the person and the record. So there is a quiet place that shows all of it, as *About you* does for what Mila remembers of
  the person (`AssistantPersonRecord.md` 5), and a way from an answer to the entry and the words behind it.
- **What the person deletes is gone everywhere:** the words, the entries made from them, what was condensed from those, and the index. An index that kept a
  deleted word would break *private*, so this has a test before an index is relied on.
- **The outside mark travels.** An entry written with outside content in the context is marked, and so is what is condensed from it. A marked entry never
  replaces or revises a clean one, as with a project's two notes (`AssistantWhatTheModelIsTold.md` 5.1). A conversation that starts clean is told only that a marked
  bookmark exists. Otherwise one page read once could steer Mila for good.
- **The words do not roll off.** They are the only whole record, and they are small: 2,000 made-up conversations of ten exchanges took 78 MB (`AssistantWhatTheModelIsTold.md` 12.2).
- **Pictures, sound and video may** (*proposed*), since they take nearly all the room, and only after an entry says what mattered in them. What a person's own bookmark points to stays, and a file or
  picture given to a project belongs to the project. Mila says when one is gone.
- **An entry holds the values that matter as they were given,** such as a number, a name or a command.
- **When Mila acts on something from memory that the person did not spell out, it says what it took them to mean** (*proposed*). A few words that the two understand differently are worse than
  many. Code knows when an answer drew on memory, and a model does not reliably know when it is unsure, so it does not wait for doubt. A wrong reading that is caught becomes a correction in
  memory, and so the shared part grows.
- **Mila can say what it remembers and what it does not.** When it answers from memory, it can name the entry. When it has only the bookmark, it says so, and
  looks.

## 7. A shared language

*Current thinking:* Mila and the person work better together when a few concepts have the same name for both. The list and the rules are *proposed*.

| Word | What it means to both | What the person can say |
|---|---|---|
| Workspace | Everything the two work on | *What is in my workspace?* |
| Project | One body of work, with its files and its memory | *Go to the garden project* |
| Focus | Where the work is now | *Stay on this* |
| Topic | What the conversation is about now | *Something else first* |
| Conversation | Mila and the person talking, in a project or in none | *What did we talk about on Tuesday?* |
| Bookmark | Where a topic was left | *Bookmark this. Go back to the budget bookmark* |
| Memory | What Mila keeps from their work together | *Remember this. What do you remember about it?* |
| Revised | Something said earlier that has changed since | *When did that change?* |

- **One word, one meaning, everywhere:** on the screen, in what the person says, and in what the model is told. If they differ, the two talk past each other.
- **Few, and ordinary.** A person should guess each one's meaning the first time. Nobody has to learn them, and plain sentences work as well.
- **The model is told them** with the concept of its world (`AssistantWhatTheModelIsTold.md` 4). The person learns them by hearing Mila use them.
- **The language grows.** People have their own names for things. Mila uses the person's word once it knows it, and keeps it in permanent memory.
- ***Conversation* is the one word** (*decided*) for what the specs and the window now call a chat, and a session when it is in a project. The project in
  focus says where its entries go, so the place needs no second name. *Session* stays a word for the code: the process behind the window.
- **The screen seldom needs the word** (*proposed*), since past conversations are not listed.
- ***Journal* is not a shared word** (*current thinking*). The person says *memory*. *Journaled* is a word for the design, and says how that memory is kept.

## 8. Any two intelligences

The same steps serve others than the person and the master:

- **Master and worker:** the brief is the worker's first bookmark, and its result is a resultant, which the master enters in memory. A worker may search memory
  within what the master opened to it.
- **Master and supervisor:** they talk through Mila's memory, and need not run at the same time.
- **Two people and a master,** if that ever comes: a conversation may hold only what everyone in it may know. *Open*, and not needed now.

A wall around a project, where someone wants one, limits which memories a conversation may open. It does not change the pipeline, and most work needs none.

## 9. What this changes in the specs

| Today | Where | Under this proposal |
|---|---|---|
| Nothing holds the overall thread of a conversation | - | The bookmarks |
| Nothing shows that something said earlier no longer holds | - | The revision mark (section 5) |
| Older turns become one summary | `../../Agents/Compaction.md` 4 | Topics that were left shrink first, each to its bookmark |
| The conversation is kept as chats, and an earlier one is there to be read (*decided* 2026-12-14) | `../../Direction/MilaVision.md` 1 | Kept: it can be opened and read. It is no longer listed |
| Chats are listed, a project's under it and the rest in the Navigator (*decided*) | `AssistantMasterSession.md` 2, decisions 7 and 8, and 7 | The lists go, last of all (section 12) |
| The Workspace lists its chats, and there is a page of all of them | `AssistantInterface.md` 4.6 | Both go. The conversation in hand stays on the screen, and older words are found by asking |
| A project shows a journal, not a list of chats | `AssistantProjectJournal.md` 1 | The journal as a page goes. What a project shows instead is open (section 11) |
| A stored conversation goes only when it is deleted, from its menu | `MilaAssistant.md` 3.3, on *All chats* | It still goes only when deleted. With no list, a conversation is deleted from where it is read |
| The project's record of commands, files and findings is called its Journal | `../../Direction/MilaVision.md` 1.1; `AssistantProjects.md` 7.3 | It is the facts part of the same memory |
| The search reads the stored files at each call and keeps no index (*decided* 2026-12-30) | `AssistantWhatTheModelIsTold.md` 5 | Memory is indexed once a measurement asks for it. Without one, 2,000 conversations took 0.9 s. The reason against one stands: it must forget what was deleted |
| `search_workspace` is the one search | `AssistantWhatTheModelIsTold.md` 5 | Kept. It finds entries too, and before the words. The person's search and the model's are the same one |
| An account is written when Mila is idle | `AssistantProjectJournal.md` 4 | Kept, with one addition: always before its words leave the context |
| An entry is one stretch of work in a project | `AssistantProjectJournal.md` 3, 4 | *Open:* one entry for a stretch, or one for each topic in it |
| The supervisor writes missing accounts | `AssistantProjectJournal.md` 5 | It also condenses the entries to permanent memory |
| A project has a clean note and a marked note | `AssistantWhatTheModelIsTold.md` 5.1 | They become the project's permanent memory |
| What Mila knows of the person is a record of its own | `AssistantPersonRecord.md` | It is permanent memory about the person. Its rules stand: said or inferred, and what waits for the person's *Keep* |
| A chat is a conversation in no project, and a project's are its sessions | `AssistantInterface.md` 4.6, 4.7 | Both are conversations. The window and the specs change together, in one pass |

## 10. What to measure first

Each on Qwen 4 35B-A3B and Gemma 4 26B-A4B on the RTX 5060 Ti and Gemma 4 12B on the RTX 4070, before anything is built in the app:

1. **Does the master notice that a topic moved?** Real conversations that jump, with the moves marked by hand. Count the moves missed and the moves
   imagined, as they happen and looking back at a pause.
2. **Is a bookmark good enough to pick the topic up again?** Give a model only the bookmark and the entry, and ask what was decided and what is open.
   Give another the whole conversation. A good entry gives the same answers. The model's own
   probabilities also show it: how much less surprising the real conversation becomes once the entry has been read.
3. **Does it look when it has only a bookmark,** or answer as if it remembered?
4. **Does a later correction find the memory it corrects?** Something settled in one conversation and changed in another, weeks later and in other words. Count the memories left as they were, and those
   revised that should not have been.
5. **Is a short context with this memory better than a long one without it,** on the same questions?
6. **What does a change of context cost** in reading time, and can it always be done while the person is not waiting?

If the first fails as moves happen, the rest still works by looking back at each pause.

One more can only be measured once it is in use, and it is the check of the whole design:

- **Does Mila get better with use?** The same tasks, asked with no memory and after weeks of work. Count the words the person needs, the tokens in the
  context, and every time the person has to say something again. The last should fall towards none.

## 11. Questions to settle

1. **What does the network rule make of one memory across projects?** `AssistantWhatTheModelIsTold.md` 9 refuses a command with the network in a conversation that has read outside content and holds something
   from beyond the project in focus. A bookmark left in another project is such a thing, and bookmarks are always in the context, so nearly every conversation could be refused. Also open is whether a
   conversation is clean again once the outside words have left its context and only clean bookmarks stay. *To be settled before that rule is built.*
2. **How much of memory ends up marked as outside?** Reading a project's own file marks the conversation, and so every entry written after it. With a project's two notes the clean one is already seldom written again
   (`AssistantWhatTheModelIsTold.md` 12.2).
3. **What tells Mila that older work bears on what is being said?** It starts with no list, and a search needs a reason to be made.
4. What waits for the person's *Keep* has to be told again until they press it. How does that sit with having to say nothing twice?
5. Does the person see the bookmarks? They would show where every topic was left, and let the person pick one up or correct it.
6. Is an entry a stretch of work, or a topic?
7. How often does the supervisor condense: at night, when the computer is idle, or once enough entries have gathered? The supervisor itself has no design yet. Bookmarks and entries do not need it, and permanent
   memory does.
8. What may permanent memory forget? The entries are all kept, so a line can be dropped safely, but someone must choose.
9. Do bookmarks end with the conversation? If there is one conversation with the master, it does not end, and old bookmarks must move to the entries alone.
10. Where does a topic that belongs to no project go? The Workspace's own memory is the natural place.
11. Which words belong in the shared language, and is *resultant* one of them or a word for the design alone?
12. What does the person see on opening a project, with neither a list nor a journal? *Proposed:* where the work stands, which is its bookmarks and what is open, with
    the search beside it.
13. How long are pictures, sound and video kept, and who decides: a time, the room they take on the disk, or a setting of the person's?

## 12. Small steps (*proposed*)

Each is useful alone, and each shows whether the next is worth building. They come after the search in `AssistantWhatTheModelIsTold.md` 5, which is built.

1. **Bookmarks, tried outside the app.** The three models leave bookmarks in a real conversation that jumps, and a fresh context picks up a topic from its line and
   its entry. This is section 10's first three measurements, and nothing is built in the app for it.
2. **Bookmarks in the app.** They stay in the context, and a topic that was left shrinks to its bookmark. The person can leave one too.
3. **Entries.** Written at a pause, and always before their words leave the context. The search finds them, and a passage whose entry was revised carries its mark.
4. **Permanent memory.** The supervisor condenses the entries on its schedule, and a topic opens with what it needs.
5. **The screen.** The lists of past conversations go once asking finds what they were kept for, and not before. Letting old pictures, sound and video go comes last.

Each step is built for Windows, macOS and Linux.

## 13. The five words

What could make each false here. None is *shown*: nothing is built.

| Word | What could make it false | What would show it holds |
|---|---|---|
| **Local** | A memory of one project carried out by a command in another (question 1) | The scripted model of `AssistantWhatTheModelIsTold.md` 11, with bookmarks and entries of another project in its context, sends nothing |
| **Private** | A deleted word that lives on in an entry, in permanent memory or in an index. Nothing Mila keeps is encrypted | A word deleted is then found in no file of the store and by no search |
| **Safe** | A pass with nobody there that revises what the person settled | Every revision seen, with what it rests on, and undone |
| **Secure** | A page that plants a memory, or revises one | A scripted model that obeys a hostile page changes no clean memory, in that conversation or a later one |
| **Honest** | A memory given as what was said; an old passage given as still true | An answer from memory names its entry; a revised passage is never given without its mark |

## 14. Relationship to other specs

- `../../Direction/MilaVision.md` 3.3 -- the principle; 1.1 and 6, the journal and what Mila knows of the person.
- `AssistantWhatTheModelIsTold.md` -- what the master starts with, the search, the outside mark, and what leaves the computer.
- `AssistantProjectJournal.md` -- for discussion too, and earlier: its events and its one session stand here, its journal as a page does not.
- `AssistantMasterSession.md` -- the one conversation, its end, and the workers.
- `AssistantPersonRecord.md` -- what Mila remembers of the person.
- `../../Agents/Compaction.md` -- how the library makes room today.
