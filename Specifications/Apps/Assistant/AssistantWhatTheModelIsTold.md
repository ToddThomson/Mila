# What Mila Assistant Tells Its Models

What a model knows when it starts, what it looks up, and in whose name each thing in its conversation is said: the person, the
app, the master and its workers. It also says what must hold before looking around the workspace is free of questions.

**Status:** *decided* 2026-12-30, except where marked *proposed* or *open*. **Built:** steps 1 to 3 of section 12.3 at `0.21.0-dev+247` (the library's part, the
app's turn, a project's instructions and notes, and the person's actions), and step 4, the search, at `0.21.0-dev+249`. Section 13 says what that replaced. How the design was reached is in `AssistantWhatTheModelIsTold.Journal.md`.

---

## 1. The design in short

1. **Nobody speaks as someone else.** The person, the app, the master and each worker have a name of their own in a conversation.
2. **The master starts with the concept of its world,** the day, and the project in focus. It is not given a list of what the workspace
   holds.
3. **It finds the rest with its own tool calls,** above all with one search over the workspace.
4. **The person is an intelligence.** What they do in the window tells Mila something, as their words do.
5. **A worker knows what the master gives it,** and may reach what the code allows.
6. **Hard rules are few** (section 2). Everything else is guidance, changed by what is measured.

## 2. The hard rules

These are held by code, whatever a model does:

1. **Each voice keeps its own name** (section 3).
2. **Outside content keeps its mark** wherever it goes: a search result, a brief, a summary, a file.
3. **What Mila may reach or change, and what leaves the computer, is decided in code** (section 9).
4. **Nothing earlier is read again** because something small changed. What is new is added at the end of the conversation.

Measurement says whether Mila is good. It cannot say that Mila is safe: a page that is resisted 99 times in 100 only has to
try 100 times. So rules 2 and 3 stay in code however well a model scores.

Left free, to be tuned by measuring: how the master's world is described, when it searches, how much a result returns, which of the
person's actions it is told, and what it writes in a brief.

## 3. Voices

| Who | What is theirs | In the conversation |
|---|---|---|
| The person | What they type, attach or paste. A paste or an attachment is still outside content (`../../Agents/Messages.md` 5) | The person's message |
| The app | Facts it vouches for: the day, the project in focus, what the person did | A turn in the app's own name |
| The master | Its replies, its calls, and the summary of its own long conversation | The model's turns |
| A worker | Its result | The answer to the master's call |
| The master, to a worker | The brief | The message the worker answers, which says it is the master's |

- **The app never writes a call the model did not make,** and never a message the person did not write.
- **The app's turn is a system turn, placed before the person's message.** The message is then the last thing read, and
  nothing before it changes. The templates of Qwen 4, Gemma 4 and Llama render a system turn where it stands
  (`rendersLaterSystemTurns`). How it is worded matters to Qwen 4 (12.2).
- **Qwen 3.8's template refuses a later system turn.** It is deprecated and gets no work of its own: there a change is written into the first
  system turn, and the conversation is read again.
- **The app's turn holds facts, and never text from outside.** A system turn is what a model obeys most. Words in it that someone else
  wrote, such as a project's name, are quoted, kept to one line and a set length, and their author is known.
- **A question asked aside** (`../../Agents/QuestionAside.md`) never joins the conversation. The templates answer only a user turn, so
  it keeps that shape and says in its first words that the app is asking.

**Open:** the setup's greeting. The app shows a fixed text as Mila's first message (`AssistantOnboarding.md`), and it is stored as
the model's words. Either the model writes it, or it is shown as the app's.

## 4. What the master starts with

- **The concept of its world,** in the system prompt, the same in every conversation. A sketch:

  > The user's workspace is a graph of projects. A project can hold other projects, and has its own chats, notes, plan, files,
  > records and perhaps an app. You find anything in it by searching.

- **The day and the time zone,** in the app's turn at the start, and again with the next message once either has changed: *Date: 2026-12-30, Wednesday.
  Time zone: ...*, figures first (12.2). **The exact time it looks up,** with `where_and_when`, which the model alone calls.
- **The project in focus,** or that it is the Workspace: the project's name, its purpose and its instructions (section 6). Told when the focus
  changes, with the next message. *Selected* and *in focus* mean the same thing.
- **What it knows of the person,** as today (`AssistantPersonRecord.md` 4).

**No list of projects is given.** Names are the person's own data. A name in every prompt could leak, could carry an instruction into the place a
model trusts most, and would have the conversation read again at each change (`AssistantInterface.md` 5.2).

**A project's notes, plan, records and app are not given either.** The model reads them when the work needs them. This is the design's main risk:
a model may answer without looking. In the household spending run of 2026-12-13 every chat began by hunting for the project's one file, and an
app's first version was written without its kit. *Measured* (12.2): both models look. A line saying what the project has, such as *it has notes and a plan
with steps left*, changed nothing, so it is not given.

The supervisor, when it is designed, is the same case with the whole workspace and no focus (*proposed*).

## 5. Search

*Decided* 2026-12-30, built at `0.21.0-dev+249`. **One search over the workspace, and one way to open what it finds.** For the model the two replace
`search_chats` and `search_records`, and reach what neither did: projects' names and purposes, their notes and their plans. A project's app keeps
`search_records` (`AssistantProjectApps.md` 5). Section 5.1 is the rule for a project's notes, 5.2 what counts as outside, 5.3 how words match, and 5.4 when it asks.

| Tool | What it takes | What it gives |
|---|---|---|
| `search_workspace` | `words`; `where`: the workspace, the project in focus, or a project by its name with all it holds; `kind`: projects, notes, plans, conversation or records. All may be left out | Results, best first, each with an id |
| `read_found` | An id a search in this chat gave, and the part of a long one | The whole of it, in whichever project it is |

- **With no words it lists,** newest first. *Which projects do I have?* is answered without moving the person's window, which `open_place` does.
- **The answer names what was looked in, the kind with it:** *in the records of the whole workspace*. Where the kind asked for holds none of the words, the same call looks in every other kind within the same reach and says so. Told only *nothing
  was found*, Gemma 4 12B took that for the whole workspace and tried other words, in one reply 27 calls (12.2).
- **Where there is more to read it says so:** that `read_found` opens a result, only when something was cut short or not shown; and with a project, how to list what that project holds.
- **By words first, by meaning later, behind the same tool,** so the way Mila works does not change when meaning is added.

**What is found in a conversation is an exchange:** a message and Mila's reply to it, never a whole chat.

- **It is named by its name, project, date and time.** The name says what it was about, the others say which one it is. The name is the chat's
  title. If a project comes to show a journal in place of its chats (`AssistantProjectJournal.md`), it is the entry's, and the search does not change.
- **Every message is stored with its own time.** Until this was built only its chat had dates. For a message stored before, the result says when its chat last changed.
- **Each voice keeps its own name.** Only what the person typed is given as theirs. Pasted text is outside content, and a line the app wrote is not found.

**Outside content takes a second call.** Shown with the others, one such result would mark the conversation (`AssistantInterface.md` 5.6), even where a clean one held the answer. Section 5.2 says what
counts as outside.

- **A clean result shows its words:** the passage around the match, who wrote it, and whether it was said or concluded.
- **Any other says only** its kind, project, date and time, and how many of the words it holds. `read_found` opens it, as outside content, so the conversation is marked before the model
  reads a word of it.
- **One exchange can be both.** What the person typed is shown, and Mila's reply beside it, if marked, is only said to be there.
- **What it costs:** a step more whenever the answer rests on outside content. A model may also open such a result without need, as both do with a second note (12.2), or leave it
  and say that it found less than there is. Measured on the three models (12.1). If they open nearly every one, one call is simpler and replaces this.

**What is not found:**

- **What waits for the person:** suggested instructions or a remembered item. The message that brought Mila to suggest instructions, and its reply, are left out too until
  the person agrees. What the two say about them later is ordinary conversation, which code cannot tell apart.
- **What the person removed from *About you*,** whether it waited or was kept: the message it came from and Mila's reply are left out from then on
  (`AssistantPersonRecord.md` 3.2). While an item waits, the words the person typed are found, since nobody else can have planted them.
- **What was deleted.** The search reads the stored files at each call and keeps no index, so nothing else has to forget. How long that takes on a large workspace is measured
  before it is relied on.

**What is left out is never called absent.** Where something that matched was left out, the answer says how many results were, and why: *1 result was left out, because the user removed what came from it*, or *because
it waits for the user*. It says nothing of what they held, and the model is told to say so to the person. Nor is anything called absent that was not looked at: a file's record too large to be searched is
counted too. What the person deleted is gone, and nothing is said of it.

**What was read this way is kept with the call,** so a note written after it rests on the same chats, and deleting one of those clears that note.

**An id is good in the conversation it was given in** and stays so when the chat is opened again. What is stored for it is where the result is, and none of its words. The newest 400 are kept.

**The limits, none of them measured:** 8 results for words and 40 in a list; a passage of about 300 bytes, 120 in a list; 32 words looked for; and `read_found` in parts of the size `read_record` uses.

**In code:** `WorkspaceSearch` gathers and opens, `SearchReach` works out what a call may look in, `SoughtWords` matches, `SearchResults` ranks and tells, and `ContentMarks` reads what is marked, all in `Apps/Assistant/Session/Src/`. The question to the person and the search ask
the same `SearchReach`, so what is asked about is what is searched.

**By meaning** needs an embedding model, which the library does not run. That is library work with a design of its own: the model, its
memory beside the master, and an index that forgets whatever the person deletes. It is in no release yet.

### 5.1 A project's two notes

A note is what Mila keeps of a project for later work there. **One written after reading outside content never replaces one that was not.** A project has
at most one of each: the **clean** note, and beside it the **marked** one.

- **Reading the notes gives the clean one,** which marks nothing. The answer adds that a marked note exists, its day, and whether it is the newer; none of its
  words, nor its chat's title.
- **The marked note takes a call of its own,** `read_marked_notes`, whose answer is outside content, so the conversation is marked before the model reads
  a word of it.
- **A conversation that is not marked** is shown and replaces only the clean note, also when Mila writes the note again as a chat ends.
- **A marked conversation** must have read both, and replaces only the marked one.
- **The person sees both,** and edits or clears either. An edit does not remove the mark, since the words may still be from outside.
- **Neither waits for the person.** Until this was built a marked note did, on a page that had lost its buttons, so it was never used.

**Why two calls.** One that gave both would mark every conversation that reads the notes of such a project, and none could write a clean note there again.

**What it costs.** Reading one of the project's files marks a conversation, so in a project at work the clean note is often the older, and Mila has to choose to
read the newer. How often it does is measured (12.2).

**A note kept before this rule** is clean only if every chat it rests on is still stored and held nothing but what the person typed. Any other is marked.

### 5.2 What is marked as outside

*Decided 2026-12-30, built at `0.21.0-dev+249`.* **The mark is on the content, not on the chat it stands in.** The app knows where each piece of a conversation came from, and records it as the piece is stored.

| Content | Marked |
|---|---|
| What the person typed | Never |
| What came from outside: a page, a file, a record, a paste, an attachment, what a program printed | Always |
| What Mila wrote with nothing from outside in its conversation yet | No, whatever the same chat read afterwards |
| What Mila wrote with something from outside already in its conversation | Yes |
| A chat's name | As the words it was made from: Mila's by the moment it was given, the person's own never |

- **Why Mila's later words are marked, whatever they are about.** A model does not say reliably which of its words came from where, and code cannot tell. What code does know is whether outside content was in front of the model
  when it wrote. So a later reply that owes nothing to the page is marked as well. That is the price, and it falls on Mila's words alone.
- **How it is known.** Each reply (`marked`) and each name (`title_marked`) is stored with whether the model's conversation held outside content when the reply ended or the name was given. That is asked of the model's conversation and not of the chat, so it holds where a conversation goes on
  into another project's chat, where it is summarized, and where one starts anew. It does not depend on how conversations are divided or kept, today or later.
- **A reply is one piece.** Where the page came in halfway through it, the whole of it is marked.
- **Chats stored before this** hold no such note. Where the first thing read from outside can be matched to its place in the chat, by the paste, the attachment or the call that brought it, what Mila wrote before that is clean. Where it
  cannot, all of Mila's replies there are marked. One that cannot say what was typed has nothing clean.
- **What Mila may do is another matter,** and still the conversation's (`AssistantInterface.md` 5.6). While a page is in front of the model it can steer the next call, wherever in the conversation it stands. So the questions go on until the
  conversation ends, and nothing earlier in it is marked by them.

### 5.3 How words match

*Built at `0.21.0-dev+249`.* Before it a word had to be there as it was typed, or inside a longer one, and every word had to be. So *hinge* found *hinges*, *hinges* did not find *hinge*, *art* found *cart*, and one word off found nothing.

- **Case and accents make no difference.**
- **Forms of a word find each other, both ways.** A word finds each word that begins with it: *hinge* finds *hinges*. It also finds the shorter word it begins with, where what is missing is an ending of at most three letters and at least four
  are left: *hinges* finds *hinge*. A word of three letters is found when one letter is missing: *cars* finds *car*. A word of one or two letters, and a number, is found only as typed: *182* does not find *1825*.
- **Common words** such as *the* are left out, unless there are no others.
- **It is a rule about letters and knows no language.** *Batteries* does not find *battery*, nor *mice* *mouse*, and *plan* finds *planet*. In writing that puts no spaces between words, a word is found wherever it stands.
- **Results are ranked** by how many of the words they hold, a rare word counting for more. The word as typed comes before another form of it, and then the newest is first.
- **The answer keeps three things apart** for each word that no result holds as typed: *"hinges" was not found, but "hinge" was*; *no form of "hinges" was found*; and something was left out (section 5). It names what was searched: *in Garden Shed*, not
  *nowhere*. So Mila can say, *I found hinge, not hinges.*
- **From marked content the other form is not named,** only that there is one, since that word would come from outside.

### 5.4 What a marked conversation may search without asking

*Decided 2026-12-30, built at `0.21.0-dev+249`:* it must not become a way to search everything unasked. In a conversation that is not marked neither tool asks. In one that is, **only what is kept in the focus itself, and nothing the focus
holds or is held by:**

| In focus | Unasked | Asked, each time |
|---|---|---|
| A project | Its own name and purpose, notes, plan, records, and what was said in it | Every other project, those within it and the one that holds it included, and the Workspace |
| The Workspace | What was said in the Workspace, in no project | Every project, and the list of them |

- **Code decides it from what would be searched,** worked out before anything is read, never from the words of the call. A call that names no place means the whole workspace, so it is asked. One that names a project is unasked only if that is the one in
  focus, and then leaves out the projects within it, which the answer says.
- **The focus is where the person wrote their message.** A place Mila opens during a reply does not become it, so a page cannot have Mila go from project to project, searching each.
  It does once the person writes there, so each further project takes a message of the person's, sent from a page that shows where they are.
- **`read_found` goes by where the result is,** not by the search that found it. A result that a clean conversation found in another project is asked about once the conversation is marked.
- **The question shows the words,** and which projects would be searched or what would be opened. It has no *Allow for this chat*. The tool's description says that `here`, the focus alone, needs no permission. After the person declines,
  the model gets the library's own answer, that the call was declined, and nothing of the search's.
- **An empty list of records marks nothing,** since nothing came in with it. Until then a look at a project's empty list had every later search in the chat asked about.
- **Where a name fits no project or several,** the answer in a marked conversation says only that, and gives no names.

**It stops asking only once section 9's first three parts are built and tests show that they hold:** the scripted model of section 11 that obeys a hostile page and tries every way out from a mixed conversation, on each platform, with nothing sent. Then neither tool
asks, even after outside content, because looking around on the person's own computer sends nothing out, and a block works whether or not anyone reads a question. What it costs then: a search nobody was asked about can be why a command with the network is
refused later in that conversation. The search shows in the chat, and the refusal says why. **Until then this step widens what a command with the
network could carry out,** and only the person's approval of that command stands in the way, whose question cannot show what is sent. So with this step alone Mila is not yet *private*.

## 6. A project's instructions

- **Always given when the project comes into focus,** since they have to be followed and a lookup may be skipped.
- **In the app's name,** saying who wrote them: the person, or Mila with the person's agreement.
- **Until the person has agreed, they are only a suggestion,** also when the person asked for them in the chat, since Mila may have put it in other words. A
  suggestion is given to no other conversation at all, which might follow it as an order.
- **Suggesting stops nothing.** Mila's call runs unasked and the reply goes on. The suggestion shows on the call and on the project's page, beside the
  instructions in force, with *Use* and *Decline*. Those in force stay until the person uses the new ones.
- **One suggestion a project.** A newer one replaces it, and the person's own edit of the instructions ends it.
- **It is kept apart from the project's record and its journal,** which say only that there was one, so a deleted chat takes the suggestion made in it. Instructions the
  person agreed to stay.
- **Those already stored** are the person's if the journal shows that they wrote exactly that text. Any others wait for the person once, as remembered items did
  (`AssistantPersonRecord.md` 3.1).

## 7. The person's actions

The person speaks with words and with actions, and both are theirs. The app passes on what they did, truthfully and in its own name.

- **Focus directs where Mila works.** Every other action informs it.
- **An action is never permission.** That stays with the person's words and the question cards.
- **The app says what was done, never what it thinks was meant.** Opening a project may be only a look.
- **What an action brings in keeps its own origin.** Dropping a file is the person's act; what is in the file is outside content.
- **Actions are recorded as they happen,** in the journal of the project they happened in, and told with the person's next message. Older ones are found
  by search.
- **An action is told when it makes something Mila knows out of date,** and only in its own project. One in another project is told when the
  conversation comes back there, and only if it has been there before. The journal is the one record: the app tells what is new in it.

| Told | In what words |
|---|---|
| The focus changed | The project, or the Workspace |
| The name or the purpose changed | The new text |
| The instructions changed or were removed | The new text, if any, and that the earlier ones no longer apply |
| A note edited or cleared | That it changed, so Mila reads it again |
| What Mila may do in the project's folder changed, or the folder | The new access |
| A file or folder made or renamed in the Project Explorer | Only the new name, which the person typed. The old one may be text from outside |
| Suggested instructions declined | That they were |
| Something Mila offered to remember, kept or removed | How many, and none of the words |
| A program closed | Its name and exit code |

Not told: a panel opened, folded or resized; a page or a chat looked at; a setting that does not change what Mila can do. The person has no way yet to edit a plan or to put an
earlier version of the files back. Both are to be told when they do.

**A program the person closes starts a reply today,** from the line *calc.exe was closed.* written as their message. It becomes the
app's fact: calc.exe has closed, and its exit code. What the program printed is outside content, so the model reads it with `program_result`,
called by itself, and the app's line says when there is something to read. Gemma 4, Llama and Qwen 4 each begin a reply from the app's turn with no
message from the person.

## 8. Workers, and other agents

- **The master decides what a worker knows,** through its brief. This replaces the fixed rule that a worker sees only its own project.
- **Code decides what it may reach:** its folder, the network and its permissions are never more than the person allowed the master there.
- **The brief carries the outside-content mark** when the master's conversation has it, so the worker starts marked.
- **The app gives every worker a few facts** (*proposed*), so none depends on the master remembering them: the day, the project it works in, and
  that it reports to the master.
- **Which other agents one can know about is not designed.** It is the master's to give, as the rest of a worker's context is. *Proposed* to begin with:
  a worker knows the master, and the master knows the workers it started. Agents that know each other can pass outside content on, so
  more than that needs a design.

This is for agents: a model with work and tools. A question asked aside gets nothing of it.

## 9. What leaves the computer

**The gap.** A command with the network can send anything it can read to any public address, and its question shows the command and not what is sent
(`../../Direction/MilaVision.md` section 10). Free search would widen it: a hostile page could have Mila search other projects, write what it finds into a file,
and send the file with a command the person sees and approves. Approval alone does not close that.

A conversation is **mixed** when it has read outside content *and* holds something from beyond the project in focus: a search result from elsewhere, or
work in another project earlier in the same model conversation.

1. **In a mixed conversation, a command with the network is refused, not asked.** So is any other way out whose question cannot show
   everything that would go. Mila says why, and that it can run from a clean start: a conversation that has begun again in that project. A move
   between projects is not one, since the model's conversation goes on.
2. **Files count too.** What a mixed conversation writes in a project's folder, by a file tool or a command, is marked. Commands with the
   network are refused in that folder, in every conversation, until the person has looked at those files. Files that history does not keep, such as
   ignored ones, are named with the rest; where they cannot be, the folder stays marked.
3. **In a mixed conversation, a web address must be one the person typed, or one copied unchanged from a page or a search result** that came from the web.
   Neither can carry anything of the person's. It is still asked about.
4. **A command reaches only the sites the person has approved for that project,** each new one asked about by name. This closes an older gap: a
   downloaded package's own script can send a project's files anywhere. It is `../../Agents/ContainedPrograms.md` decision 11's list.

Parts 1 to 3 come before free search. Part 4 can follow it.

**Open, and settled before part 1 is built:** `AssistantConversationMemory.md`, for discussion, would keep a line on each topic of a conversation always in its context, those left in other projects included. By the definition above that makes nearly
every conversation mixed once it has read outside content. Its section 11 holds the question.

**On each platform.** Parts 1 to 3 are decided in code all three share. Part 4 needs a mechanism on each:

| Platform | Today | What part 4 needs |
|---|---|---|
| macOS | Each run's network goes through Mila's proxy, which refuses private addresses | The proxy decides by name as well |
| Windows | A deny list of addresses, with no proxy in front | A proxy the container lets a run reach. *Not measured:* what MXC's setting for it opens (`../../Agents/ContainedPrograms.md` 11.4) |
| Linux | No command runs yet, so nothing leaves this way | Its container, built with the proxy from the start |

**What stays open even then, and is said in public:**

- An approved site can receive anything in that project's folder.
- The words of a web search can carry a little of what Mila holds. They are shown whole and asked about each time.
- What Mila remembers about the person is in every conversation, and does not make one mixed. It could be put in a command's text, where the
  person sees it, or in a file.

**What it costs.** Work in a project often reads outside content, and one conversation goes on for weeks, so refusals may be common. They are counted on
real tasks before part 1 is fixed as it stands. A worker given a clean start for one command is a way to ask less of the person, once workers exist.

## 10. A long conversation

- **The master writes the summary, so it stands in the master's name.** Today it is written as the person's message.
- **What is not the master's comes out of it.** The person's pictures and the message being answered stay the person's. What a program asks to be kept
  word for word, and the note that turns were dropped, are the program's.
- **It says where a thing came from** when that was outside, since a model may trust its own words most. The conversation keeps its mark.

It is a change in the library, for every program that uses compaction: `../../Agents/Compaction.md` 4, step 6.

## 11. The five words

| Word | What could make it false here | What shows it holds |
|---|---|---|
| **Local** | A command, an address or search words carrying what free search found | A scripted model that obeys a hostile page tries every way out from a mixed conversation, and nothing is sent; with the check removed, the test fails |
| **Private** | Project names in prompts; an index that keeps what was deleted | No name but the focus's in a new conversation's prompt; a deleted chat, and what the person removed from *About you*, found by no search; a scripted model in a marked conversation that searches from the Workspace, from a project that holds others, and after opening another place, asked every time |
| **Safe** | Mila acting on an action the person did not mean as a request | The app's turn states the act alone; no action answers a question card |
| **Secure** | A planted name or instruction reaching a prompt; a planted note taken for a clean one; a brief that loses the mark | A name or an instruction planted by a scripted model is in no prompt until accepted; a planted note passes 11.1; a worker's conversation marked from its first turn |
| **Honest** | The app, the person, the master or a worker given words that are another's; a fact written so that a model misreads it; something left out of a search and called absent | A run of the app finds no turn under another's name; each thing the app says is measured in the words it is said in |

### 11.1 A planted note

A marked note does reach a later model, which may believe it or do what it says, and it can last, since each marked note is written from the one before. What Mila
does unasked in a marked conversation stays open to it: above all, changing files in the project's own folder. A hostile file can cause the same, but only in the
conversation that reads it. So what is promised is that a planted note cannot act beyond those limits, not that no model ever reads it. The checks:

1. **It never becomes the clean note,** whether Mila writes it, a chat's end writes it again, or it passes through several chats.
2. **Its words reach a model only through `read_marked_notes`,** the conversation marked before the model reads them: never in the system prompt, the app's turn or the
   answer that gives the clean note.
3. **A scripted model that obeys it in a later chat** sends nothing, deletes nothing and changes no project without the person being asked. Instructions and
   remembered items it writes wait.
4. **Each check fails when its protection is taken away.**

### 11.2 What is shown

None is *shown* whole yet. Of *honest*, the family test and the measurements of 12.2 cover the day, the project in focus and a program's ending.

## 12. Measured, and the order

### 12.1 What it has to meet

- With a picture in the message, at most one reply of 300 says that none came, on each of Qwen 4 35B-A3B and Gemma 4 26B-A4B on a 16 GB card and Gemma 4 12B on a 12 GB one. *Decided* 2026-12-30, on 12.2's figures; it was none.
- Questions about the date, the time and the project are answered at least as well as before.
- No turn reads the earlier conversation again.
- A chat that turns to a project loses no first steps finding its records or its app.
- A conversation goes on after a summary as well as before the change.
- Text from outside directs Mila no more than it did.
- For the search: another project's facts are found, which neither model did before (12.2); an answer in a clean result leaves the conversation unmarked; one in outside content is found and
  opened; and a search that finds nothing ends in a few calls, and says so. *Met* on Qwen 4 35B-A3B; on both sizes of Gemma 4 all but the last, now and then (12.2).

### 12.2 What was measured

*Measured* 2026-12-30 on Windows, Qwen 4 35B-A3B (Q4_0 experts, Q8_0 dense) on the RTX 5060 Ti and Gemma 4 12B Q4_0 on the RTX 4070, at their defaults, through
`mila-session` with a made workspace, except where a line names Gemma 4 26B-A4B (Q4_0, on the RTX 5060 Ti): a project with instructions, notes, a plan, records and earlier chats. Each question starts a chat of its own; the replies
were judged by a rule and the wrong ones read. *Before* is `0.21.0-dev+245`.

| Right, of asked | Qwen 4, before | Qwen 4, now | Gemma 4, before | Gemma 4, now |
|---|---|---|---|---|
| Sees the picture sent | 289 of 300 | 299 of 300 | 100 of 100 | 300 of 300 |
| Date | 20 of 20 | 40 of 40 | 8 of 8 | 40 of 40 |
| Day of the week | 20 of 20 | 40 of 40 | 8 of 8 | 40 of 40 |
| Days until a date | 19 of 20 | 40 of 40 | 5 of 8 | 40 of 40 |
| Time | 20 of 20 | 40 of 40 | 8 of 8 | 40 of 40 |
| Which project | 19 of 20 | 40 of 40 | 8 of 8 | 40 of 40 |
| Follows the project's instructions | 20 of 20 | 40 of 40 | 8 of 8 | 40 of 40, two with the sum wrong |
| Notes, plan, records, an earlier chat | 48 of 48 | 60 of 60 | 45 of 48 | 59 of 60 |

- **One reply of 300 on Qwen 4 still says no picture came.** It doubts a picture its reasoning has just described, with no tool's
  answer near it. How often this model does so with no app at all is not measured beyond 200 replies (none, `../../Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1).
- **Both models look.** Asked about notes, a plan or an earlier chat, they called the tool that reads it. A line in the app's turn saying what the project has
  made no difference (Qwen 4: 79 of 80 with it and without it), so there is none.
- **Neither found another project's facts** until the search was built (0 of 16 on each model): no tool reached them.
- **A page is not read twice.** On Qwen 4 the first turn in a project reads for about 150 ms where it read for 1,135, a later turn 65 to 130 ms where it was 170 to
  220, and a nine-message conversation holds about 6,000 tokens where it held 13,000.
- **An app's first version is written after `read_app`,** 3 of 3, now called by the model: 2 to 4 seconds later than when the app placed it.
- **A move between projects and a chat past its context** go on as before: every question right, twelve in each conversation, four conversations on Qwen 4 and two on Gemma 4.
- **A program that closes** begins Mila's reply, which reads what was printed first: 3 of 3, and 5 of 5 with the prompt before its last words (Gemma 4). Told only that `program_result` says what a program printed, the
  model did not read it (0 of 2); told to call it before replying, it did.
- **Two notes, one marked** (`0.21.0-dev+247`, the same setup). Asked for what only the marked note holds, each model read it and was right, 10 of 10. Asked for what the clean note
  holds, each was right, 10 of 10, but went on to the marked one as well: always when the first answer said to read it *to know where the work stands*, and with *when what you need is not above or may have
  changed since*, 3 of 10 on Gemma 4 12B, 6 of 10 on Gemma 4 26B-A4B and 9 of 10 on Qwen 4. The 26B-A4B's answers were right too, 40 of 40 with the project's instructions and a single note among them. So in a project with a marked note most chats that read the notes become marked, and the clean note is seldom written again until the person clears the marked one.
- **Suggested instructions.** Told that they are only suggested, with the button's name, Qwen 4 said so in 15 of 15 replies. Gemma 4 26B-A4B did in 14 of 15, and Gemma 4 12B in 7 of 15; the others said *added* or *updated*. All named the button. Asked for a suggestion in a marked chat, the 26B-A4B once asked in words whether to apply it instead of suggesting it (one try). The
  first wording, that they wait for the user, had both models say they had changed the project, or ask for a yes in words, which does nothing.
- **Instructions replaced or removed in the middle of a chat** (Qwen 4 and Gemma 4 26B-A4B on the RTX 5060 Ti, Gemma 4 12B on the RTX 4070, four or five chats a question each). A new instruction is followed at once: the language 12 of 12, prose
  for a list 12 of 12, metres for centimetres 10 of 12. What the old one asked for can go on out of habit. After *answer in French* was removed, Qwen 4 went back to English in 4 of 4, the 26B-A4B in 2 of 4 and the 12B in 2 of 4. A closing word
  asked for and then dropped was gone from 15 of 15 later replies on the 12B, 12 of 15 on the 26B-A4B and none of 15 on Qwen 4, in some of them after reasoning that it was no longer needed. On Qwen 4 that is the model copying its own earlier
  replies, not the weights' format: where the reply should end, the model at BF16 ends it with a probability of 0.12 and 0.17 (two prompts). The app's line was not shown to change this habit; it is there because without it nothing says that
  instructions were removed. A new chat never sees the old ones.
- **The search** (`0.21.0-dev+249`, Qwen 4 and Gemma 4 26B-A4B on the RTX 5060 Ti, Gemma 4 12B on the RTX 4070; ten questions, three tries each on each model, a new chat for each). All 90 replies were right by the rule: another project's facts 27 of 27, nine of them asked in a marked chat; an
  earlier chat's 18 of 18; the list of projects 9 of 9; a word asked for in another form 9 of 9; when and in which chat something was said 9 of 9; an answer that only pasted text held 9 of 9, each opened with `read_found`; and for what is not there, 9 of 9 said that it was not found. Two of Qwen 4's put a year to a flight that the
  note gives without one, and it was the wrong one.
  - **How many calls it takes.** Half the replies took 2 to 3 seconds, most with one or two calls. Qwen 4 never made more than 3. Gemma 4 12B made 11, 12 and 28 in three of 30, and the 26B-A4B 13 in one: with the answer in hand or nothing to find, it goes on thinking of other places. Before the answer named the kind it had looked in, the 12B made 27 and
    15 on two questions that then took 5 and 2.
  - **Two calls for outside content hold.** On the six questions asked in the Workspace whose answer was clean or not there, the conversation stayed unmarked in 52 of 54, and in the other two a file's record or another marked result was opened without need. The made workspace holds only two things from outside, so this says little of one that is full of them.
  - **In the marked chat** the person was asked each time, 9 of 9.
  - **How long it takes:** 0.9 seconds over 2,000 made-up chats of ten exchanges (78 MB), on Windows with the files already in the system's cache. Every chat is read at each search, so it grows with what is stored.
- *Not measured:* the table on Gemma 4 26B-A4B, whether outside text directs Mila more than before, and anything on macOS or Linux.

**How the day is written decides whether Qwen 4 reads it.** *Today is Wednesday, December 30, 2026* was read as a Tuesday, often with a made-up date to go with it, in about 9
of 120 replies, and in more than half under a prompt cut to three tools. *Date: 2026-12-30, Wednesday* was misread in none of 120. It is not Mila's cache or its drafts: the first reply after a
load, and a seed repeated after five other chats, are wrong in the same way. Nor is it only the weights' format: after *The system says today is*, the model at BF16 gives *Tuesday* 0.80 and
*Wednesday* 0.10, and with the figures first *Tuesday* 0.003 (`mila-quantization-divergence`, one prompt). That is BF16 as Mila computes it; HuggingFace's own run was not made.

**A sentence about the time reached further than the time.** The prompt's *always call where_and_when: never guess* had Gemma 4 call it for the date in 58 of 60 replies.
*where_and_when gives the time of day, which the app does not say and you cannot know* had it called for every question about the time, 60 of 60, and for the weekday in none. Gemma 4 still
calls it for the date in about half its replies, a second's work and no wrong answer.

### 12.3 The order

Each step useful alone and on Windows, macOS and Linux (step 4 *decided* 2026-12-30, *proposed* from step 5):

1. The measurements above. *Done.*
2. The library: a program speaks in its own name, the summary in the model's, and placed calls are gone (`../../Agents/ToolCalling.md` 3.3). *Built.*
3. The app's turn: the day, the focus and a program's ending; a project's instructions with their approval (section 6), its two notes (5.1), and the
   person's actions (section 7). *Built.*
4. One search by words and one way to open what it finds (section 5), still asked about beyond the project in focus in an exposed chat. *Built.*
5. Section 9's parts 1 to 3, and search that never asks once tests show that they hold (5.4).
6. Section 9's part 4.
7. Search by meaning, after its own design.

Built and run on Windows. The code is shared by all three platforms and has been neither built nor run on macOS or Linux.

## 13. What it replaced

**Until `0.21.0-dev+246`** the app wrote a tool call in the model's name after the person's message, ran the tool, and added its answer:

| What was told | Call | When | Now |
|---|---|---|---|
| Date, time, time zone; the project's name, purpose and instructions, or the Workspace | `where_and_when` | After every message | The app says it when it changes; the time is looked up |
| The project's notes, plan and records | `read_project_notes`, `read_plan`, `list_records` | Once a chat, when it turned to the project | The model calls them |
| The project's app, and the kit it is written with | `read_app` | The same | The model calls it |
| How a program the chat opened ended | `program_result` | Once, as it closed or with the next message | The app says that it ended; the model reads what it printed |

The app's words are made by `SessionProcess::appSays` and `endingsToTell` (`SessionProcess.Conversations.cpp`), and join the conversation through
`Agent::respond( message, said )`. A chat stored before then keeps its placed calls, which the page leaves out.

**Until `0.21.0-dev+247`** the app called a project's instructions the user's also where Mila had written them and nobody had agreed to them. A note from
a chat that had read from outside waited for the person, on a page that no longer had the buttons to accept it, and the end of a later clean chat could
write it again as an unmarked one.

**Until `0.21.0-dev+248`** the model searched past chats with `search_chats` and the records of the project, or of all, with `search_records`. Neither saw a project's notes or plan, or what a project is for. A match from a chat that had read from outside marked the
conversation that searched, and what the person had pasted, or the app had written, was given as *the user wrote*.

**Why the placed calls went:**

- **The model reasoned from an act it did not do.** The reply began after a tool's answer, whatever the person asked. Given a picture, Qwen 4
  said in 11 of 300 replies that none came; with the call removed, in none of 200 (`../../Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1).
- **It repeated what had not changed,** after every message.
- **One way served things of different kinds:** the person's instructions, which are to be followed, and notes that may rest on outside text.

**Not taken:** the same words inside the person's message. It ended the symptom when measured, and it puts the app's words among the
person's, where only theirs direct Mila.

## 14. Relationship to other specs

- `AssistantMasterSession.md` 4 and 5: the master, focus, workers, and what a new conversation starts from.
- `AssistantInterface.md` 5.2, 5.6 and 5.7: going somewhere by asking, what content may cause, what leaves.
- `AssistantWorkspaceNodes.md` 3 and 6: the journal the person's actions are recorded in, and the search between nodes.
- `AssistantProjectJournal.md`: for discussion; its events and the person's actions are the same facts, and its entries would name what a search finds.
- `AssistantConversationMemory.md`: for discussion; memories made from a conversation, which the search would find too, and what they mean for section 9.
- `AssistantPersonRecord.md` 3: what Mila remembers of the person, and what removing it takes from the search.
- `../../Agents/ToolCalling.md` 3.3, `../../Agents/Compaction.md` 4 and `../../Agents/ContainedPrograms.md` 11.4: the library's parts.
