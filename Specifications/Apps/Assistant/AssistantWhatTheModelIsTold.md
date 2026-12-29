# What Mila Assistant Tells Its Model

How the app gives the model what the person did not type: the date and time, the project they are in, a project's notes, plan,
records and app, and how a program ended. This note says what is wrong with the way it is done, and what a new design has to settle.

**Status:** analysis, 2026-12-29. The design is open and gets a session of its own; section 5 is a starting point, *proposed*
and not decided. Until then the code follows `AssistantMasterSession.md` 4.1, `AssistantInterface.md` 5.6 and
`../../Agents/ToolCalling.md` 3.3.

## 1. How it is done today

A model has no clock and cannot see which project the person is in. So the app writes a tool call in the model's name after the
person's message, runs the tool, and adds its answer. The model never asked for it. It reads, in order: the person's message; a call it did not
make; the answer; and then it replies.

| What is told | Call | When |
|---|---|---|
| Date, time, time zone; the project's name and purpose, and the person's instructions for it, or that they are in the Workspace | `where_and_when` | After every message |
| The project's notes, when it has current ones | `read_project_notes` | Once a chat, when it turns to the project |
| The project's plan, while work is left in it | `read_plan` | The same |
| The project's records, when it has any | `list_records` | The same |
| The project's app as it is, and the kit it is written with | `read_app` | The same |
| How a program the chat opened ended | `program_result` | Once, as it closes or with the next message |

The code is `SessionProcess::respond` (`SessionProcess.Turn.cpp`), `placedCalls` (`SessionProcess.ProjectData.cpp`) and `whereAndWhen`
(`SessionProcess.Conversations.cpp`), over `Agent::respond( message, placed )` in the library.

## 2. How it came about

- **2026-11-21** (`0.21.0-dev+162`): built to give a new chat its project's notes. A tool's answer was chosen so that the notes are read as
  data, and not as the person's words or the system prompt.
- **2026-12-14** (`0.21.0-dev+195`): used again for the date and the project, after every message. The reason written down is
  that the prompt before the message never changes, so nothing is read again.
- The project's records, plan and app, and a program's result, took the same way.

The reason for notes, that they are data, was never the reason for the date.

## 3. The symptom that showed it

Qwen 4 35B-A3B is given a picture and sometimes says that none came, often after naming in its reasoning what the picture shows. The last thing it
read was a tool's answer, and it looked for the picture there. As built, 11 replies of 300 said so. With the call removed, or with
its words in the message itself, none of 200 did. The vision tower is not at fault. The measurement and its conditions are in
`../../Dnn/Models/Qwen4/Qwen4-MoE.md` 2.1.

## 4. What is wrong

1. **The app speaks as the model.** The conversation holds an act the model did not do, and the model reasons from it.
2. **The person's message is not the last thing read.** The reply begins after a tool's answer, whatever the person asked.
3. **It repeats what has not changed.** A chat has one context, a project or the Workspace (`AssistantMasterSession.md` 4.2), and the date changes once
   a day, yet both are told after every message, and stay in the conversation each time.
4. **One way serves things of different kinds.** Notes may rest on text from outside and must stay data. The person's instructions for a
   project are their own words, to be followed, and they arrive as a tool's answer too.
5. **It is spreading.** `../../Agents/Messages.md` 5.3 considers giving pasted text the same way.

**Moving the date's words into the person's message is not the fix.** It ended the symptom in the measurement, and it leaves points 3 to 5. It
also puts the app's words among the person's, where only what they typed is to direct Mila (`Messages.md` 5).

## 5. Where a design could start

*Proposed, nothing here is measured.* What is told is sorted by what it is:

- **The time:** a tool the model calls itself when it needs it. The risk is a model that guesses instead of calling.
- **The date and the project:** told once, and again only when they change. A line added to the end of a conversation makes nothing earlier
  be read again, so today's reason is kept.
- **In the app's own name:** a system turn inside the conversation. The templates of Qwen 4, Gemma and Llama render one where it stands
  (`rendersLaterSystemTurns`); Qwen 3.8's, deprecated, refuses it. Standing before the person's message, it would leave that message the last thing read. That a
  template renders it does not say that the model was trained to follow it.
- **The project's notes, records, plan and app:** the hard part. They must stay data, so a system turn is not their place. The model can read them itself with
  the tools it has. But the records and the app were placed for a reason: in the household spending run of 2026-12-13 every chat began by
  looking for the project's one file, and the first version of its app was written without the kit and lost a try.

## 6. What the design has to settle

1. Which of these the model has to be told, and which it looks up.
2. When each is told: at every message, at the first, or on a change; and what counts as a change when the model's
   conversation goes on across chats and projects, or over midnight.
3. In whose name each is told, with outside text always data.
4. Whether a message carries the time it was written, for a conversation that goes on for weeks.
5. What compaction keeps of it.
6. Whether an application may still place calls in the model's name at all, `Agent::respond( message, placed )`, and what a
   developer's program is given in its place.

## 7. What it has to meet

- With a picture in the message, no reply of 300 says that none came, on Qwen 4 35B-A3B and on Gemma 4 12B.
- A question about the date, the time or the project is answered as well as today. Today's figure is not measured, so it comes first.
- No turn reads the earlier conversation again.
- A chat that turns to a project loses no first steps finding its records or its app.
- Text from outside, in notes or records, directs Mila no more than it does today.

*Not measured:* whether Gemma 4 12B denies a picture too, whether the calls placed when a chat turns to a project cause the like, and what the repeated lines cost
in context.
