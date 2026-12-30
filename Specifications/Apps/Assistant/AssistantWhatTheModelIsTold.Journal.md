# What Mila Assistant Tells Its Models: Journal

How `AssistantWhatTheModelIsTold.md` came about, in dated entries. It decides nothing; the spec does.

## 2026-11-21 to 2026-12-14: a tool call as an envelope

The first use was a good idea. A new chat needed its project's notes, and notes are data: they may rest on a web page, so they belong neither
among the person's words nor in the system prompt. A tool's answer is already read as data, so the app wrote a call in the model's name and let
the answer carry them (`0.21.0-dev+162`). Three weeks later the date and the project took the same way, after every message, because nothing before
the message then changed and nothing was read again (`+195`). The project's records, plan and app followed, and how a program ended. The reason
that held for notes had never been the reason for the date.

## 2026-12-29: the picture that did not come

Qwen 4 35B-A3B had just learned to see. Given a picture, it sometimes answered that none had come, after naming in its reasoning what
the picture showed. The vision tower was suspected and was not at fault. The last thing the model had read was a tool's answer, and it went looking
for the picture there. Eleven replies of 300 said so; with the call removed, none of 200. Moving the same words into the person's message ended the
symptom as well, and was turned down: it hid one consequence and left the app speaking as someone else.

## 2026-12-30: from what to tell to who is speaking

Reading the code for the design turned up the other half. The app also wrote as the person: a line when a program closed, and the summary of
a long conversation. So the question became whose voice each thing is in, and most of the rest followed from that.

The first sketch of what a master should start with was a list, the projects and how they hold each other. It was the wrong idea. It would have
put the person's project names in every prompt, had the conversation read again at each change, and given a planted name the most trusted place there
is. What the master needs is the concept of its world, and a way to look. That moved the weight onto search, by words and later by meaning, and
onto the open question of whether a model looks when it should.

Seeing the person as one of the intelligences at work settled the rest of the app's part. Choosing a project, editing a plan or closing a
program is the person telling Mila something, and the app's only task is to pass it on truthfully.

Free search then ran into an old gap. The argument for it was that looking around sends nothing out and that everything leaving is checked. The second
half was not true: a command with the network can send anything, and its question cannot show what. Free search therefore waits until a
conversation that has read outside content and looked beyond its project can no longer run one.
