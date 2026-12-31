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

## 2026-12-30: the first steps built, and a Wednesday read as a Tuesday

The placed calls came out of the library and the app the same day, and most of what was hoped for followed: no needless calls, half the conversation's length, and a
first turn in a project that starts in a seventh of the time. The feared cost did not appear. Models that were no longer handed the notes and the plan went and read them.

Then Qwen 4 began to get the day wrong. *Today is Wednesday, December 30, 2026* stood in the app's turn, and about one reply in thirteen said Tuesday, sometimes with a
January date invented to fit. It looked like a fault of Mila's. The cache was cleared of it, then drafting, then the sparse attention: under a short prompt, where attention is
dense, it was worse. What settled it was running the weights at BF16 over the same words, and finding *Tuesday* there as well. The model has the weekday in front of it and guesses another. Written with the
figures first, the same fact was read right every time. The lesson is wider than dates: what an app says to a model has to be measured in the words it is said in.

A sentence about the clock taught it again. One telling the model always to look up the time had it look up the date too, which it had just been told. Saying what the tool gives, and why the model cannot
know it, worked where an order did not.

## 2026-12-30: two notes, and words that wait

The next step was meant to be about instructions, and began with a fault in the notes. A note written after reading a page waited for the person, but the buttons to accept it had been taken off the page weeks
before, so it waited for ever. Worse, the end of a later clean chat wrote the project's note again from the one waiting, and kept the result unmarked. The check that was to stop a planted note had become the way in for one.

Asking the person to vouch for a note was the wrong shape: it turns a reader into an inspector. Keeping two notes needs nobody's approval. The clean one is never replaced by the other, and the other can be read only by a chat that is
marked for it first. The promise is smaller than before and true: a planted note may be read, and cannot act beyond what a marked chat may do.

Instructions stayed the opposite case. They are followed, so a person has to agree to them, also when they asked for them, because the words are Mila's.

Then the models had their say. Both announced *I've updated the instructions* over a call that had updated nothing, until the answer named the button to press. And told that another note existed, both went to read it every time, needed or not. A softer
sentence helped one model and hardly the other. In a project that reads many files the clean note will grow old, and that is the open cost of this design.
