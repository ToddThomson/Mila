# Qwen 4 MoE: Journal

How `Qwen4-MoE.md` was designed and built, in dated entries. It decides nothing; the spec does.

## 2026-12-29: the second tower

Two models in Mila see through a tower, and this was the second to be built. It went quickly because the first had been built the day before. The attention was already shared:
the two towers have the same width, the same heads, even the same 27 layers, and differ in how a patch's place turns its queries and keys. So the first thing measured was
that shared piece in this model's own layout, at the size of a full screen, before a line of the tower was written.

What was missing was small and in unexpected places. The tower uses GELU in two forms, the tanh approximation in its layers and the exact one at its very end, and Mila had only the
first. The configuration had long offered a choice between them. Nothing read it, so asking for the exact form quietly gave the other. The choice is gone, and the exact form is now a function of its own. Metal has
no error function to compute it with, so a short polynomial was fitted for it, good to three parts in a million where its input is of ordinary size.

A still picture is, to this model, a film of two identical frames. The obvious economy is to add the two halves of the first projection together and keep one. But the weights are stored in BF16, and a sum would have
to be rounded back into it, a small error made once and carried by every picture. Both halves are kept. It costs 1.8 MB of 893, and a video, if it comes, needs them anyway.

The first comparison with HuggingFace passed on one card and failed on the other, by a hair, on one small image. The bar had been taken from the first tower's test: no more than a quarter further from the exact answer than HuggingFace's own run in the same
precision. Raising the bar would have been easy. Measuring it was better. On sixteen small images, HuggingFace's own error ranged from 2.2% to 5.1%, and on that one image it moved from 2.7% to 3.4% by choosing another of its own attention paths. Half
the error of an image sits in a few of its tokens. One image is a roll of the dice, so the test now adds up nineteen, and over those Mila is as close as HuggingFace on both cards.

The surprise was the time. A full screen took 1.8 seconds where arithmetic had said 1.1, and the profile named a kernel nobody had looked at: the one that adds a bias after a matrix product. It had been written for a few rows at a
time, and used one thread for each column. Here it had 14,400 rows, and took longer than attention. The models Mila was built around have no biases, so nothing had ever asked it to be fast.

Giving every number its own thread was a few lines, and changed none of them: the comparison with HuggingFace came out the same to the last printed digit. The screen now takes 1.14 seconds, as the arithmetic had said, and 0.97 on the other card.

## 2026-12-29, later: a place that is not a row

In every model Mila ran before this one, a token's position was its row in the cache. A picture breaks that. Its tokens share one moment in time and differ by row and column, and the text after it carries on from the largest number used, so a
picture of 600 tokens moves the conversation on by 30. From then on every token's position and its row disagree, by an amount that belongs to the conversation.

The easy way would have been to hand each decode step its position. But a decode step here is recorded once and played back for every token, so nothing that changes may be handed to it. The positions went where the step could find them by itself: one small table on the
card, written when a prompt is read and when a conversation comes back. A model without pictures has no table, and its kernels read the row as they always did.

The first comparison with pictures failed on some prompts and not on others, and passed whenever the network was new. That pointed at the picture the tower remembers from one prompt to the next, which was wrong. The same prompt as plain text failed too. A layer that
keeps the last nine inputs did not empty them for a new prompt, and a first chunk shorter than nine left some of the old ones in place. No conversation had ever begun with so few tokens at a time. The tests do, because small pieces are where such things show.

One row stayed out by 0.13 after that explained the rest. The sparse attention keeps the best blocks of keys, and at that row the second and third were 0.014 apart. HuggingFace, made to take the third, gave Mila's numbers. So neither was wrong, and the test's pictures were drawn again until no choice was that close.

Then the real model was shown a drawing of a harbour. It named the sailing boat, the sunset and the lighthouse on the right. Shown the drawing mirrored, it said left.

## 2026-12-29, last: from the model to a conversation

The model could see, but only a test could show it anything, with the prompt put together by hand. What was left was the ordinary path: a message with a picture in it, turned into the words the model was trained on.

The publisher's own template settled the form, once it was found; it is kept with one of the model's other repositories. Mila's prompts were compared with what that template writes, for a picture alone, one between words, and one that a tool brought. The
first picture drawn for the tests was wrong in a useful way. At 320 x 192 it should have been 60 tokens, and was more, because the model enlarges anything under 65,536 pixels.

How many tokens a picture takes has to be known in two places, by the prompt that leaves room for them and by the tower that makes them, and the two must never disagree. So neither decides. The plan states the largest picture it reads, and both ask it.

Then Mila Assistant was given the harbour. It described the boat, the half-set sun and the lighthouse on its dark cliff. In another chat it was given a pasted letter asking for a name to be stored, and it answered that this was no request of the person's.

One picture went badly: a strip 2,010 pixels long and 8 high. The model refuses anything so thin, and nobody had asked it before the message was sent.

## 2026-12-29, after that: it had seen the picture

Now and then the model said that no picture had come. Its own reasoning, a line above, named the sunset, the yacht and the lighthouse.

The first explanation was the easy one: Mila's prompt never says that it can see. A sentence saying so nearly ended the denials. But taking other things away one at a time ended them as well, and only one of those changes mattered. After each message Mila Assistant places a small call that
gives the date and the place, so the model begins its answer after a tool's result. It looked for the picture there. With the call gone, or with the same words written in the message itself, 400 replies held no denial, where 300 as shipped held 11.
The sentence would have hidden that.

The same day's checks had been passing because they asked whether a reply came and not what it said.

## 2026-12-29, the evening: five loads in a row

Loading the 35B once always worked. Loading it five times in one program, on the 5060 Ti, did not: the fifth stopped with *out of memory* on a card that had just held more. After that the card answered nothing else until the program ended.

It looked like memory not returned in time, and it was not: every byte was back before the next load began. The totals were never over either. What Windows' own log showed was smaller than anyone was looking for, a piece of page table 4 KiB long with nowhere to go, and Windows tidying the card for seven thousandths of a second to make room. The load never came back from it.

Playing Mila's allocations back with none of Mila in the program failed the same way in nineteen seconds, which turned a twenty-minute wait into something that could be asked questions. Large blocks passed. Small ones failed. Mila had had the answer since October, one allocation for each layer's weights, decided for Qwen 3.8 to save memory. Qwen 4's layers were written two months later and nobody told them.

## 2026-12-30: two tenants in one room

The tower worked, and it cost the model sixteen experts a layer. Its 893 MB sat on the card all day for the sake of the second in which somebody shows it a picture.

The plan had been on paper for two days. The decoder has a workspace, 728 MB at its largest chunk, and it is idle at the moment a picture arrives, because the picture has to be read before the prompt can be. So the tower may compute there, and its
weights may wait in ordinary memory and come in two layers at a time, one arriving while the other works.

Two things on that paper were wrong, and both only showed when somebody added up the parts. The figure of 61 MB for the weights was two layers. But the last part of the tower, the one that joins four patches into a token, is as large as two layers by itself. It now lies
over both slots when the last layer is done with them. And the tower's answer could not stay where the tower wrote it, since the decoder moves back in at once and a picture may run over from one chunk into the next. It is copied out to ordinary memory first.

Nothing about how a layer keeps its weights is written down twice. At the load each part goes into its place on the card the way it always has, and what is then found there is copied back. Whatever a layer did to its weights on the way in is in the copy.

The test that matters compares bits. Five pictures, from one token to a full screen, are read with the weights on the card and again with the weights in the computer, twice over, with the shared room filled with rubbish in between. Every bit is the same, on both cards.

What it costs is an honest delay on small pictures. The copy is 893 MB whether the picture is large or small. Behind a full screen's second of computing it disappears. A picture of 280 tokens takes 87 milliseconds in place of 57 on the one card, and 147 in place of 52 on the other, whose link to the computer is
narrower. The first word of a reply still comes sooner than before or about as soon, because the experts that came back save more than the copy takes.

The planner now has the choice, and makes it last of all: the weights go on the card only where nothing else would be smaller for it. That is from about 26 GB free. A last guess of ours fell there too, that a picture costs a plan next to nothing on any card. On one with under 7 GB free, the decoder's workspace is smaller than
the tower's, and the difference is paid.
