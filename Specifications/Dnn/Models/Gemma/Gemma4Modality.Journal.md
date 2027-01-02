# Gemma 4 Modality: Journal

How `Gemma4Modality.md` was designed and built, in dated entries. It decides nothing; the spec does.

## 2026-12-28: images first, video last, audio later

The design was nearly three months old when the work came back to it, so it was read against the code before anything was
built. Most of it held. Media enters a model at prefill alone, so decoding, its replay and the draft model stay as they are,
and a prompt's markers and a person's words have been kept apart since `+231`, so nobody can type a picture into a prompt.

Three things had moved. The embedder's `LayerNorm`, which the design counted as built, exists on CUDA at FP32 and FP16 only,
from GPT-2, and not at all on Metal. The planner can choose a prefill chunk shorter than one picture. And two pieces written
since cut prompts or keep their tokens without knowing of pictures: the prefill that pauses for another conversation, and the
state of a conversation set aside.

Audio then left the release. It had been asked for because the 12B can hear, and its part in the model is one small
projection. But the 12B is the only model that hears, a clip is at most 30 seconds, and what a person wants from sound, to
talk or to have a recording written down, is a feature of its own. Nearly all the work was in the applications. Video
stayed, as the last thing to be done, because two families take it and it builds on pictures.

One question about pictures shaped the rest: a conversation read again after a restart needs the picture, not its name. So
the conversation keeps it, and the message that carries it is designed before any application.

The weights were to be added to the package's one large file, with audio's few megabytes put in early to save a second
download. Reading the loader ended that: it wants a component for every tensor it finds, so a Mila without the embedder
would have refused the model altogether. The drafter already showed the way, a small file beside the large one, and with it
the reason to carry audio early was gone.

## 2026-12-28: the embedder sees what HuggingFace's sees

The first part of the image path went in the same day, and it was mostly parts Mila had. The table of positions turned out to be a
token embedding with 2,240 words, two for each place along a side, so looking up where a patch sits is the lookup every prompt
already does. Only the layer norm was new.

That one had a trap in it. Photographs hold flat patches, a clear sky or a white page, whose values barely vary, and a layer norm
divides by how much they vary. The usual shortcut, a mean of squares less a squared mean, loses exactly that. So the kernel
takes the mean first and measures the spread about it, and a test feeds it a row that is nearly flat.

Held against HuggingFace on patches made for the purpose, Mila came as close to the full-precision answer as HuggingFace's own
run in the same precision, on both cards, at the first try. It has not yet seen a photograph, and the model has not yet been
told that it can see.

## 2026-12-28: the model describes a picture

The pieces met the same day. A picture is now an argument of a reply, beside the prompt it stands in, and the tokens it takes
the place of only say where. The transformer writes the picture's rows over theirs, tells attention how far each row may look,
and goes on as it always did; nothing below it changed, because the mask had been built in October.

Most of the work was in the places that had never heard of a picture. Two of them cut a prompt into chunks, and now share one
rule for where to stop. The memory of what the caches hold compared tokens, and every picture is the same token repeated, so
it now holds the pictures too and compares them pixel by pixel. A hash was the first idea and turned out to be more trouble than
the pixels, which are small and already in memory.

For the check there was no image library in the reference's environment, so it reads a drawing from this repository with its own few
lines, cropped so that nothing is resized. HuggingFace said it was a minimalist illustration of a sailboat at sunset with a
lighthouse on a cliff, and Mila said so too, in the same words. Run with ordinary causal attention over the picture,
HuggingFace's own scores move seventeen times further than rounding moves them, which is how the comparison knows the mask is right.

The one test that failed was the test: it asked for a prompt to be resumed from caches it had itself just filled with text.

## 2026-12-28: the tower was bigger than we thought

The 12B sees through one small projection. The 26B has a tower, 27 layers that do nothing but look, and the design had carried its
size since October: 411 million parameters. Reading the checkpoint's own tensors gave 573 million. The old count had forgotten the gate
in each layer's feed-forward, a third of its weights.

On the 16 GB card that turned a hard fit into none. The tower is larger than the memory the whole conversation has. But a tower works for a
moment, once for each picture, and then waits. So its weights can wait elsewhere, in the computer's memory, and pass through the card a layer at a time,
two slots taking turns. By arithmetic that costs a twentieth of a second for a picture.

It would have been easy to make that the design, because it is what our cards need. On a card with 24 GB it would be a copy made for nothing.
So the planner decides, for each device, and asking it what it would do on cards we do not own was worth doing for its own sake: with no
tower in sight, it showed two places where a little more memory gets a worse plan.

## 2026-12-28: one order

The two bad plans turned out to be one mistake made in two places. The cache was chosen first, by a rule about context. Then the draft model was chosen, by a rule about
what it displaced. Each rule was sensible, and neither could see what the other had given away.

A sweep in steps of 32 MiB, from a 12 GB device to a 48 GB one, failed where it should, and at a third place nobody had noticed: with a little more memory the 26B
lost a quarter of its conversation, to keep a cache format that hardly matters. Now there is one list of what counts, in order, and whole plans are compared by it. More memory can
only add plans to choose from, so it cannot make the choice worse. The two old rules and the special request for a deep context all went away; each had
been a line of the list, written somewhere else.

The list has one line we do not trust yet. It puts a long conversation before a fast one. That wants a measurement, not an opinion.

The list had an old habit in it. Below 65,536 tokens it still preferred a fast reader to a long memory, so with a little less room the 26B fell from 65,536 tokens to about two
thousand, a model that forgets the question while it answers. The sweep had passed over this without a word, because it judged plans by the very list that chose them. Now a
short context is never traded for speed, and none is planned that a conversation could not go on in.

## 2026-12-28: the room was already there

A decoder reads a prompt in chunks, and the memory it does that in sits unused until the next one. A tower runs before the reading starts. So the tower can work in the decoder's own room, and
priced slot by slot, it fits: 142 MB of tower inside 203 MB of workspace, on the card where we had thought the 26B could not have pictures without giving something up.

We built a tower of random numbers with the right shape and ran it both ways. Fed from the computer's memory, a layer at a time, it was 3 ms slower than one that lived on the card, in 83. On the
other card, behind a slower link, it was 92 ms slower. Then we filled the decoder's room with NaN between two turns of a real conversation, to see if anybody missed what was there. Nobody did.

The plan had been to load a model for text and load it again when a picture arrived. Timed, that is a wait of twenty to forty seconds in a long conversation, and a minute and a half with Qwen 4 on the smaller card, nearly all of it spent reading what had
already been read. A tower read from the drive on its own takes about half a second.

## 2026-12-28: a picture is not an extra

From those numbers we had drawn a rule: no tower ever lives on a card, and it is read when the first picture comes. It was wrong, for the reason the design had already given once that day. Two cards had been
measured, and the rule was for every card. With room to spare the tower belongs on the device, and saying where is the planner's work.

The larger mistake was underneath. Every version so far had asked what pictures cost a conversation in text, as if text were the model and pictures an extra. A model that sees is now loaded able to see, and a picture of
ordinary size counts with the length of the conversation and the speed of the reply as something a plan has to hold. With that, loading a model twice stopped being a case to handle.

Qwen 4 on the smaller card looked like the exception. Its experts already hold nearly all the memory Windows lets a program pin, and pinning the tower as well cost it 32,768 tokens and half its chunk. But a tower does not
have to be pinned. Left in ordinary memory, with each layer stepping through a small pinned buffer, it was 1 to 5 ms slower a picture, and the plan did not move. That was better everywhere, so it became the only way.

## 2026-12-28: from the file

Until now somebody had to hand the model a picture already cut into patches, and the numbers came from HuggingFace. This time the only thing given was a PNG file: a sailboat, a sunset, a
lighthouse on a cliff. Mila opened it, shrank it, laid it in the prompt and answered in the words HuggingFace's full-precision run had used, all of them.

The resize was the step we had written an excuse for in advance. A bicubic resize, the design said, is not the same from one library to another, so judge it by its effect. It turned out the difference has a cause, and
the cause can be copied: torchvision rounds its weights to 16-bit integers and works in two passes. Done that way, every value was equal, and the excuse came out of the design.

## 2026-12-29: twenty-seven layers

The 12B looks at a picture through one small embedder. The 26B looks through a model of its own: twenty-seven layers in which every patch attends every other, half a billion numbers, before the decoder hears a word. We had
its attention from the week before and a tower of random numbers that ran at the right speed and saw nothing. Now it was given its weights.

Two small things made it simpler than drawn. The 12B's pictures come cut into squares of 48 pixels and this tower wants 16, which looked like a second way to prepare a picture. But attention does not care in what order the
patches come, so long as each says where it is. So the squares are cut again into nine, the nine stay side by side, and the averaging at the end, which had been a matter of finding neighbours, became the mean of nine rows
in a row. The other was the last step, where a number near fifty thousand is taken from another just like it. In the precision everything else runs in, numbers that size are 256 apart. That step alone is done in full precision.

It matched the first time it was built, nearer to HuggingFace's exact run than HuggingFace's own reduced one. Asked about the sailboat and the lighthouse, it gave HuggingFace's sentence with one word added: a minimalist
*digital* illustration. At that word the two choices are nearly tied, and HuggingFace in the same precision adds it too.

Then we asked the planner for a conversation of 2,048 tokens on the 16 GB card, and it said no. It was right. With the tower on the card there is room for 512. The design had said so before any of this was built, which is
why the tower's next home is the computer's memory, and the decoder's own room to work in.

To fit in borrowed room it helps to need less of it. The widest thing in a layer is the feed-forward, and it looks at each patch without regard to the others, so there was never a reason to hold them all at once. It now takes
a quarter at a time. The room a normal picture needs fell from 77 MB to 29, and the clock did not notice.

## 2026-12-31: the tower moves in with the decoder

The tower's weights went to the computer's memory, and its work into the room the decoder reads prompts in. That room had to be made one first: it was an allocation for every slot. Doing so showed something
older. A block runs its attention, then its feed-forward, and never needs the memory of one while it does the other, yet both had their own. Laid over one another they gave back a hundred megabytes on every Gemma 4 model, pictures or not,
and the 26B's conversation on the 16 GB card grew from 73,728 tokens to 83,968.

It also took away the room the design had counted on for larger pictures. The block is now 115 MB and a normal picture needs 110. The two larger sizes, when they come, will have to pay for theirs.

The design had promised that a picture would cost 4 ms more from the computer's memory. That was measured with random weights and did not hold; before building we expected something nearer ten. It is six.

Qwen 4 had done all this the day before, so the part that says which weights lie where was taken out of its tower and given to both. Qwen 4 gives the same bits at the same speed, with two hundred lines fewer.

One test gave us a fright. With pictures the plan had come out far shorter than without, on a card that a run before had room for much more. The test had taken the first plan the planner offered, not the one an application would choose. Asked
as an application asks, both came out the same: the same context, the same chunk, and the same words before a picture and after it.

Linux and the Mac then built it. Clang refused one line of the new workspace that MSVC had let through, and three more in code committed since the last time Linux was built, which is the reason to build there more often than we had.
The tower gave the same bits on Linux, and the whole model the same sentence. On the Mac, where the tower cannot run yet, the 12B still writes what it did.

## 2026-12-31: a Mac reads the picture

The design had one line for this: Metal gains a layer normalization in FP16, like everything else there. Before writing it we multiplied it out on paper, with the published weights and the harbour picture. The embedder's first
product reaches 179,120. FP16 stops at 65,504. The Mac would have looked at the lighthouse and seen not a number.

So the part that looks at pictures works in BF16, the format its weights came in, on every machine, and hands its answer to a decoder that works in FP16. The answer is small, nothing in it above 66, and crosses over safely.

What took longer was what stood in the way. The question "does this model read pictures" was being answered by the family's name, which had been true for as long as one machine ran both of Gemma's ways of seeing. On a Mac only
one of them would run, and the 26B would have asked for a tower the Mac does not have and been refused, text and all. An application had already been written around that answer once. Now the file that holds a picture's weights is
asked, since it knows what it is, and the device is asked which operations it has. Nobody writes down "CUDA" any more. On the way we found five components that, given a weight they did not know, asked themselves about it for ever.

One test had been passing for days in a thousandth of a second. It checked pictures at full precision, where pictures did not run, so it checked nothing and said yes. When they began to run there it failed at once, held to a
limit meant for arithmetic it was no longer doing.

Then the mask, the same body of kernel code with a different answer to one question, how far does this row see. We broke it on purpose twice, and most of the tests objected both times. The Mac was asked about the sailboat and the
lighthouse and gave HuggingFace's sentence, word for word, then did it again for the whole picture.

It cannot open the picture's file yet. That needs macOS's own decoder, and it comes next to this and not inside it.

## 2027-01-02: a Mac opens the picture

macOS has a picture decoder of its own, and the question was whether to trust it with everything. PNG and WebP came out as HuggingFace has them, every value. JPEG did not: a color here and there a little off, most at a hard
edge. There was a library that would have matched exactly, and we chose the Mac's own, with nothing added to carry and keep safe. So the rule that pixels are HuggingFace's on every machine gained its one exception, written down
where the rule is.

Then we asked the 12B what it made of the difference. Eight JPEGs, two questions each, once with the Mac's pixels and once with HuggingFace's. Fourteen replies were the same to the last token. In one of the other two a ferry sign
went from "this image is" to "this image shows".

The system had its surprises. Asked the size of a picture forty thousand pixels on a side, it answered zero by zero. Given a JPEG made for print, it handed over the inks as their opposites, and said so in a place we had not looked.

The same day the package got its image file, and Mila Assistant was opened on the Mac. It was shown the harbour, a ferry sign, a bar chart as an iPhone would save it, and a patch of colored squares. It gave the sailing times and the
child's fare, and said the plums had the most.
