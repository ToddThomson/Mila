# End-User Prose

How to write for the people who run Mila. Who counts as a user, and which surfaces are theirs, is in
[`CLAUDE.md`](../../CLAUDE.md), *End-User Prose*.

**Name the reader and what they came for, then serve only that.** The reader differs per surface and the voice follows: a model card reader arrived from a model search and has never heard of Mila; an API-reference reader is calling a function and needs the contract exact; a website reader is deciding whether to look further. A model card answers five questions and nothing else — what is this, will it run on my hardware, how do I run it, is it any good, what may I do with it. Point at any sentence and name which question it serves; if you cannot, delete it.

Five rules, all checkable. A rule that needs good taste in the moment fails, because in the moment the error does not feel like one:

- **Could the reader act differently if this were false?** If not, cut the mechanism and keep the consequence. "The packing is done once here instead of on every load" is our pipeline; "loads without a wait" is what the reader gets.
- **An alternative appears only where the reader might choose it.** "Deliberately not NVFP4 or MXFP4, so `transformers` and vLLM cannot consume it" stays — a reader really may try that. "Instead of on every load" goes; that is not a choice they have. Work we have not done yet is never actionable, so it never appears at all.
- **A term the reader would not meet in the model's own upstream docs is a developer's term.** `chassis`, `oracle`, `residency`, `content-addressed` exist only inside Mila. `perplexity`, `safetensors`, `context`, `quantization` are the user's, and are fine.
- **Depth increases down the page.** The first screen is plain answers; specification detail (E2M1, per-group scales, packed layouts) lives under its own heading below it.
- **Never defend a decision.** The reader raised no objection. State the fact and stop.

The tells are greppable, and worth a pass before anything is published: **deliberate/deliberately, on purpose, rather than, instead of, which is why, that is why, the reason**. Each marks a sentence that may be arguing rather than informing. Not banned — checked.

**Mila's own positioning is the trap.** The project is a reference implementation, the stack you read, so its internals genuinely are the product — *in the repository*. A model card on HuggingFace is not the repository, and its reader did not come for them. Applying the repository's voice to an end-user surface is the single error that every symptom above falls out of.
