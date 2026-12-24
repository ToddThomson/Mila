# Mila Assistant's UI and UX

Mila Assistant is a consumer application. Check every change to its window against these before Todd sees it.

- **KISS.** One plain line; detail one click deeper, never up front. Say a thing once, at the moment it matters.
- **No UI explaining the UI.** No notes, legends or parentheticals; an explanation that is truly needed sits behind a
  small circle-i (`helpMark`). Tooltips name a state in a word.
- **No clutter.** No empty panels, no repeated lines (tries fold into one), no marks whose meaning is not obvious.
- **The conversation is always in the main area, never a side panel.** Side panels hold the explorers and properties.
- **Mila converses.** It tells the person in words what it is doing and what it found; tool calls are its work, never
  how it speaks. Asked for something, it does it: no "Shall I start?". A card appears only for a grant, and never
  shows a whole document.
- **Honest state.** A failure shows as a failure; nothing says done that is not.
- **The person's words, not ours.** No engine or Mila-internal terms on screen (*Reading*, *prefill*, *records*).
- **A control names its object.** *Delete project*, never *Delete it*: a label reads alone, to a scanning eye, a
  screen reader and a translator.
- **The mark's colours only**, blue and teal-green.
- **The platform's gestures** (double click, context menu) before an invented control.

How UI work runs: **build first, no spec** -- the code and its comments are the record, each decision stated as a technical fact
where it lands and in the commit message. **Claude runs a flow end to end itself before handing it over** (in the
window through computer use, or a scripted drive), so Todd judges the experience, not the plumbing. **The loop is
short:** Todd's observations; one numbered line per fix, plus what is his to decide; his go; the fixes in one batch;
a look in the window; three lines back. Session (C++) changes are batched into one build; page changes show by live
reload.
