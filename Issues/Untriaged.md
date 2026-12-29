# Untriaged

Captured, not yet judged. Writing here needs no judgement, which is the whole point — finding
something mid-task leaves seconds, and a format that asks for more is a format that goes unused.
Facts may grow; judgement may not.

Entries are **deleted unexamined after ninety days**, and anything user-reported is a pointer to its
GitHub issue rather than a copy. Triage flow, categories and the entry format are in
[README.md](README.md); entries here carry an anchor where the judged files carry tags.

---

## MXC is untried on Windows 11 24H2, 25H2 and 26H1

`Specifications/Agents/ContainedPrograms.md` 4.10 @ f54a6bb3

Word: *secure*. MXC's table lists 24H2 from 26100.9278, 25H2 from 26200.9278 and 26H1 from 28000.2804. Mila has run it on 26H2 alone, and says "26H2 or later"
in `Apps/Assistant/Ui/views/settings-table.js:538`. Whether commands and picture decoding work on the others decides who gets either. Needs a machine
or a virtual one with each. Found while agreeing two specs that named different builds.

## Whether MXC runs inside Docker is not known, so the inference server's image may have no pictures

`Specifications/Agents/Messages.md` 4.4, `Docker/run-mis.sh` @ f54a6bb3

Word: *secure*. MXC on Linux uses bubblewrap, which makes a user namespace, and Docker restricts those by default. The server refuses pictures until its decoder
is contained. To measure: MXC's run in the server's image as `run-mis.sh` starts it, then with the least loosening that lets it run, and what that
loosening gives away. Found while designing the contained decoder.

## Whether ImageIO decodes a picture inside the Mac's container is not known

`Specifications/Agents/Messages.md` 4.4 @ f54a6bb3

Word: *secure*. Windows' decoders were checked inside MXC and work. ImageIO under Seatbelt was not: HEIC may use a system service the profile refuses. The same check, before
the Mac's decoder is built. Found while designing the contained decoder.

## A project's note written before pastes are marked may rest on pasted words

`Apps/Assistant/Session/Src` (the understanding of a project), `Specifications/Apps/Assistant/AssistantInterface.md` 5.6 @ f54a6bb3

Word: *secure*. A note from a chat that read something from outside waits for the person. One from a chat where the person only pasted was kept at once, because a
paste counted as typed. Those notes are given to new chats. What Mila remembers about the person has the same doubt and is decided
(`AssistantPersonRecord.md` 3.1); notes already kept are not. Found while writing that rule.
