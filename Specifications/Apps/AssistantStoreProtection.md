# What Mila Remembers, Sealed at Rest

How Mila Assistant keeps the files that hold what it remembers -- of the person, their chats and their work -- unreadable
to anyone but the person on their own account, on Windows, macOS and Linux alike.

**Status:** admitted to v0.21.0 by Todd, 2026-12-06 ("The question on internal model 'persistent memory' being
encrypted is important. ... Yes, spec the encryption for 0.21"). Everything below is *proposed* except section 0;
section 9 lists what Todd decides before it is built. Where the files are is `AssistantProjects.md` 10.1 (decided the
same day). **Not to be built yet** (Todd, the same evening: "I don't want to build this yet").

## 0. Decided (Todd, 2026-12-06)

- **The same on every platform:** "I want encryption to work the same way on all os platforms: win, macOS, linux."
  The format, what is sealed, what the person is asked and sees, and what happens when a key is lost are one design;
  no platform has less or works differently in a way the person would notice.
- **The person's choice:** "I want encryption to be a choice of the user." Sealing is a setting the person turns on or
  off, and Mila says plainly what each means -- off, the memory files are readable by anything that reads the folder;
  on, they are readable only with the key, and lost with it. Turning it on seals what is there; turning it off opens it
  again.

What these change below: sections 3, 6 and 7 assumed sealing always on, and a key kept in each platform's own
credential store. Whether "the same way on all platforms" means a key from a passphrase everywhere (Argon2id, the same
on all three, the credential store at most remembering it), or each platform's store behind one behaviour, is section
9's first question.

## 1. Why

Mila's persistent memory -- what it knows of the person (`AssistantPersonRecord.md`), every chat and its round record,
each project's note and history -- is the most personal data on the machine, and it grows the longer Mila is used
(`../Direction/MilaVision.md` 6: "An index of a person's life is the most sensitive file on their machine. It is
encrypted at rest, with its key held by the operating system's credential store"). Today every one of those files is
plain JSON under `%LOCALAPPDATA%\Mila\Assistant` (`~/Library/Application Support/Mila/Assistant`, `~/.local/share/mila/
assistant`): a backup, a synced folder, a disk taken out of the machine, or another account with read access to it
reads all of it.

## 2. What it protects against, and what it does not

**Protects:** a copy of the files read anywhere but the person's own account on the machine that wrote them -- a
backup or cloud-synced copy of the folder, a lost or decommissioned disk, another user account, a support bundle that
carries the folder by mistake. Tampering is detected: a sealed file changed outside Mila is refused, not read.

**Does not protect:** against a program running as the person on their own unlocked session. On every platform such a
program can ask the credential store for the key as Mila does (a macOS keychain item can be limited to Mila's signed
program, which narrows this there; section 9). Nor does it protect what is in memory while Mila runs, the person's own
files in a project's folder (theirs, in their Documents, read by their other programs), or the model store, which holds
no personal data. Said plainly in Settings, never "secure" or "private" without the limits.

## 3. The key

- **One data key per workspace:** 32 random bytes from the platform's secure random source, made the first time Mila
  Assistant writes a sealed file.
- **Kept in the platform's credential store,** as the search key is (`Assistant.SearchKeyStore`, `KeyStore.cmake`):
  Windows Credential Manager (a generic credential, protected by DPAPI for the person's account), the macOS login
  keychain (a generic password), and the Secret Service on Linux through libsecret (GNOME Keyring or KWallet). Its name
  names the workspace, so two workspaces -- a test's and the person's -- never share a key.
- **Never written to disk elsewhere, never sent to the page, never logged.**
- **Lost key, lost memory.** Without its key a sealed file cannot be opened, by Mila or anyone: restoring the folder to
  another machine or account, or clearing the credential store, leaves it unreadable. Mila says so when it finds sealed
  files it cannot open, keeps them untouched, and starts a fresh memory beside them; it never deletes them on its own.
  A way to carry memory to another machine (an export sealed with a passphrase the person chooses) is not in v0.21.0.
- **Forget everything** is then one act: Settings deletes the key and the sealed files with it.

## 4. The seal

- **Authenticated encryption** of each file's whole contents: a 24-byte random nonce per write, and an algorithm that
  authenticates what it encrypts, so a changed byte fails to open rather than reading as other data. Candidates in
  section 9.
- **The file format:** `MILA-SEALED 1\n`, then the nonce and the sealed bytes, in base64 on one line. A file that does
  not begin with the header is plain, and is read as plain -- which is how existing workspaces are moved (section 6).
- **Files of records** (`*.jsonl`: round records, project histories, the activity log) are appended a record at a time,
  so each line is sealed on its own: `MILA-SEALED 1 <base64>` per line, and a plain line beside sealed ones is read as
  plain. A line that fails to open is skipped and said, as a line cut short by a crash already is.
- **What a whole file costs:** a conversation is rewritten whole on each save; sealing a few megabytes is far below the
  time the save already takes. Measured before the phase closes, not promised.

## 5. What is sealed

Everything Mila writes about the person and their work in the workspace, through the one layer that owns its files
(`Assistant.StoreFile`, AssistantInterface.md 8: "so that sealing them changes one place"):

Since 2026-12-06 Mila's memory lives in two kinds of folder (`AssistantProjects.md` 10.1): the Workspace's `.mila`
in `Documents/Mila`, and each project's `.mila` in its folder; the conversations lie beside them, the Workspace's chats
in its `Chats` and a project's sessions in its `Sessions` (corrected 2026-12-09). Built with this spec, in one change, since both rewrite
every memory file once.

| File | Sealed |
|---|---|
| Workspace `Chats/`: `*.json`, `*.rounds.jsonl` | yes; the round record moves onto `StoreFile` first, as it writes its own stream today |
| Workspace `.mila/`: `person.json`, `activity.jsonl`, `projects.json` | yes |
| Project `Sessions/`: `*.json`, `*.rounds.jsonl` | yes |
| Project `.mila/`: `project.json`, `understanding.json`, `history.jsonl` | yes |
| Project `.mila/History/` | no: git's own objects, the versions of the person's files, which are plain in the folder beside it; to be decided with history (section 9) |
| `%LOCALAPPDATA%` `settings.json` | yes: it holds the person's name and the name and email for commits |
| `%LOCALAPPDATA%` `Commands/<id>/` | no: a command's home, given to the programs a command runs (the git name and email, tool caches); removed with its project or chat |
| `%LOCALAPPDATA%` `Window/` | no: Electron's own data; the page keeps nothing of the person there, checked in phase 1 |

## 6. Moving an existing workspace

At launch, once the key is had, every plain file in the table is read and rewritten sealed, and the plain copy is
replaced in the same step `writeStoreFile` already uses (written beside, then renamed over), so a crash leaves one
whole copy. A workspace with nothing sealed and no key makes the key first. Said once in the log, not to the person.

## 7. Each platform

The same format and the same library on all three, so a file's seal does not depend on where it was written; only the
key store differs, and it exists already for the search key on each. Where Linux has no Secret Service running (no
desktop keyring), Mila Assistant cannot keep its key and says so at launch; what it does then is section 9's.

## 8. Phases

1. `StoreFile` seals and opens, with the key from a `DataKeyStore` (one candidate file per platform beside
   `SearchKeyStore`'s); the round record moves onto it; existing workspaces are moved; Settings says what is sealed and
   what is not (section 2). Tests: a round trip, a changed byte refused, a plain file read and resealed, a line-sealed
   record appended to, a missing key leaving files untouched, a test's own key name so the person's is never touched.
2. *Forget everything* in Settings.
3. Measured: the save time of the longest replay conversation, sealed against plain.

All three platforms in each phase; Linux's window part is built and its tests run, and the window itself on Linux is
unverified (WSL has no desktop).

## 9. For Todd

0. **Where the key comes from, the same on all three** (section 0): a passphrase the person sets when they turn
   sealing on, made into the key with Argon2id and optionally remembered by the platform's credential store so it is
   not typed at each launch; or a random key kept in each platform's store, asked for by nothing. Claude's lean: the
   passphrase, since it behaves identically everywhere, works where no keyring runs, and makes "lost key, lost memory"
   something the person can understand. Checked against the libraries' documentation 2026-12-06: Monocypher's
   `crypto_argon2` offers Argon2id, and libsodium's `crypto_pwhash` defaults to it.

1. **The library.** *Claude's lean, after reading both projects' documentation (2026-12-06): Monocypher* -- one C file
   and header, CC0 or 2-clause BSD, XChaCha20-Poly1305 (`crypto_aead_lock`) and Argon2id, audited by Cure53 in June 2020
   with nothing high or critical; libsodium (ISC) has the same and streamed sealing, but ships no CMake build (Autotools
   on Unix, Visual Studio solutions or vcpkg on Windows). Streamed sealing is wanted only if a conversation's KV cache
   is ever kept on disk. Key bytes are zeroed after use; locking decrypted conversations in memory is not proposed,
   since the same text is in the page and the model's buffers (section 2). One library on all three platforms for the seal. Candidates, each to be checked against its own
   documentation before the choice: libsodium (XChaCha20-Poly1305, ISC licence, widely used, a larger build), and
   Monocypher (the same construction, a small C library, permissive licence, simple to fetch). Each platform's own
   (CNG on Windows, CommonCrypto on macOS, OpenSSL on Linux) means three implementations of one format, which is why
   it is not proposed.
2. **macOS:** limit the keychain item to Mila Assistant's signed program, so another program run by the person is
   asked before it reads the key (the signed Developer ID download, decided 2026-12-02).
3. **Linux with no keyring:** refuse to remember (chats are not kept), or keep the key in a file only the person's
   account can read and say that it is weaker.
4. **Window/:** confirm the page keeps nothing of the person in Electron's storage, or seal or clear what it does.
5. **A project's file history** (`.mila/History`, git's objects): plain like the files it versions, or sealed, which
   git's own format does not do and would mean history Mila alone can read.
