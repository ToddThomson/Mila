# The Mila Vision: Evidence

**Role:** Notebook, append-only. **Date:** 2026-11-18, against `0.21.0-dev+153`.

The evidence read for [`../Direction/MilaVision.md`](../Direction/MilaVision.md). The vision spec is what decides,
and where the two differ the spec is right.

ChatGPT's text is outside input under advisement. Section 1 sorts it claim by claim.

| Section | What it holds |
|---|---|
| 1 | Every claim of a ChatGPT design chat, sorted, and where it went |
| 2 | What was read in the tree, and what it showed |
| 3 | External sources, and how far each was read |
| 4 | Vision step 1: everything that can leave the machine from Mila Assistant |

---

## 1. The ChatGPT chat, claim by claim

**Standing** is what the claim is now: *already Mila's* (decided before), *taken up*, *proposed* (carried into the vision as a suggestion, undecided), *changed* (kept in altered form), *out of date*, or *open*.

| # | Claim | Standing | Where it went, and why |
|---|---|---|---|
| 1 | The scope is a person's digital life, wider than projects | Taken up | Vision 1 |
| 2 | Mila is private, secure, local and personal | Taken up, sharpened | Vision 3 turns each word into something checkable |
| 3 | Local is part of the product's identity | Taken up | Vision 3 |
| 4 | "Processed locally wherever possible" | Changed | Too weak. Replaced by the local promise, vision 3 |
| 5 | "Actions are performed with appropriate authorization" | Changed | Authorization alone does not answer prompt injection, vision 8 |
| 6 | Six areas of digital life | Proposed | Vision 5, as a map and not a commitment |
| 7 | Not every request should become a project | Already Mila's | `AssistantInterface.md` section 1, "a chat needs neither" |
| 8 | The person brings intent; intelligence develops structure | Already Mila's | `AssistantInterface.md` section 1, decided 2026-11-16 |
| 9 | The person need not choose chat, project or research | Already Mila's | Same; no activity cards |
| 10 | "Mila determines the appropriate structure" | Changed | Mila suggests, and the person decides (`AssistantInterface.md` rule 3, question A open) |
| 11 | The interface sketch: *Your world*, *Projects*, *Knowledge*, *My day*, *Recent activity* | Open | Its own text says it is not a proposed navigation. Vision 14, question 6, for the words. Not taken as a layout |
| 12 | "A personal intelligence environment" as a description | Open | Candidate wording, vision 14, question 6 |
| 13 | Three layers: Assistant, `Mila::AI`, `Mila::Agents` | Out of date | One agents API, `Mila::Agents` (`Direction.md` decision 2) |
| 14 | Personal Context as a fourth concept | Proposed, changed | Vision 6: narrowed to an index with source records |
| 15 | Personal Context includes relationships between people, things and events | Changed | Derived later, with evidence and disposable, vision 6 |
| 16 | Projects are one kind of structured activity inside it | Proposed | Vision 1 and 4; compatible with today's design |
| 17 | Mila never quietly takes ownership of a digital life | Proposed | Vision 6 and 7; made structural by the index design |
| 18 | Understand, Propose, Act | Proposed, changed | Vision 7: per source and per kind of action, and also the order of the work |
| 19 | Mila is an intelligence layer between a person and their digital life | Open | Candidate wording, vision 14, question 6 |
| 20 | Activity-centric on top, digital world beneath | Taken up | Vision 4 |
| 21 | The human model and the execution model stay separate | Proposed | Vision 4 |
| 22 | The table of human and platform concepts | Proposed, changed | Vision 4 restates it in Mila's terms and says what exists |
| 23 | Engineering abstractions are "much more stable" than human activities | Unproven | Plausible and not shown. Not stated as fact in the vision |
| 24 | Structure emerges from the activity (the car example) | Already Mila's | `AssistantInterface.md` section 1 |
| 25 | "Evidence and confidence" as something intelligence operates over | Proposed, changed | Vision 6: answers cite sources. Model confidence is not relied on, given ContextProfile |
| 26 | The user need not organize their life first | Proposed | Vision 5, with its cost: read access |
| 27 | Mila progressively discovers and organizes the world | Open | Conflicts with no folder until asked. Vision 14, question 3 |
| 28 | The "C++ intelligence platform" | Changed | Mila is a library (`Direction.md` section 10) |

**What the chat did not address:** prompt injection, the difference between trust and privacy, protection at rest, the
model's reliability, the need for background work and retrieval, three-platform parity, and the library's equal standing.

---

## 2. What was read in the tree

At `0.21.0-dev+153`, 2026-11-18. Read, not run.

**The tool gate.** `Lib/Src/Agents/Tools/ToolGate.ixx`, `decide`: deny and allow rules decide first; a call with no such
rule runs unasked if its tool is in `allowed_for_conversation_`; otherwise the application is asked. `ForConversation`
adds the tool by name, so the answer covers every later call of that tool, whatever its arguments.

**The Assistant's rules.** `Apps/Assistant/Session/Src/Assistant.SessionProcess.ixx`, `useChat`: the only rule added allows
`update_step`. `askAboutCall`:

- `request_folder` in a chat that already has a folder returns *once*, unasked.
- A file or program call in a chat with no folder returns *once*, unasked, and the grant then refuses it.
- `every_time` is true only for `run_command` and for `request_folder`. Every other tool is offered `allow_once`,
  `allow_conversation` and `deny`.

**A defect found.** `web_search` is therefore offered *allow for this conversation*, after which later searches run
unasked. `MilaAssistant.md` 3.7 says "every search is asked about with its words shown, since they leave the machine", and
`AssistantInterface.md` 5.5 says "a search is asked every time". Filed in `Issues/Untriaged.md`. No test names it. Found
by reading and not reproduced by running the app.

**The tools offered.** `Apps/Assistant/Prompts/general.json`: `propose_plan`, `update_step`, `read_web_page`, `web_search`,
`request_folder`, `list_folder`, `read_file`, `find_files`, `search_text`, `write_file`, `edit_file`, `run_command`.

**The network.** `Lib/Src/Agents/Grants/ToolGrant.ixx`: a grant with the network holds a checked transport that accepts
public addresses. It checks where a connection goes and has no view of what is being sent.

**Other outward paths seen, not a complete list.** `Apps/Assistant/Window/src/main.js`, `openLink`: an allowed link goes to
the person's browser through `shell.openExternal`. `Assistant.WebSearch.ixx` sends the query and key to Tavily. Model
installs reach the hub. `run_command` has the network only when a call asks. Vision step 1 is the full inventory.

**At rest.** `MilaAssistant.md` 3.7: the search key is plain text in `search.json` until the credential store holds it.
A search of `Apps/Assistant` for `safeStorage`, DPAPI, `CryptProtect`, Keychain, libsecret and "encrypt" found only the
Mac signing configuration and packaging, so conversations are not encrypted.

**Confinement.** `Issues/Untriaged.md`: nothing at the operating system's level confines `mila-session`.

**Threat model on record.** `Archived/Agents/LocalToolService.md` 6.1: the broker design defended against a model steered by
what it reads and against a bad tool server, and not against another program running as the same user.

**Model reliability.** `ContextProfile.md`: Gemma 4 12B Q4_0 with thinking on recalled 78 of 80 planted records at 128K,
and both misses were confident wrong values after about 97 thinking tokens. On the 26B-A4B at 128K, 30 of 35 misses were
confident wrong values.

**Retrieval.** No specification designs retrieval or an embedding model. `Direction.md` 6.4 says "retrieval stores are an
application's concern".

**Today's Assistant design.** `Apps/Assistant/AssistantInterface.md`: nothing outlives a conversation (section 2), one conversation
at a time (section 2), work with the window closed out of the design until phase 11 (section 11, question 9), phases 1 to
3 built and phase 4, the project store, not.

**Direction.** `Direction.md`: section 1, the trait and its one question; 1.3, the two audiences and "showcase"; 3.3, no
application-private capability; 6.4 saved sessions; 6.5 two agents; section 7 the risk of attention moving to the top;
section 9, no remote model behind `Mila::Agents`.

---

## 3. External sources

| Source | Read | What it was used for |
|---|---|---|
| "Defeating Prompt Injections by Design", arXiv 2503.18813 (CaMeL) | Abstract only, 2026-11-18 | Control and data flow derived from the trusted request, so untrusted data cannot change program flow; capabilities against unauthorized data movement; AgentDojo, 77% with provable security against 84% undefended |
| "Design Patterns for Securing LLM Agents against Prompt Injections", arXiv 2506.08837 | Abstract only, 2026-11-18 | Patterns with provable resistance and a discussion of their trade-offs. The abstract does not state the trade-offs' size |

Neither paper's body has been read, and each should be read before a design depends on it.

---

## 4. Vision step 1: everything that can leave the machine from Mila Assistant

2026-11-18, `0.21.0-dev+153` with the vision's documents in the working tree. No product code was changed.

**How it was done.** Every use of the network was traced by reading `Apps/Assistant/Session/Src`, `Apps/Assistant/Window/src`,
`Apps/Assistant/Ui`, `Lib/Src/Networking`, `Lib/Src/Distribution/Hub` and `Lib/Src/Agents`. The window was also run once on
Windows: Electron 44.9.3 from `Apps/Assistant/Window`, mock scenario 1, no model and no clicks, for 120 s with Chromium's
network log (`--log-net-log`, `IncludeSensitive`). Its user data and temporary files were kept apart from the
person's.

**Not verified.**

- The session was read and not run, and no packets were captured, so section 4.1's session rows are what the code does.
- The network log covers one idle two-minute run of the window on Windows. It does not show what Chromium might do later,
  after interaction, or on macOS and Linux.
- Nothing here covers traffic made by the operating system, the GPU driver, or programs a command starts.

### 4.1 The paths

| # | Path | What goes out | Where | Who starts it | What the person approves | Finding |
|---|---|---|---|---|---|---|
| 1 | `read_web_page` | The whole address, path and query included; `Accept`; `User-Agent: Mila/<version>`; the host name to the resolver | The named host, then up to 5 redirects, to public addresses only. `http` is accepted | The model | Asked, with the address shown. May be allowed for the whole conversation | G2, G3 |
| 2 | `web_search` | The search words, depth and result count; the person's Tavily key as a bearer token; `User-Agent` | `api.tavily.com` over https, POST, no redirects. Offered only with a key | The model | Asked, with the words shown. May be allowed for the whole conversation | G2 (filed earlier) |
| 3 | `run_command` with `network: true` | Whatever the program sends, from the granted folder. Setting off by default | Any public address | The model | Asked every call, showing the command. The question cannot show what the program will send | G6 |
| 4 | A link in Mila's reply | The whole address, plus whatever the browser adds. A `mailto:` address opens the mail program with what it carries | Any host, through the system's browser or mail program | The model writes it, the person clicks | The click. There is no confirmation. The label may differ from the address, which appears only as a hover title | **G1** |
| 5 | Listing published models | `api/models?author=<owner>&full=true`, each manifest, parts of each model's weights; the IP address; `User-Agent`; **a HuggingFace token if one is found on the computer** | `huggingface.co`, and its redirect hosts without the token | The page, as the setup's model step shows, or on opening Models with no list | Not asked | G4 |
| 6 | Installing a model | The model's files and byte ranges, the IP address, `User-Agent`, and the same token | As row 5 | The person presses *Install*, with the model named | The press. The token is not mentioned | G4 |
| 7 | The window's proxy discovery | `wpad` name lookups and WPAD queries on the network adapters | The local network's resolver and DHCP | Chromium, at start and about 8 s later | Not asked | G5 |

The token in rows 5 and 6 comes from `MILA_HF_TOKEN`, `HF_TOKEN` or `~/.cache/huggingface/token`
(`discoverHuggingFaceToken`). `HttpClient` sends a token only to the host a request started on. The window passes its whole
environment to the session.

Rows 5 and 6 use the default transport, not a grant's. It is libcurl on Windows and Linux, where an environment proxy
applies, and Apple's URL loading on macOS, with the Mac's proxy settings, no cache and no cookies. Tool connections use the
grant's checked transport and never a proxy.

### 4.2 The window's network log

In 120 s: 128 events, no URL request, no TCP connection and no bytes reported sent. It held:

- 4 host-resolver requests for `wpad:80`, at start and about 8 s later, with `PAC_FILE_DECIDER` and `WPAD_DHCP_WIN_*` events;
- 2 `UDP_CONNECT` events to `[2001:4860:4860::8888]:443`, beside `HOST_RESOLVER_MANAGER_IPV6_REACHABILITY_CHECK`. The log has
  no `UDP_BYTES_SENT`. A UDP connect by itself sends nothing, so this reads as a check for an IPv6 route.

Whether WPAD runs depends on the computer's proxy setting, so another machine may differ.

### 4.3 Looked for and not found

- **The page:** its policy is `default-src 'self'; img-src 'self' blob:`; an image in a reply is never fetched; it has no
  `fetch` outside the mock's development panel, which is not packaged.
- **The window:** navigation and new windows are refused, spellcheck is off, permissions are limited to writing the
  clipboard, and it starts no auto-updater and no crash reporter. Packaging uses `--publish never`.
- **The session:** no telemetry. Its only network code is `Assistant.WebSearch.ixx`, the model hub through `Assistant.Models.ixx`,
  and the tools given a grant. `ready` lists installed models only, offline.
- **Conversations, settings and the licence record** are written locally and are not sent. The login name in `about` goes
  to the page only.

### 4.4 Outside Mila's connections

These leave through something the person already runs, so Mila cannot see them. They still matter for what the promise
may claim: a file Mila writes into a folder a sync client watches is uploaded by that client, and text copied with *Copy*
reaches a clipboard the operating system may sync.

### 4.5 The gaps, most serious first

| Gap | What is wrong | Filed |
|---|---|---|
| **G1** | A link written by the model can carry private text in its address and goes out on one click, with its address hidden behind any label. Content that steered the model could use this | `Issues/Untriaged.md` |
| **G2** | `read_web_page` and `web_search` can be allowed for a whole conversation. For search this also contradicts today's specs | `Issues/Untriaged.md`, filed earlier |
| **G3** | An approved page read may go on to hosts the person was not shown, and may use unencrypted `http` | `Issues/Untriaged.md` |
| **G4** | Mila contacts HuggingFace without asking when it lists models, and sends a token it found on the computer even for public listings, tying the request to the person's account | `Issues/Untriaged.md` |
| **G5** | The window performs proxy discovery although its page uses no network | `Issues/Untriaged.md` |
| **G6** | A command with the network can send anything to any public address, and approval cannot show what | Existing entry, *A command run through the grant reaches every public host or none*, extended |

**Against the local promise.** No path sends conversation or file content without some action by the person, but rows 1,
2 and 4 do not yet meet "approve that specific thing". Row 3 cannot meet it as designed. Rows 5 to 7 send no conversation
content, and rows 5 and 7 happen without being asked.
