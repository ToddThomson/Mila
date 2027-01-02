# Model Distribution

How a Mila model is named, packaged, published, stored and loaded. One manifest describes every
model, whether it was fetched from a hub or built on the machine that loads it.

Scoped 2026-07-29 after [ModelSerialization.md](../Dnn/Serialization/ModelSerialization.md) Phase 7 made a pre-quantized
safetensors artifact the thing worth distributing. Rewritten 2026-08-01, when distribution moved into
the v0.20 release: the manifest became the only way a model is described, `.bin` stopped being a
distributed form, and publishing joined retrieval. Extended 2026-09-09 with
[Direction -- the family is the name](#direction----the-family-is-the-name), which separates the hub
repository name from the name a user types; that section is direction only, and nothing in it is
implemented.

---

## Why

`load()` takes a filesystem path, so using a model means already having the file, and the
converter is the only way to get one -- PyTorch, 23.8 GB of source weights, and a conversion run. That
is the right workflow for adding a model family and the wrong one for using a model Mila already
publishes.

The second problem is that a path says nothing. A file named `gemma4_12b_it_fp4.safetensors` carries
its architecture and quantization inside it, but nothing outside the file knows what it is, what it
needs, or where it came from. Every consumer -- the chat catalog, the inference server, a user with a
directory of files -- reinvents that knowledge as a hardcoded table.

One manifest for every model closes both. A model is a described thing with a name, and retrieval,
listing, removal and publishing are operations on described things.

---

## Goals and non-goals

**Goals.** Name any model with one string. Describe every model with one manifest, whatever its
origin. Fetch a published model once, verify it, reuse it. Let a user publish a model they built,
locally or to a hub. Make the store inspectable: what is installed, how much disk it costs, and how
to remove it.

**Non-goals, and they are firm:**

- **Mila does not run a registry.** A hub is somebody else's service. The `mila-llm` organization on
  HuggingFace is the namespace Mila publishes into.
- **Mila does not upload.** Nothing in the library writes to a remote. Publishing to a hub is
  packaging in the library plus an upload performed by external tooling. See
  [Publishing](#publishing).
- **Mila does not read another tool's cache.** Not ollama's content-addressed store, not LM Studio's
  repo mirror. Interoperating with either is out of scope permanently.
- **Loading never downloads.** See [The load boundary](#the-load-boundary). This is the constraint
  that keeps a multi-gigabyte transfer out of a chat prompt and out of an inference request.
- **No model assets in the `mila-llm` wheel.** A 6.33 GB wheel is unshippable and the decision is
  settled; see [PythonBinding.md](../Bindings/PythonBinding.md).

---

## The name

A model has one name, and it is the only string a user types:

```
gemma-4-12b-it-fp4
Llama-3.2-3B-Instruct
```

**The name is flat, and unique across the store.** No two models may share one, and nothing is
namespaced by where it came from -- a store in which one name can mean two things is the state this
design exists to make impossible.

**A suffix names what Mila did to the weights, not what precision they are.** A bare name is a
faithful conversion at the model's own precision; `-fp4`, `-fp8` and `-fp32` mark weights Mila
transformed. The platform's conventions say the same thing -- `-GGUF`, `-AWQ` and `-bnb-4bit` all
mark a transformation, and nothing upstream is published as `-bf16`.

The suffix is a label in both cases. A loader reads the manifest's `variant` field
(`axesFromVariant`), never the name, so dropping a suffix loses nothing a caller depends on.

One repository is still one model at one precision, which is what lets a hub listing show every
variant without fetching a manifest per repository. The rule has one boundary worth knowing: it
reads a bare name as both "the model's own precision" and "untransformed", which are the same thing
only while every family Mila publishes has a single native precision. A family shipping two would
need both suffixed.

A `:variant` sub-grammar was tried and dropped: its benefits accrued in the store, which nobody looks
at, and its costs landed on the hub page, which is the only place the naming is ever visible.

This section describes one name serving both the hub and the user. That identification is revisited
in [Direction -- the family is the name](#direction----the-family-is-the-name); everything here
remains what is implemented.

Variants sharing a tokenizer costs nothing under this scheme. **Deduplication is content addressing's
doing, not the naming's** -- two repositories whose tokenizers are byte-identical collapse to one
blob, because the path is the digest.

### Case, and whose convention the name follows

**The name is matched case-insensitively, and the store keys on the case-folded form.** A name is a
filename, so without folding the store inherits the filesystem's opinion of case: `Llama-3.1-8B`
resolves on Windows and fails on Linux, and the platform that resolves it is the one development
happens on. Folding is ASCII by hand -- `std::tolower` is locale-dependent, and the name grammar
admits only `[A-Za-z0-9._-]` anyway. The record keeps the name as published: the fold keys the
model, it does not relabel it. Two casings of one name are therefore one model, and a rename that
changes only case is a relabel in place.

**The name echoes the upstream repository, per family.** Meta capitalizes
(`meta-llama/Llama-3.2-3B-Instruct`); Google does not (`google/gemma-4-12b-it`). One Mila house
style would have to contradict one of them, so there is no house style: the coordinate mirrors
`base_model`. **The suffix is Mila's own and stays lowercase** whatever the name does, matching the
vocabulary it names -- `variant` in the manifest, and the argument to `/model <name> fp4`. Hence
`Llama-3.1-8B-Instruct-fp4`. This also satisfies the Llama Community License, which requires "Llama" at the
beginning of a derivative model's name.

### The hub coordinate

Retrieval addresses a repository, which HuggingFace names with an owner:

```
[hf:]<owner>/<repository>[@<revision>]
```

**The owner is supplied by the consumer, never typed by a user.** Mila publishes into one
organization, so it is a constant (`kDefaultHubOwner`) rather than a decision -- and a repository
that publishes no `mila.json` is not loadable anyway, so the owner conveys nothing a user could act
on. It lives at the consumer layer, not in `HuggingFaceHub`: the hub class is "HuggingFace" and the
owner is Mila's, and baking the second into the first would make the implementation Mila-specific
and defeat the interface it sits behind.

The coordinate grammar survives for the fetch, so a second publisher is a change of argument rather
than a redesign. Owner and repository admit only the characters HuggingFace permits in a namespace:
alphanumerics, `.`, `_`, `-`. A path-shaped name is refused before it becomes a URL, because a 404
from a repository that cannot exist says nothing about the actual mistake.

**A path is an input to installation, never to loading.** A file on disk is installed once and becomes
a store model like any other; nothing resolves an arbitrary path into a load. A user who already has
the file is still not made to re-download it -- that is the failure ollama's content-addressed store
has, and Mila does not repeat it -- but the answer is one install, not a permanent second way to load.

---

## The manifest

One schema, at `mila.json` in a hub repository and at `<name>.json` in the local store.

```json
{
  "manifest_version": 1,
  "name": "gemma-4-12b-it-fp4",
  "architecture": "gemma",
  "variant": "fp4",
  "weight_quantization": "per_group_fp4_128",
  "minimum_mila_version": "0.20.0",
  "base_model": "google/gemma-4-12b-it",
  "license": "apache-2.0",
  "files": {
    "weights":   { "path": "gemma4_12b_it_fp4.safetensors", "sha256": "d49c...", "bytes": 6799927760 },
    "tokenizer": { "path": "gemma_tokenizer.bin",           "sha256": "2448...", "bytes": 14198878 }
  }
}
```

A hub's own API already reports file listings and digests, so a manifest is not needed to discover
*what is there*. It is needed for what the API cannot know: which files compose a loadable model,
what quantization the bytes carry, which file is the tokenizer, and the oldest Mila that can read
them. One small GET buys all of that and makes a repository self-describing.

`variant` is descriptive, not a key -- the name already carries the precision, and this states what
the bytes actually are, so a name that lies is visible rather than load-bearing.

`base_model` and `license` are **lineage**, and they are published on purpose: every license Mila
redistributes under requires attribution to travel with the weights.

`architecture` is the **family** -- `gemma`, `llama`, `qwen` -- and `architecture_version` says which of the
family's architectures the weights are: `"3.1"` for Llama 3.1 (decided 2026-10-14). It also names the chat
template the model runs with, which ships with the checkpoint and differs within a family -- Llama 3.1's and 3.2's
do. Additive, written only when known: a manifest from before it reads as the family's only template for Gemma
and Qwen, and a Llama manifest without it is refused for conversation rather than given a guessed template. It
is declared, never read out of `base_model`. `ExportArtifact --package --architecture-version 3.1` writes it.

`display_name` is the model's name **as a person reads it**: `"Gemma 4 12B"` (decided 2026-11-14). It is the
upstream publisher's own name for the model, as their card writes it, never one Mila invents, which keeps it
checkable the way [the name](#the-name) is. It names the model, not the package, so two formats of one model carry
the same one. Additive, written beside `name` only when known: a manifest from before it reads it empty, and a
reader shows `name` then; an older Mila ignores it, since a reader takes only the keys it knows. Nothing keys on
it. `ExportArtifact --package --display-name "Gemma 4 12B"` writes it, and the store's record keeps it. It is the
third of three names -- the hub repository name, the name a user types
([Direction -- the family is the name](#direction----the-family-is-the-name), not built), and this one -- and the
only one that is prose.

### Capabilities and modalities

*Decided 2026-10-12.* What a model can do is declared by the manifest, never inferred from its family:

```json
"capabilities": { "instruct": true, "thinking": true, "tools": true, "agentic": true },
"modalities": [ "text", "image", "audio" ],
"files": { ..., "drafter": { "path": "...", "sha256": "...", "bytes": ... } }
```

- **Capabilities** are what the model was trained for: `instruct` (instruction-tuned), `thinking` (a reasoning
  channel), `tools` (trained for tool calls). The exporter copies them from the source checkpoint.
- **`agentic` is Mila's verdict, not the checkpoint's:** the model still finds facts, obeys its instructions and
  calls tools correctly deep into a conversation, as its context profile measures (`ContextProfile.md`). It is
  written only for a measured model, so a model can have `tools` and not be `agentic` -- Llama 3.2 3B is one.
- **Modalities** are always the ones Mila supports: the exporter writes a modality only when this Mila runs it, and
  a reader reports only those its own build runs, so a manifest from a newer Mila never claims a path an older one
  lacks. Whether a build reads images is asked of the package's image weights: their own architecture, on the model's and the device (`readsImageWeights`), so a
  package without the file never claims them. `text` is every model's. Image, video and audio are each a modality.
- **MTP** is a capability only where the package carries a `drafter` file and this Mila supports drafting for that
  model. It is not a separate flag, so the file and the claim cannot disagree.
- **The weights of an input besides text are a file of their own**, with their own role, as the drafter is (*decided*
  2026-12-28; the reader, the exporter and the store are built, and no published package carries one yet; `../Dnn/Models/Gemma/Gemma4Modality.md` 5.5). A load refuses a tensor no component has, so weights
  added to the `weights` file would stop an older Mila loading the model; a file whose role it does not know, it leaves
  alone. The exporter declares the modality only where the package carries its file.
- **Each one a model has can be turned off.** Modalities and the drafter cost device memory, so they are
  deployment knobs, priced by the planner (`Deployment.md` 2.1). Thinking and tool calls are generation
  settings. `instruct` is what the model is, not a setting.
- **Older manifests keep loading.** A manifest without these fields reads as text only with no capabilities but
  its top-level `instruct`, which writers keep emitting so an older Mila still reads it. **That is unknown, not no:**
  `ModelCapabilities::declared` is false for it, the store's record leaves the object out as the manifest did, and what
  presents the model leaves out what it does not know -- the server's `/v1/models` card has no `supports_reasoning` and
  no `capabilities` then. A published model is republished with the fields where that loses something it had.
- **Measurements** -- the reliable depth and the task scores behind a verdict such as `agentic` -- are a proposed
  optional `measurements` field, read by the planner (`Deployment/ModelSelection.md` 4.1, round 1, not decided).

### Sampling

*Decided 2026-10-05, widened 2026-10-17.* The sampling the base model's publisher recommends, each setting
with the configuration it applies to (`ChatConfiguration.md` section 5):

```json
"sampling": [
  { "when": { "thinking": true }, "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
  { "when": { "thinking": false }, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5 }
]
```

- **A setting names only the knobs its publisher states.** One left out is the sampler's neutral value, never
  another setting's or the family's.
- **`when` is the configuration.** Absent applies to every configuration; `thinking` is the only key any publisher
  keys on today. The first setting whose `when` holds is the one used.
- **The field is optional.** A manifest without it -- every one written before 0.21.0 -- samples at its family's
  published settings (`Distribution.FamilySampling`), so republishing is not needed to get them.
- **Never a reason to refuse a model.** A reader drops a malformed setting whole, ignores a knob it does not know,
  and drops a setting whose `when` names a key it does not know, which would otherwise apply it too widely.
- **The exporter is strict.** `ExportArtifact --package --sampling ModelCards/<name>/sampling.json` writes the
  field from a transcription of the publisher's card that names its source, and refuses an unknown key or a value
  out of range by name.

`minimum_mila_version` is the version-skew guard. A newer artifact loaded by an older Mila fails with
a version comparison rather than a parse error somewhere inside the tensor index.

A record in the local store carries one additional block, written by the store and never published:

```json
"installed": {
  "hub": "huggingface",
  "owner": "mila-llm",
  "repository": "gemma-4-12b-it-fp4",
  "revision": "9c1e4f2a...",
  "installed_at": "2026-08-01T14:22:07Z"
}
```

This is **origin** -- where this copy came from -- as distinct from lineage, which is what the weights
were derived from. Lineage is published and travels; origin belongs to one installation and does not.
An empty `hub` means the model was published from this machine, which is a lifecycle stage rather
than a licensing category: nothing stops it being pushed to a hub later.

`revision` is the *resolved* commit, not the ref that was asked for. A record installed from `main`
names the commit `main` pointed at, so `list` reports what is actually on disk.

### Manifest provenance

Every model has a manifest. Three things produce one:

| Provenance | Source | Role |
|---|---|---|
| **Fetched** | `mila.json` at the hub repository root | Written into the store on pull |
| **Stored** | `models/<name>.json` | What `list`, `locate` and `describe` read |
| **Synthesized** | The artifact's own `__metadata__` | Describes a loose file so it can be installed |

Synthesis is what lets a file be installed without anyone authoring JSON. A Mila safetensors artifact
already carries `mila_config` and `mila_quantization` in its `__metadata__`
(`Serialization.SafeTensors`), so architecture and quantization come out of the file itself; an
unquantized artifact takes its variant from the weight dtype of its largest tensor, which is the
token embedding in every family here and unambiguously a weight. A synthesized manifest is an input
to `install`, not a substitute for one: once installed the model has a stored record, and that record
is what every later operation reads.

The consequence worth stating plainly: **one description, one place.** Every consumer sees the same
shape from the same source, and no workflow gains a JSON-authoring step it did not have before.

---

## The local store

One store holds every managed model, whatever its origin.

```
<store-root>/
  models/<name>.json          the records -- this is the index
  blobs/sha256-<hex>          the content
  tmp/                        in-flight transfers and locks only
```

Root resolution, first match wins:

1. `MILA_CACHE_DIR` if set
2. the `Store` area of the person's Mila folder (`resolveMilaArea`): `%LOCALAPPDATA%\Mila\Store` on Windows,
   `~/Library/Application Support/Mila/Store` on macOS, `$XDG_DATA_HOME/mila/store`, else
   `~/.local/share/mila/store`, on Linux

Each Mila program keeps its own area of that folder (`Apps/Assistant/AssistantInterface.md` 8). Until then the
store was the Mila folder itself on Windows and `$XDG_CACHE_HOME/mila`, else `~/.cache/mila`, elsewhere, macOS
included; installed models are not a cache a person may clear.

**The root holds `models/`; it is not itself `models/`.** Appending the segment in both places is
what produced a `Mila\models\models` tree.

**The name is the key, and it is flat and unique.** One name is one model, so a name that is taken
is refused rather than namespaced -- silently replacing would delete the displaced model's blobs. Two cases are not collisions: a hub model reinstalled
from the same repository is a refresh, and identical content under the same name is the same model,
which is what keeps a local re-install idempotent.

**Origin is a field, never a path segment.** Where a copy came from belongs to one installation, and
it is mutable -- a model published locally today may be pushed to a hub next month. In the record
that is a field edit; in the path it would be a file move. Putting it in the path would also let two
origins coexist under one name, which is exactly the state the uniqueness rule forbids.

**Records are the index; blobs are content.** The blob store is deliberately opaque -- a digest is not
a name -- so nothing can be listed, described or removed from it alone. The record tree is what makes
the store a store rather than a cache, and it is small enough that every management operation is a
directory walk.

Content-addressing buys four properties, each replacing code that would otherwise be written by hand:

| Property | Why it is free |
|---|---|
| Integrity | The path is the digest; a blob in place has been verified |
| Deduplication | Variants sharing a tokenizer share its blob |
| Resume | Download to `tmp/`, verify, rename into `blobs/` |
| Atomicity | A blob is either absent or complete; a torn write never has a valid name |

A partially written blob never occupies its final path, so an interrupted download cannot be mistaken
for a good one. That is the failure the design is chosen to make impossible rather than to detect.

### Removal is refcounted

Deduplication stops being free the moment removal exists: deleting `gemma-4-12b-it-fp4` must not
delete the tokenizer blob that `gemma-4-12b-it-fp8` also references.

**Removing a model touches only that model.** `remove(name)` deletes the blobs its record names that no
other record names, then the record. Blobs go first, so an interrupted removal leaves a record listed as
incomplete, which removing again finishes, rather than blobs nothing names. Writing a record over
another -- a refresh, or an install with `replace` -- does the same for the blobs only the replaced
record named. Checking the other records is exact and cheap: records are kilobytes.

**Nothing sweeps `blobs/` for files no record names.** A store that predates records, or holds a record
that no longer parses, is indistinguishable from one full of garbage, and a sweep deleted every model
in exactly that state (decided 2026-09-16). For the same reason, while any record file cannot be read
-- including one below `models/` in a layout this store does not read -- no blob is deleted, and the
report names the files. A blob left behind costs disk; a blob wrongly deleted costs a model.

`clean()` reclaims what belongs to no record at all: `.rejected` files from digest mismatches, locks
left by a crashed process, and on request `tmp/` partials from transfers abandoned rather than resumed.
It is a library operation today; a `mila store clean` verb is the user surface it waits for.

**A cancelled install is the one deletion of blobs no record names, and only of its own files**
(2026-11-23: Cancel in Mila Assistant deletes what arrived). `discardTransfers(files)` deletes
each listed file's partial, unless a live transfer holds its lock, and each listed file's blob that no
record names; `ModelResolver::discardUnfinished()` calls it with the files of the manifest its last
pull read, asking the hub nothing. It is not the sweep above: it never reaches a blob outside that
list, and like `remove` it deletes nothing while a record cannot be read. One race it does not close: a
blob another install still under way has finished and not yet recorded is deleted with it, and that
model then lists as incomplete until it is installed again.

### Concurrent processes

Chat and the inference server are separate processes over one store, so every mutation is written to
assume a peer.

- **Blob publication** is a rename onto a content-addressed path. Already safe: a losing racer finds
  its target present, and those bytes are equally verified.
- **Record writes** go to `tmp/` and rename into place, for the same reason.
- **In-flight transfers need a lock.** The partial is named `tmp/sha256-<digest>.partial` so a retry
  can find it and resume, which means two processes pulling the same blob would otherwise append into
  one file and interleave. A lock on `tmp/sha256-<digest>.lock` arbitrates: the holder transfers, and a
  process that cannot take it throws `TransferInProgressError` rather than joining it, which a program
  says in its own words. The deterministic partial name is kept -- it is what resume depends on.
  **The operating system holds the lock, not the file's existence** (`Distribution.TransferLock`,
  2026-11-23): on Windows the file is opened with no sharing and deleted when its handle closes; on
  macOS and Linux it is `flock`ed, and its holder unlinks it before closing, checking after the lock
  that the file it locked is still the one at the path. A process killed or crashed mid-transfer
  therefore frees it. Until then it was a file created exclusively, and a session ended mid-download
  left one that refused every later install of that blob, telling the person to delete it (seen on
  Mila Assistant's first run); `clean` waited 24 hours for it. A file no process holds is now taken
  over, and `clean` removes it at once.
- **Removal can lose to a reader.** A loaded model is memory-mapped. Windows refuses to delete a
  mapped file, which surfaces as a sharing violation; POSIX unlinks it and leaves the mapping valid.
  Removal reports the platform's answer rather than papering over the difference, and a sweep that
  cannot delete a blob leaves it for the next sweep.

---

## Hubs

A hub is a remote that serves manifests and files. HuggingFace is the first and only implementation;
the interface exists because the store, the verification and the resume logic must not learn its URL
shapes.

```
IModelHub
  name()                                  -- "huggingface"
  listModels(owner)      -> [HubModel]    -- what the owner publishes
  fetchManifest(coordinate) -> string     -- the mila.json text
  fetchFile(FileRef, resume_from, sink)   -- stream bytes, hashed by the caller
```

What varies between hubs is URL construction, authentication and the listing API. What does not vary
is the manifest schema, the digest check, the blob store and the resume protocol -- so the interface
is deliberately narrow, and `fetchFile` takes a resume offset rather than a URL so that a hub which is
not HTTP can still satisfy it.

`HuggingFaceHub` is the concrete class. Repository files come from
`https://huggingface.co/<owner>/<repository>/resolve/<revision>/<path>`, and listing from
`https://huggingface.co/api/models?author=<owner>`.

### Listing

`mila-llm` holds a **small curated set** of models Mila has validated, not a mirror of what runs. That
scale is what lets listing stay simple: there is no pressure to optimize a handful of requests, and an
owner-level index file -- a cache that lies the moment a publish forgets to update it -- has nothing
to recommend it.

Measured against the live API on 2026-08-01, `?author=<owner>&full=true` returns per repository:

```json
{ "id": "mila-llm/gemma-4-12b-it-fp4",
  "gated": false,
  "sha": "570dbe0e5778c4a1ab96fb8ec2dcc626da828e37",
  "lastModified": "2026-07-30T03:14:20.000Z",
  "library_name": "mila",
  "tags": ["mila", "gemma", "fp4", "quantized", "license:apache-2.0", "region:us"],
  "siblings": [ { "rfilename": "mila.json" }, ... ] }
```

One request therefore renders a complete listing: what exists, whether it is gated, its license, its
files, and the resolved commit. Three consequences worth naming:

- **`gated` is known before a fetch is attempted**, so a gated repository can be reported as needing
  accepted terms rather than discovered as a 403 partway through.
- **`sha` is the resolved commit**, which is what a store record must persist. A pull can take it from
  here rather than from a second call; the `X-Repo-Commit` response header on a `resolve` request is
  the cheaper source and should be preferred if it is present.
- **`library_name` and the `mila` tag identify a Mila model**, which is why the hub interface is
  parameterized on an owner rather than hardcoded to `mila-llm`: the same query filtered on the
  library finds a Mila model published by anyone.

What the API does *not* report is what the model actually is -- its quantization, its files, their
digests, the minimum Mila version. Only `mila.json` knows that, so a caller asking a repository for
detail costs one further small GET. The `tags` do happen to carry `fp4`, but tags are hand-authored
card metadata and drift; they are for display, and the manifest is the truth.

**A listing is untrusted remote text.** Repository names, descriptions and card data are authored by
whoever owns the repository. They are rendered as data -- never interpreted as markup, never as
instructions to the process displaying them.

### Authentication

Gated repositories require a token. **Llama 3.2 and 3.1 are gated**, as
`Tools/Converters/README.md` documents; Gemma 4 under Apache 2.0 is not.

Token discovery, first match wins: `MILA_HF_TOKEN`, `HF_TOKEN`, then `~/.cache/huggingface/token`
(where `huggingface-cli login` writes it).

Two failures that need different messages, because conflating them wastes an afternoon:

- **401** -- no token, or the token is invalid. With a token, say how to obtain a valid one. Without
  one, lead with the name: HuggingFace hides whether a repository exists from anonymous callers, so
  a mistyped name arrives as a 401 too, and it is the likelier cause on the evaluation path.
- **403** -- the token is valid but the repository's terms have not been accepted. Name the model page
  to accept on.

### The redirect is a security boundary

HuggingFace redirects an LFS file to a pre-signed URL on a CDN host. An `Authorization` header set
through `CURLOPT_HTTPHEADER` **is** forwarded across a cross-host redirect, so following redirects
automatically leaks the token to the CDN.

**Do not enable `CURLOPT_FOLLOWLOCATION`.** Read the `Location`, then re-issue without the auth header
when the host changes. The pre-signed URL carries its own authorization and needs no token.

### Resume

`Range: bytes=<offset>-` against the existing `tmp/` length. A **206** resumes. A **200** means the
server ignored the range and is sending the whole file, so the partial must be discarded and the hash
restarted -- treating a 200 as a resume silently concatenates and produces a corrupt blob that only
the final digest check catches.

Hashing during the transfer rather than in a second pass matters at 6.33 GB: a verification re-read
would double the I/O for no additional confidence.

Resuming does re-read what was kept, once: SHA-256 is sequential, so the partial is fed through the hash
before the transfer continues, and for a large partial that is seconds with nothing arriving. `ensureBlob`
therefore reports it -- its `checking` callback is given the bytes read back so far, and returning false
stops there and keeps the partial -- and `ModelResolver` passes it on with the file's size from the
manifest, in the shape of the hub's progress callback, whose reports for that file then go on from the
same count (2026-11-23, Mila Assistant's bar sitting still before the download went on).

---

## The three operations

Retrieval, loading and publishing are separate verbs, and the separation is the design.

```
pull(name, owner)   hub -> store      network, explicit, resumable
locate(name)        store -> paths    filesystem only, never network
publish(package)    build -> store or a hub-ready directory
```

A coordinate names a repository and a store name names an installed model, and the two are spelled the
same on purpose: quantization travels in the name (`gemma-4-12b-it-fp4`), so one name is one model and
`pull` needs only the owner to complete it. There is no variant axis to carry separately.

### The load boundary

**Only a model in the store can be loaded.** `locate()` consults records and blobs and returns nothing
when the model is not installed. It never falls back to a hub, and it never accepts a path in place of
a name.

The store is the standard, and arrangements that predate it are obsolete: a models directory holding
loose files, a catalogue row naming a relative path, a `.bin` in either role. Anything a consumer
loads, it loads from the store.

Two different things are being kept out. A hub fetch is kept out because a 6.33 GB transfer is a
deliberate act with a progress display and a failure mode, while an inference request is neither -- an
implicit download inside `load()` turns a chat prompt into a twenty-minute stall and lets a
server initiate multi-gigabyte traffic in response to an untrusted request. An arbitrary path is kept
out because it is an undescribed model: nothing knows what it is, what quantization it carries or
whether its bytes are intact, which is the condition the manifest exists to end.

`load()` still takes a filesystem path, because the store hands it one -- a verified blob.
What no longer exists is a way to turn a user-supplied path into a load without installing it first.

A consumer that finds a model missing reports it and names the pull. Chat may **offer** to pull and
run it on a yes -- an explicit user gate, not an implicit download. The inference server refuses.

### Pull

1. Parse the coordinate; reject anything that is not one. A path here is a mistake worth naming, since
   installing is the operation that takes one.
2. Ask the hub which build the revision names now (`IModelHub::resolveRevision`): the commit on HuggingFace, the digest of
   `mila.json` for a folder of packages. The manifest and every file are read at that build, so a publish while they
   arrive cannot mix two. Fetch `mila.json` and check `minimum_mila_version`. One repository describes one model, so there is
   nothing to select -- except when `main` needs a newer Mila, where the pull falls back to the
   newest tagged revision this Mila can read ([Compatibility](#compatibility)).
3. For each declared file: if `blobs/sha256-<digest>` exists, it is done. Otherwise take the transfer
   lock, download into `tmp/` while hashing, verify, rename into `blobs/`.
4. Write the record, including the build pulled, which `mila-store show` prints as *Revision*. Records written before
   v0.21 say `main`, and still load.

A pull of a model already installed at a different revision **replaces** the record. The blobs it
referenced become unreferenced and the next sweep reclaims them. Holding two revisions of one model
side by side is not supported: a store that silently keeps two copies of a 6.33 GB model is a disk
trap, and a user who wants both can say so with two coordinates today only by choosing.

---

## Compatibility

Decided 2026-10-03. **A model on a user's disk survives an upgrade.** Pre-1.0, the library's API may
break between minors; the weights a published release wrote may not. The two directions are separate
rules, because they fail different users.

### Older weights, newer Mila

**A weights format a published minor wrote is read by the next minor.** 0.21 reads every package
0.20 published; the reader for a superseded format may go at 0.22, and its refusal names the install
that replaces the model. A user who skips a minor meets that refusal, and nobody else does.

So a format change costs a reader for one minor. A renamed tensor is an alias at load. A changed
storage format keeps its decode path for that minor. Converting the old format into the new one at
load is not the bridge: it quantizes twice, and the result is numbers no gate measured.

0.21 owes two such readers, both Gemma's: the feed-forward tensors moved under `ffn`
(`ModelFamilyParity.md` 8.2, G4), and the tied embedding and head moved from FP8 to six-bit codes per
32 (`Quantization.md` Part II, "The tied table").

### Newer weights, older Mila

`main` carries the newest build of a model. **Before a republish raises `minimum_mila_version`, the
commit it replaces is tagged `mila-<major>.<minor>`, after that commit's own minimum** -- the 12B's
0.20 build becomes `mila-0.20`. A republish that leaves the minimum alone replaces `main` and tags
nothing.

A pull whose `main` manifest needs a newer Mila lists the repository's tags and takes the highest
`mila-X.Y` that its own version satisfies, and refuses as it does today when there is none. That is
one extra request, made only on the path that would otherwise refuse. The record stores the tagged
commit, so a tag is never moved or deleted once published. (A pull of `main` records `main` itself,
not the commit it was at.)

Built: `findInstallableBuild` (`Hub/InstallableBuild.ixx`) decides it, for a pull and for the listing
of what a publisher offers alike, so the model described is the one that arrives. A tag names no patch
version, so a tagged build that asks for a later patch than this Mila is passed over for the next one
down. A revision asked for by name is that one or a refusal. A hub with no tags of its own, such as a
folder of packages, answers none (`IModelHub::listTags`). `publish_model.py` writes the tag.

0.20.0 predates the rule and has no fallback: it refuses by version, and the answer it gives is to
upgrade.

### A model replaced by another

Decided 2026-10-20. **A build that changes the variant or the base model is a new model, not a
republish.** The naming rule puts the quantization in the repository's name and the base model behind it, so
a different format or a different source checkpoint cannot live in the old repository without the name lying.
It is published in a repository of its own. The first case is the Gemma 4 12B, from FP4 of
`google/gemma-4-12b-it` to Q4_0 of Google's quantization-aware checkpoint (`gemma-4-12b-it-q4_0`). The Llama
packages are the next if L7's format decision changes their variant (`ModelFamilyParity.md` 8.4).

The model it replaces is **superseded**, and stays published as it is:

- Its repository is never deleted and its tags never move, because installed records pin its commits.
- Its manifest gains `superseded_by`, the successor's hub coordinate, in a commit that changes nothing else.
  Every reader since 0.20 reads a manifest's fields by name and ignores the rest, so the commit leaves
  `minimum_mila_version` alone and tags nothing.
- Its card opens with one line naming the successor. `publish_model.py --superseded-by` commits both.
- `mila-store` and Chat say so where they show the model -- `list`, `describe`, and a `pull` of it -- and name
  the successor. A superseded model still installs and loads.
- It gets no further builds. Its weights keep loading under the one-minor rule above; when that reader goes,
  the refusal names the successor's install.

**The Gemma 4 12B, decided 2026-11-24, reversing "stays published" for it.** The hub is not to hold two
Gemma 4 12B builds, the concern being the number and the size of the models on the hub. Its repository is
`gemma-4-12b-it-q4_0`, lowercase like the FP4 it replaces (the same day). It is to be published before 0.21 is, as a new model and so not a republish under the 2026-11-13 hold; for
the development of round 8 (`Apps/Assistant/AssistantOnboarding.md` 4.4) it is not published at all, and Mila is tested from a
local model hub instead (`MILA_HUB_DIRECTORY`, `LocalDirectoryHub`), a local test store (the same day). `gemma-4-12b-it-fp4` stays published until 0.21 is, so 0.20, which
cannot read the Q4_0, keeps a Gemma to install; at 0.21's publish it is made private, not deleted, so it can be
restored. Open: whether this becomes the rule for every superseded model (one build of each model on the hub), and
whether 0.21 still builds the two Gemma readers above or refuses a 0.20 FP4 on disk with the Q4_0's install named.

**Qwen 3.8 27B, decided 2026-12-26 and 2026-12-27:** dropped from 0.21, and deprecated. `Qwen3.8-27B-fp4` keeps loading under
the one-minor rule above. Its successor is Qwen 4 27B, which has no official release yet, so `superseded_by` names nothing until
Mila publishes it.

A model's own later builds -- a new revision of the same weights, or an input the same weights gain, such as
the 12B's image embedder, and its audio one in v0.22.0 -- stay revisions of its repository, under the rule above.

### The release gate

Both rules are checked where a release still costs nothing to fix: the release build loads every
package it is about to publish, **and** every package the previous minor published, from the hub as
it stands. `RELEASING.md` step 1, under [Publishing the models](../../RELEASING.md#publishing-the-models).

---

## Packaging and publishing

A published model is a directory, and the same directory is what installs locally and what uploads:

```
<package>/
  mila.json              the manifest
  <weights>.safetensors  the artifact
  <tokenizer>.bin
  LICENSE                the source model's license text
  NOTICE                 attribution a license requires be carried in a file of its own
  README.md              model card, including the statement that changes were made
```

`NOTICE` is present only where the source license asks for it. Llama requires its attribution to be
retained "within a 'Notice' text file distributed as a part of such copies", which `LICENSE` does not
satisfy; Apache 2.0 asks for nothing beyond the license text. `validate` warns about a missing
`NOTICE` only for licenses that require one, because a warning raised on every package is one nobody
reads.

`Distribution.ModelPackage` is that directory: `buildPackage` assembles it and derives every digest
from the bytes, and `validate` reads each declared file back and reports whether the package agrees
with its own manifest. One package is one model, so an FP8 build of the same weights is its own
directory and its own repository (`...-fp8`) rather than a second entry beside the FP4 one.

Because the manifest is derived rather than merged, `buildPackage` **refuses a directory that already
describes a model** and names both in the refusal. Writing one manifest over another would discard the
description of bytes that may still be sitting beside it, and a rebuild the caller meant looks exactly
like a directory they misremembered -- the same reason `install` refuses a name already in the store.
`replace` forces either one.

`Tools/ExportArtifact` drives it: `--package <dir>` after an export, `--validate <dir>` on its own,
and `--install <dir>` to publish to the local store.

Two grades of finding, because they have different consequences. A **problem** means the bytes
disagree with the manifest, and nothing may be emitted or installed. A **warning** means the package
would ship without its LICENSE or its model card, which is a publishing decision rather than a
corruption. A declared path that would leave the package directory is a problem: a manifest can
arrive from a hub, so the path in one is untrusted input.

**Publishing to the local store** installs the package: hash each file, move it into `blobs/`, write
the record. Move rather than copy -- it is free on one volume, and it keeps a single integrity model
in which the path is the digest, with no second class of file that a manifest merely points at.
`ModelStore::adoptBlob` is `ensureBlob`'s counterpart for bytes that need no transfer, and it hashes
rather than trusting the caller: a blob adopted unverified would poison every later cache hit. It
takes the same per-digest transfer lock, and across volumes -- where there is no atomic move -- the
bytes go through `tmp/` so a partial copy never occupies a path that implies verification.

Installing does not validate first. Adoption hashes each file as it takes it, so a separate
validation pass would read every byte a second time; at 6.8 GB that is not a cost worth paying for a
check that already happened.

**Publishing to a hub** validates the package and hands it to external tooling.
`Tools/Publishing/publish_model.py` does the upload through `huggingface_hub`: it validates digests
before uploading, skips files the hub already holds, and verifies afterward. The library contributes
the package and the validation; it does not contain an HTTP method that writes. It takes a package
directory and `--repo <owner>/<name>`, and nothing else. The older card directory, whose `publish.json`
mapped hub paths onto large files kept outside it, was retired at `rc.1+23`: it carried a second
`mila.json`, and Gemma's had already drifted from the published one by the whole `license` role.

The division is deliberate. Uploading to HuggingFace means the preupload check, the LFS batch API,
multipart transfer and a commit call -- a large failure surface, for a workflow a maintainer runs by
hand a few times per release, in a language that already has a maintained client.

---

## The management surface

```
ModelStore                     filesystem only, always available
  list()                    -> [StoredModel]     every installed record
  locate(name)              -> StoredModel?      paths, or nothing
  describe(record)          -> StoredModel       a record plus its resolved blob paths
  remove(name)              -> RemovalReport     blobs only it names, then the record
  clean(options)            -> RemovalReport     rejects, locks no process holds, partials on request
  discardTransfers(files)   -> RemovalReport     a cancelled install: its partials, its blobs no record names
  usage()                   -> StoreUsage        in total, and what clean() would free
  install(package, options) -> StoredModel       verify, adopt, record
  ensureBlob(what, digest, fetcher, checking) -> path   resumable, verified, published on match

ModelPackage                   filesystem only, always available
  open(directory)           -> ModelPackage      reads the manifest, hashes nothing
  validate()                -> PackageValidation problems and warnings
  buildPackage(request)     -> ModelPackage      assemble; refuses an occupied directory

IModelHub                      network, gated
  name()                    -> string            recorded in the store record
  listModels(owner)         -> [HubModel]
  fetchManifest(coordinate) -> string            the raw mila.json text
  fetchFile(coordinate, path, resume_from, sink) -> FetchReport

ModelResolver                  the one thing that joins a hub to a store
  pull(name, owner)         -> StoredModel
  pull(coordinate)          -> StoredModel
```

`pull` lives on the resolver rather than on the hub, so a hub only ever moves bytes and never learns
what a store is.

Progress is a callback taking bytes-so-far and total, and the library does not rate-limit it. Deciding
how often to redraw is the consumer's problem, because a console line, a TUI and a server log want
three different answers.

---

## Consumers

**Chat.** The catalog stops being a table of file paths and becomes a table of store names. Quantization
stays part of the name rather than becoming a second axis: one name is one model, which is what makes a
name sufficient to install, load, describe and remove.

| Before | After |
|---|---|
| `gemma-12b`, `gemma-12b-packed`, `gemma-12b-hub` | `gemma-4-12b-it-fp4` |
| `llama-3b`, `llama-3b-fp32` | `llama-3.2-3b-it`, `llama-3.2-3b-it-fp32` |

`/model <name>` selects; `/models` lists what is installed and `/models --online` what the hub offers;
`/install` and `/rm` manage. Three aliases naming one model, distinguished by a provenance nobody
outside the codebase can decode, go away.

**The inference server.** Consumes the same store through the Python binding, in a separate process
from Chat. It lists and loads; it never pulls in response to a request.

**The binding.** `ModelStore` must be reachable from Python even in a build without the hub -- the
manylinux wheel cannot link libcurl, and listing or removing an installed model is not a network
operation. See [Build gating](#build-gating).

---

## Retiring `.bin`

The flat MILA container stops being a form Mila distributes or catalogues. Every catalogued model is a
safetensors artifact with a manifest.

**The reader keeps its MILA branch.** `Serialization.WeightsReader` sniffs the leading magic and
fills the same tensor index from either container, so everything past the header parse is already
common. Removing that branch would buy nothing and would strand every `.bin` already on disk;
retiring the *format* is a catalogue and publishing decision, not a loader change.

Migration per model: export to safetensors, package, publish to the local store. `ExportArtifact`
already performs the export, including the BF16 passthrough case where no quantization is applied.
Models Mila may republish go to `mila-llm`; the rest stay under `local` on the machine that converted
them.

---

## Build gating

The split is by dependency, not by theme, and **the only optional thing is the transport.**

- **Always compiled** -- `Sha256`, `Environment`, `ModelCoordinate`, `ModelManifest`,
  `ModelPackage`, `ModelStore`, `ModelHub`, `ModelResolver`, `Mila::Networking`'s client and
  `HttpTransport` (`Networking/Network.md`), and **`HuggingFaceHub`**: naming, the schema, layout, records, list, locate, remove, clean,
  package, validate, install, `pull` itself, and every HuggingFace URL shape, token rule,
  listing quirk and status meaning. None of it performs I/O. `HuggingFaceHub` holds an
  `IHttpTransport` and asks it for bytes.
- **`Networking.HttpTransportBackend`** -- the transport, with three candidate source files and
  exactly one compiled. `HttpTransportBackend.Curl.ixx` brings `CurlHttpTransport` and keeps
  libcurl private; `HttpTransportBackend.Apple.ixx` brings a Mac's own (`HttpClient.md` 9);
  `HttpTransportBackend.Null.ixx` supplies one that refuses by name. Each exports
  `makeDefaultHttpTransport()` and `kHttpTransportAvailable`.

**Why the seam is the transport and not the hub.** Gating `HuggingFaceHub` was tried and was
wrong: URL construction, token discovery, the `gated: "auto"` quirk and the 401-vs-403 distinction
are *knowledge*, and a host language that had to supply them would be reimplementing the library's
policy rather than lending it a capability. With the seam one level down, a caller supplies
`GET url -> bytes` and reimplements nothing.

`MILA_ENABLE_NETWORKING` defaults ON, matching `MILA_ENABLE_CUDA` and
`MILA_ENABLE_PYTHON_BINDINGS`.

**The reason is TLS, not libcurl.** The manylinux policy constrains dynamic linking only, and
Mila vendors libcurl statically -- `auditwheel` never sees it. What it does see is the system
OpenSSL that curl links on Linux, which is not whitelisted. The alternatives are to vendor
OpenSSL and own its CVEs, or to link it statically and ship a CA bundle; both give up the system
trust store, which is the property that makes a corporate proxy with an injected root work
untouched. Python has already solved this, so the wheel builds with the backend OFF and supplies
the transport itself. Secondarily, a library whose entire third-party surface is two headers
should not force a network dependency on a consumer that only loads from disk.

**Selection is by source file, never by `#ifdef`.** A `PUBLIC` macro deciding what a module
exports makes the BMI depend on the preprocessor, so `import Mila;` would no longer name one
thing. Choosing the file instead keeps both alternatives compiled code and leaves the variation
where it belongs: in the build configuration. A consumer that must say which build it is asks
`Networking::kHttpTransportAvailable`.

### The HTTP client

libcurl, one implementation for both platforms. Windows has no linkable OS libcurl, so it is vendored
there regardless; vendoring on Linux too buys one known version everywhere instead of whatever the
distribution shipped, matching how nlohmann, miniz and pybind11 are already pinned.

- Pinned tag through CPM, built static -- no runtime DLL, and the CPM consumer gate stays clean
- **Windows: Schannel.** OS-provided TLS, Windows certificate store, no CA bundle to ship or refresh
- **Linux: system OpenSSL.** Also the platform trust store
- Protocols reduced to HTTP and HTTPS. No LDAP/LDAPS, telnet, dict, gopher, SMTP/POP3/IMAP, RTSP,
  TFTP, MQTT, SMB, FTP
- No nghttp2, brotli or zstd: HuggingFace serves LFS blobs uncompressed over HTTP/1.1, so HTTP/2 and
  content encodings add dependencies and buy nothing

---

## Licensing per family

The publishing story is not uniform, and assuming it is would be the first mistake.

| Family | License | Republishable to `mila-llm` |
|---|---|---|
| Gemma 4 | Apache 2.0 | Yes, public and ungated |
| Gemma 3 and earlier | Gemma Terms of Use | Terms propagate; gate to match Google |
| Qwen 4 35B-A3B | Apache 2.0 | Yes, public and ungated |
| Llama 3.1 / 3.2 | Llama Community License | Propagates; Meta gates the source |

Gemma 4's Apache 2.0 still requires the license text, attribution, and a statement that changes were
made -- quantization is a modification. That belongs in the package alongside the root NOTICE.md habit
already established.

A family that cannot be republished is not a hole in the catalogue. It is a locally published model: the user
converts it once, the store lists it exactly like a fetched one, and `publish` refuses the hub
destination with the reason rather than failing at a 403.

---

## Direction -- the family is the name

Added 2026-09-09. **Nothing in this section is in a release.** It records a
direction and, more usefully, the two things that gate it, so the gates are known before anyone
starts.

### The position

Mila supplies a programming API to a small, curated set of model families with optimized
quantization. From that, two consequences:

- **A user should not have to know anything about quantization.** Mila should. `fp4` and `cb2-3` are
  compression mechanisms, and which one a given machine should run is a question with a computable
  answer.
- **The name a user types is the family**, at the family's own identity, with no quantization tag and
  no tuning suffix.

### Two namespaces, not one

[The name](#the-name) makes the hub repository name and the string a user types the same string. That
identification is the constraint to drop. They are separate namespaces answering to separate
audiences:

| | Answers to | Shape |
|---|---|---|
| **Hub repository name** | HuggingFace convention, the Llama Community License's `Llama` prefix clause, and people arriving from outside Mila | Mechanical, reversible: upstream repository name plus our quantization tag |
| **Mila name** | Only Mila -- Chat, the binding, `from_store()`, MIS | The family, lowercased |

The hub names stay as they are. The naming on HuggingFace is poor across the whole platform and Mila
does not get to fix that; what Mila gets to fix is the string its own users type. Concretely:

```
qwen4-35b-a3b   gemma-4-12b   gemma-4-26b-a4b   llama-3.2-3b   llama-3.1-8b
```

The tuning suffix dissolves here rather than being dropped by fiat. `-it` and `-Instruct` are
upstream's strings and belong to the hub coordinate; in Mila's own namespace over a curated list the
card states the checkpoint is instruction-tuned, which is already how Qwen is handled.

**A flat friendly namespace is only safe because the catalogue is curated.** A handful of families cannot
collide, and a name that means one thing everywhere is what the store's uniqueness rule already
requires. Curation is what earns the good names, and this scheme does not survive a catalogue that
grows without bound.

### What already exists

The substrate is further along than the absence of the feature suggests.

- **The family key is plumbed end to end.** `base_model` is on the published manifest
  (`Distribution/Packaging/ModelManifest.ixx:65`), on the store record (`Distribution/Store/ModelStore.ixx:131`), and
  on the library's `InstalledModel` (`../Deployment/Deployment.md` 8.1). Every installed model already declares which
  family it realizes, so grouping variants by family needs no new field.
- **Nothing loads by name.** The loader reads `variant` from the manifest, never the name, so
  changing what a user types costs no caller anything.
- **Runtime selection across compile-time policies already has a mechanism.**
  `Models/QuantizationDispatch.ixx` keys on `LanguageModelConfig`'s own enum, so a resolver's output
  is a value for that enum rather than a new dispatch layer.
- **The fit half of the ranking is computed.** The planner answers what a model would
  allocate, and at which context, without allocating it (`../Deployment/Deployment.md`).

### The two gates

**Every representation the resolver may choose must be compiled in.** That is the price of the
compile-time type axes, paid in binary size and build time, and it bounds how wide "Mila decides" can
range. It is a constraint on the design, not a defect in it.

**There is no comparable quality figure, and this is the real gate.** Choosing the *best* variant
requires knowing that FP4 outranks the 2.82-bit codebook build, and that is measured, not derivable
from the bytes. Today it exists as prose in one model card. The one measurement that exists is the
Qwen pair, teacher-forced over ~31,650 positions of wikitext-2 test, **with the FP4 build as the
oracle rather than BF16** -- so it ranks two artifacts of one family against each other and does not
compose onto a scale shared with Gemma or Llama. Ranking across the catalogue needs one common
reference and a measurement program behind it.

The distinction worth keeping: **fit is mechanical, best is not.** A resolver that only answers "what
will run here" is buildable from what exists. A resolver that answers "what should run here" is
blocked on measurement, and shipping the second while only having evidence for the first would be a
quality claim Mila cannot support. How the measured half would enter the planner is
`../Deployment/ModelSelection.md`.

### Rejected, so they are not re-proposed

These came out of a design conversation on 2026-09-09 and are recorded with their reasons, because
each is attractive on first contact.

- **Effective bits as the name** (`Qwen3.8-27B-2.8bit`). 2.82 is a measurement of one build, not a
  format. Re-fit the codebooks or move one layer's allocation and the name is either wrong or forces
  a rename of published weights. It also fails the reversibility test the hub naming rule exists for.
- **`4bit` in place of `fp4`.** The argument for it is that FP4, integer and codebook 4-bit are
  materially different; the proposal then gives all three one name, collapsing the distinction it
  rests on. Platform convention runs the other way for a reason -- `-GPTQ`, `-AWQ`, `-GGUF`,
  `-bnb-4bit`, `-NVFP4` all name the mechanism, because the mechanism decides whether a loader can
  open the file. Mila refuses weights whose stored policy is not the compiled one, which makes the
  mechanism the most consequential fact on the hub page.
- **A quality or optimization epithet** (`Qwen3.8-27B-Mila-Optimized`). Unfalsifiable on a published
  surface -- optimized against which objective, measured how. Its advertised benefit, that the
  quantizer can improve without a rename, is the same name denoting different bytes over time.
- **A memory budget in the repository name** (`Qwen3.8-27B-Mila-12GB`). Footprint is not a property of
  the weights. It is weights plus context length plus KV-cache policy, which is why
  the planner computes it for each computer, so a repository named `-12GB` makes a promise the
  bytes cannot keep at a longer context.
- **Publishing only base weights and compressing on the user's machine.** Codebook fitting is an
  offline calibration run; moving it to load time is a workflow Mila deliberately does not have. See
  [Quantization.md](../Dnn/Quantization/Quantization.md).

### Staging

Family resolution belongs in the library, beside the installed model's lookup (`../Deployment/Deployment.md` 8.1), so every app
resolves a name alike: group installed records by `base_model`, rank the candidates on footprint against the selected
device, load the winner. The quality half starts as a static per-family ordering, labelled as such.

Neither half is committed work until it appears in `BACKLOG.md`.

---

## Decisions closed

1. **Revision pinning.** A coordinate accepts `@<revision>` and a record stores the resolved commit.
   One installed revision per model; a pull at a different revision replaces the record and the old
   blobs become sweepable. Side-by-side revisions are not supported, because the disk cost is
   invisible at the point where a user would incur it.
2. **Manifest caching.** Records are persisted, so `list`, `describe` and `locate` are offline
   operations and startup never depends on the network. A `pull` always revalidates against the hub,
   since fetching a manifest is one small GET and a stale one silently pins a superseded artifact.
3. **Progress reporting.** Bytes-so-far and total, unthrottled by the library. Chat renders a bar; the
   current consumer-side gate fires on every chunk whose running percentage happens to be a multiple
   of five, which at 6.33 GB is hundreds of redraws per step rather than one.

---

## Build plan

Phases 1 to 5 landed in `0.20.0-beta.2+21..+25`: the HTTP client, the content-addressed cache, the
coordinate resolver, the Chat catalog entry, and the published `mila-llm/gemma-4-12b-it-fp4` repository.
What follows completes distribution as a managed system.

**Phase 6 -- the store.** Split `ModelStore` out from behind the hub option; add the record tree,
and write a record on every successful pull.
*Done when:* a pulled model appears in `list()`, and a build with no HTTP transport still lists
and locates it.

**Phase 7 -- management.** `remove`, `clean`, `usage`, reference-checked removal, transfer lock.
*Done when:* removing one of two models sharing a tokenizer leaves the tokenizer blob in place;
removing a model leaves a blob no record names; clean reclaims a `.rejected` file and a stale
partial; two processes pulling one blob do not corrupt each other.

**Phase 8 -- the hub interface.** `IModelHub` with `HuggingFaceHub` behind it, plus `listModels`.
*Done when:* the resolver names no HuggingFace URL, and listing `mila-llm` reports the published
models.

**Phase 9 -- packaging and publish.** Package assembly and validation; install to the local store;
hub-ready output handed to `publish_model.py`.
*Done when:* a converted model becomes an installed model that `list` reports and Chat loads, and the
same package validates for hub upload.

**Phase 10 -- the load boundary and the catalogue.** `locate` never touches the network; Chat's
catalog becomes aliases over coordinates; `.bin` leaves the catalogue.
*Done when:* a clean machine pulls and runs Gemma 4 through named commands, and no catalogue entry
names a `.bin`.

---

## Open items

- **The cold download has one unexplained failure.** A 6.33 GB Chat transfer failed its digest check
  (`expected d49c6c16..., got 8fe5cf53...`) while the same client fetched the exact digest at both
  14 MB and 6.33 GB through `ExportArtifact --fetch`. The leading explanation is a corrupt transfer
  that the integrity check caught -- the design working -- but it is unproven. A mismatch now reports
  the byte count and keeps the file as `.rejected`: exactly 6799927760 bytes with a wrong digest means
  altered in flight, any other count means a length bug.
- **Parallel range downloads.** A single connection may not saturate the link. Measure before
  building; the CDN's single-connection throughput is the suspect, not the client.
- **`publish_model.py` hashes each large file twice**, once to validate and once to decide whether the
  hub already holds it.
