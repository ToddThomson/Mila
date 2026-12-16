# Two Repositories: Mila and Mila-LLM

**Role:** Plan. **Written:** 2026-12-16, against `0.21.0-dev+197`, from a discussion between Todd and Claude (Claude
Duet, iPad) about the website, on branch `site/assistant-home`. **Status:** the direction is decided; every proposal
below is to be reviewed by Todd with Claude Code on DEV-BUILDER before any of it is built.

Every statement carries a standing, as in `MilaVision.md`:

| Standing | Meaning |
|---|---|
| **Decided** | Todd said so. Changing it is Todd's. |
| **Proposed** | Claude's recommendation. Nothing rests on it until Todd takes it up. |
| **Open** | A question that needs discussion. |

---

## 1. The decision

**Decided (Todd, 2026-12-16):** "This is a large version 0.21 move ... I feel that it is the right move. 2 repos: Mila
and Mila-LLM."

It came from three steps in one morning:

1. **Mila Assistant needs a brand of its own** (Todd): "Mila Assistant is a modern GUI based application which has a
   completely different audience than the library." A text site derived from the library's did not work. The
   Assistant keeps Mila's colours (Todd: "The Mila color theme does not need to change for the assistant").
2. **The library already has a public name for developers:** `mila-llm`. It is the Python package on PyPI, the Docker
   image `toddthomson/mila-llm`, the models at `huggingface.co/mila-llm`, and the .NET binding's packages (Todd: "These
   are all from the Mila library").
3. **So each gets its own site** (Todd: "perhaps mila-llm.toddt.me"), and with it its own repository.

**Mila** is the name a person meets in the app, so the short name goes to the Assistant. **Mila-LLM** is the name a
developer meets in every package, so it goes to the library. This follows `MilaVision.md` section 1: the Assistant is
the top-level product, and the library is equally important. Two repositories keep the two halves equal and give each
its own audience; they do not change section 2's stack, in which the Assistant is built on the library.

## 2. What goes where

**Proposed** (the split of the apps is open, section 6):

| | **Mila** | **Mila-LLM** |
|---|---|---|
| Audience | A person at their own computer | A developer |
| Holds | `Apps/Assistant/` | `Lib/` (the library, `mila-store`, bindings, samples, docs), `Apps/Chat/`, `Apps/Server/` |
| Site | `mila.toddt.me` | `mila-llm.toddt.me` |
| Site content | The Assistant's product page (`Web/layouts/index.html` on `site/assistant-home`) | Today's site: the library's landing page, docs, API reference, blog, sponsoring |
| Packages | The Assistant's installers | `mila-llm` on PyPI, Docker Hub and NuGet; models on Hugging Face; `mila-llm-server` |
| Specifications | The Assistant's (`Specifications/Apps/Assistant*.md`, `MilaAssistant.md`) | Everything else |
| `MilaVision.md` | **Open**: it covers both halves (question 6) | |

`toddt.me` stays Todd's own site and links to both.

## 3. GitHub

**One custom domain per Pages site, and one Pages site per repository.** Two sites therefore need two repositories,
which the decision already gives.

**Proposed: the current repository becomes Mila-LLM, and Mila is a new repository.** Renaming `ToddThomson/Mila` to
`ToddThomson/Mila-LLM` keeps the library's history, issues, releases, stars and Actions with the library, where almost
every one of them belongs. The Assistant moves to the new repository with its own history, extracted with
`git filter-repo` (`Apps/Assistant/` and its specifications).

**The cost to check first:** GitHub forwards a renamed repository's old address, but stops forwarding it once a new
repository takes the old name. Creating the new `ToddThomson/Mila` would make every existing link to
`github.com/ToddThomson/Mila/...` open the Assistant's repository instead of the library's: 19 in `README.md`, the
package metadata (`Lib/Bindings/Python/Package/pyproject.toml`, `Apps/Server/pyproject.toml`), the blog posts, the
Docker Hub overview and the published model cards. Those already published on PyPI, Docker Hub and Hugging Face
change only at their next release. **Open** (question 2): accept that and update every link before the new `Mila`
exists, or give the Assistant's repository another name, such as `Mila-Assistant`, so no address is taken over. This
is to be confirmed against GitHub's documentation on renaming before anything is renamed.

## 4. The sites

1. **DNS:** a CNAME record for `mila-llm.toddt.me` to `toddthomson.github.io`, added by Todd.
2. **Mila-LLM's site** is today's Hugo site with the library's landing page back at its root. On
   `site/assistant-home` it moved to `/library/` (`Web/layouts/_default/library.html`); in Mila-LLM it returns to
   `layouts/index.html`, and the branch's changes that point at `/library/` are undone there (`version_sites.py`,
   `RELEASING.md`, `BACKLOG.md`, the Docker verify scripts, `web.yml`, `publish-site.yml`, the two `#evaluate` links).
   Its `CNAME` becomes `mila-llm.toddt.me`.
3. **Mila's site** is the Assistant's page from `site/assistant-home`, with its own small Hugo site (or a plain page:
   **open**, question 5), its own `CNAME` of `mila.toddt.me`, and its own publish workflow.
4. **Forwarding.** Every address the library's site has published on `mila.toddt.me` stays reachable, so no link out
   there breaks (*proposed*). Mila's site carries a forwarding page for each, generated from Mila-LLM's built
   sitemap: `/docs/`, `/start/`, `/api/` and everything under it, `/blog/` and every post, `/sponsor/`, and the
   feed. GitHub Pages cannot answer with a server redirect, so each is a small page with a canonical link and an
   immediate refresh to the same path on `mila-llm.toddt.me`. The old home page's anchors (`#qs`, `#evaluate`,
   `#contact`, `#p-cpp`, `#p-python`, `#p-docker`, `#p-clone`) are forwarded by the script already on the
   Assistant's page, changed to point at `mila-llm.toddt.me`.
5. **Cross-links** (*proposed*): the Assistant's page links to Mila-LLM once, in its footer, for developers; Mila-LLM's
   site names Mila Assistant in its menu as the app built on it; both footers link to `toddt.me`.

## 5. Links to change

Each moves to `mila-llm.toddt.me` (or to the Mila-LLM repository), found by `git grep mila.toddt.me` and
`git grep github.com/ToddThomson/Mila` on 2026-12-16. To be searched again on the day, since the list grows.

| Where | What |
|---|---|
| `Lib/Bindings/Python/Package/pyproject.toml`, its `README.md` | Homepage, Documentation |
| `Apps/Server/pyproject.toml` | Homepage |
| `README.md`, `getting-started.md`, `Lib/Samples/QuickStart/Cpp/README.md` | Site, API reference, `#evaluate` |
| `.github/FUNDING.yml` | Sponsor page |
| `.github/ISSUE_TEMPLATE/config.yml`, `Issues/README.md` | Repository links |
| `Publishing/blog/new_post_discussion.py` | `BASE_URL` |
| `Publishing/dockerhub/overview.md` | Repository link |
| `.github/workflows/publish-site.yml` | Its comment, and its sitemap check for `mila.toddt.me/blog/` |
| `Web/hugo.toml`, `Web/content/*.md`, the blog posts | `baseURL`, repository links |
| `RELEASING.md` | The publishing table, in which `mila.toddt.me` is the index published last |
| Model cards on Hugging Face | Repository and site links, at their next upload |

## 6. Open questions

1. **Where do Mila Chat and Mila Server go?** *Proposed:* Mila-LLM. Both are for developers, Server ships as
   `mila-llm-server`, and Chat is the console over the same session, so it is the library's sample of a whole app.
2. **The repository names on GitHub** (section 3): rename to `Mila-LLM` and create a new `Mila`, accepting that old
   links to `github.com/ToddThomson/Mila` then open the Assistant; or keep the old name forwarding by naming the
   new repository differently.
3. **How Mila builds on Mila-LLM.** The Assistant links the library and `Mila::Agents` today, in one CMake tree.
   Choices: a pinned release of Mila-LLM fetched at configure time; a git submodule; or an installed package found
   with `find_package`. `MilaVision.md` section 2 rule 1, "an app adds no capability to the library", becomes a
   boundary the build enforces, which is a gain. The cost is that a change needing both halves becomes two changes
   in order, the library's first.
4. **Versions.** Do the two keep one version (`0.21.0` for both) or release on their own? One version is simpler while
   the Assistant needs library changes every week.
5. **Mila's site:** a small Hugo site of its own, or one static page until there is more than one page to keep.
6. **Specifications.** `MilaVision.md` is about both halves. Keep it in one repository and link to it from the
   other, or keep a copy of the direction in each. `Direction.md`, `ROADMAP.md`, `BACKLOG.md` and `RELEASING.md`
   split too.
7. **Timing within v0.21.0.** Before the release, so `0.21.0` ships as two repositories, or as its last step.

## 7. Order of work

*Proposed*, each step small and checked before the next:

1. **Settle section 6** with Todd, on DEV-BUILDER with Claude Code.
2. **The library's site on its own address first.** Add the DNS record, publish today's site at
   `mila-llm.toddt.me` as well, and check every page there. Nothing about the repositories changes yet.
3. **Change the links** in section 5 to the new address, in one commit, with a search showing none left.
4. **Split the repositories** as section 3 settles, each with its own CI, and the Assistant building on Mila-LLM as
   question 3 settles.
5. **Mila's site:** the Assistant's page at `mila.toddt.me` with the forwarding pages of section 4.4, published only
   after a check that every address in Mila-LLM's sitemap answers on `mila.toddt.me` and forwards.
6. **Packages** carry the new links from their next release: PyPI, Docker Hub, NuGet and the model cards.

The Assistant's page on `site/assistant-home` is a starting design. Todd will return to it once the Assistant's UI is
past the prototype stage (2026-12-16), when its app-window drawing is replaced by real screenshots.
